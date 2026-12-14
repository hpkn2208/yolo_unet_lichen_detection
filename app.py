"""
Oral Lichen Detection — Stage 3
Pipeline:
    1. YOLOv8-seg  → detect lesion ROI (gate)
    2. UNet 5-fold ensemble → segment & classify (lichen / other / normal)
"""

import os
import io
import base64
import hashlib
import hmac
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

from ultralytics import YOLO

from feedback import (
    render_feedback_widget, create_feedback_zip, init_feedback_table,
    count_feedback, delete_all_feedback,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Model Evaluation", layout="wide")
st.title("AI Model Evaluation — YOLOv8-seg + Unet")
st.write("YOLO gate → 5-fold UNet ensemble segmentation")

if "feedback_table_ready" not in st.session_state:
    init_feedback_table()
    st.session_state["feedback_table_ready"] = True

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR   = Path("models")
YOLO_PT     = MODEL_DIR / "yolo_best.pt"
UNET_VERSIONS = {
    "v1": {"dir": "unet_folds",    "label": "UNet_v1.0"},
    "v2": {"dir": "unet_folds_v2", "label": "UNet_v2.0"},
}
N_FOLDS     = 5
IMG_SIZE    = 384
NUM_CLASSES = 3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PALETTE = {
    1: np.array([220,  50,  50], dtype=np.uint8),   # lichen — red
    2: np.array([ 50, 200,  80], dtype=np.uint8),   # other  — green
}

val_tf = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

tta_tfs = [
    A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]),
    A.Compose([A.HorizontalFlip(p=1), A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]),
    A.Compose([A.VerticalFlip(p=1),   A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]),
]

# ── Sidebar settings ──────────────────────────────────────────────────────────
st.sidebar.header("Settings")

unet_version_choice = st.sidebar.selectbox(
    "UNet model version", list(UNET_VERSIONS.keys()), index=0,
    help="v1 = the 5-fold ensemble of the reported results. v2 = experimental 5-fold run on a larger image set, not used for reported results.",
)
UNET_DIR      = MODEL_DIR / UNET_VERSIONS[unet_version_choice]["dir"]
MODEL_VERSION = UNET_VERSIONS[unet_version_choice]["label"]
st.sidebar.caption(f"Model Version: {MODEL_VERSION}")

yolo_conf     = st.sidebar.slider("YOLO confidence threshold", 0.05, 0.50, 0.15, 0.05,
                                   help="Lower = catch more lesions (fewer FN), higher = fewer false alarms")
yolo_padding  = st.sidebar.slider("YOLO crop padding (px)", 0, 100, 40, 10,
                                   help="Extra pixels around detected bbox before sending to UNet")
lichen_thresh = st.sidebar.slider("Lichen probability threshold", 0.30, 0.90, 0.65, 0.05,
                                   help="Min lichen softmax prob to colour a pixel red")
min_blob_px   = st.sidebar.slider("Min lichen blob (pixels)", 0, 500, 200, 50,
                                   help="Remove isolated lichen predictions smaller than this")
min_other_blob_px = st.sidebar.slider("Min other-lesion blob (pixels)", 0, 300, 80, 10,
                                   help="Remove isolated 'other' predictions smaller than this — "
                                        "kept lower than the lichen threshold since real other-lesion "
                                        "findings (aphthae, ulcers, etc.) tend to be smaller than lichen patches")
use_tta       = st.sidebar.checkbox("Test-time augmentation (TTA)", value=True,
                                     help="Average hflip+vflip predictions — ~1% F1 boost")
use_yolo_gate = st.sidebar.checkbox("Enable YOLO gate", value=True,
                                     help="Uncheck to run UNet on full image without YOLO crop")
show_yolo_roi = st.sidebar.checkbox("Show YOLO ROI crops", value=False,
                                     help="Display the cropped lesion region(s) YOLO detected")
show_feedback = st.sidebar.checkbox("Show feedback section", value=True,
                                     help="Display the per-image feedback widget")
row_cols      = st.sidebar.selectbox("Images per row", [2, 3, 4], index=1)

# ── Model loaders ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_yolo(path):
    if not Path(path).exists():
        return None
    return YOLO(str(path))


@st.cache_resource
def load_unet_ensemble(unet_dir, n_folds, device_str):
    device = torch.device(device_str)
    models = []
    for k in range(n_folds):
        ckpt = Path(unet_dir) / f"UNet_fold{k}_best.pth"
        if not ckpt.exists():
            st.warning(f"UNet fold {k} checkpoint not found: {ckpt}")
            continue
        m = smp.Unet(
            encoder_name="efficientnet-b0",
            encoder_weights=None,
            in_channels=3,
            classes=NUM_CLASSES,
            decoder_dropout=0.5,
        ).to(device)
        m.load_state_dict(torch.load(str(ckpt), map_location=device))
        m.eval()
        models.append(m)
    return models


# ── Inference helpers ─────────────────────────────────────────────────────────

def remove_small_blobs(pred_mask, min_pixels_lichen, min_pixels_other):
    """Removes isolated connected-component blobs smaller than the given
    per-class pixel-area threshold — lichen (class 1) and other (class 2)
    get separate thresholds since real 'other' findings (aphthae, ulcers)
    tend to be smaller than lichen patches."""
    out = pred_mask.copy()
    for cls, min_pixels in ((1, min_pixels_lichen), (2, min_pixels_other)):
        if min_pixels <= 0:
            continue
        cls_mask = (pred_mask == cls).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cls_mask, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_pixels:
                out[labels == i] = 0
    return out


def predict_unet(models, img_rgb, lichen_threshold, use_tta, device):
    """Return (pred H×W, probs C×H×W) from ensemble average."""
    tfs = tta_tfs if use_tta else [val_tf]
    probs_sum = None
    with torch.no_grad():
        for m in models:
            for i, tf in enumerate(tfs):
                t = tf(image=img_rgb)["image"].unsqueeze(0).to(device)
                p = F.softmax(m(t), dim=1).squeeze(0).cpu()
                if i == 1: p = p.flip(-1)   # undo hflip
                if i == 2: p = p.flip(-2)   # undo vflip
                probs_sum = p if probs_sum is None else probs_sum + p
    probs = (probs_sum / (len(models) * len(tfs))).numpy()  # C×H×W

    pred = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    pred[probs[1] >= lichen_threshold] = 1
    other_m = (probs[2] > probs[0]) & (probs[2] > probs[1])
    pred[other_m & (pred == 0)] = 2
    return pred, probs


def draw_overlay(img_rgb, pred, alpha=0.45):
    out = img_rgb.copy()
    for cls, color in PALETTE.items():
        m = pred == cls
        if m.any():
            out[m] = (img_rgb[m] * (1 - alpha) + color * alpha).astype(np.uint8)
    # draw contour outlines
    for cls, color in PALETTE.items():
        binary = (pred == cls).astype(np.uint8)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color.tolist(), 2)
    return out


def yolo_crop(yolo_model, img_bgr, conf, padding, device=None):
    """
    Run YOLO on full image.
    Returns list of (x1,y1,x2,y2) padded bboxes, or None if no detection.
    """
    H, W = img_bgr.shape[:2]
    results = yolo_model(img_bgr, conf=conf, verbose=False, device=device)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return None
    boxes = []
    for box in results.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = box
        x1 = max(0, int(x1) - padding)
        y1 = max(0, int(y1) - padding)
        x2 = min(W, int(x2) + padding)
        y2 = min(H, int(y2) + padding)
        boxes.append((x1, y1, x2, y2))
    return boxes


def show_image(arr, caption=None):
    pil = Image.fromarray(arr)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    html = "<div style='text-align:center;margin:4px 0'>"
    html += f"<img src='data:image/png;base64,{data}' style='max-width:100%;border-radius:8px'/>"
    if caption:
        html += f"<div style='font-size:12px;color:#aaa;margin-top:3px'>{caption}</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def image_id(filename):
    return hashlib.md5(filename.encode()).hexdigest()[:12]


def run_inference(yolo_model, unet_models, img_rgb, img_bgr,
                   use_yolo_gate, yolo_conf, yolo_padding,
                   lichen_thresh, use_tta, min_blob_px, min_other_blob_px, device):
    """Run the YOLO gate + UNet ensemble pipeline on one image.

    If the GPU runs out of memory, retries the same image on CPU
    instead of crashing the app.

    Returns a dict with:
        yolo_boxes, yolo_detected, full_pred, overlay_rgb,
        lichen_pct, other_pct, crop_results (list of (bbox, vis_crop))
    """
    try:
        return _run_inference_impl(
            yolo_model, unet_models, img_rgb, img_bgr,
            use_yolo_gate, yolo_conf, yolo_padding,
            lichen_thresh, use_tta, min_blob_px, min_other_blob_px, device,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        st.warning("GPU out of memory — retrying this image on CPU.")
        cpu_unet_models = load_unet_ensemble(str(UNET_DIR), N_FOLDS, "cpu")
        return _run_inference_impl(
            yolo_model, cpu_unet_models, img_rgb, img_bgr,
            use_yolo_gate, yolo_conf, yolo_padding,
            lichen_thresh, use_tta, min_blob_px, min_other_blob_px, torch.device("cpu"),
            yolo_device="cpu",
        )


def _run_inference_impl(yolo_model, unet_models, img_rgb, img_bgr,
                         use_yolo_gate, yolo_conf, yolo_padding,
                         lichen_thresh, use_tta, min_blob_px, min_other_blob_px, device,
                         yolo_device=None):
    H, W = img_rgb.shape[:2]

    yolo_boxes = None
    if use_yolo_gate and yolo_model:
        yolo_boxes = yolo_crop(yolo_model, img_bgr, yolo_conf, yolo_padding, device=yolo_device)
    yolo_detected = yolo_boxes is not None

    full_pred = np.zeros((H, W), dtype=np.uint8)
    crop_results = []

    if yolo_boxes:
        for (x1, y1, x2, y2) in yolo_boxes:
            crop_rgb = img_rgb[y1:y2, x1:x2]
            crop_256 = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE))
            pred_256, probs_256 = predict_unet(
                unet_models, crop_256, lichen_thresh, use_tta, device)
            pred_256 = remove_small_blobs(pred_256, min_blob_px, min_other_blob_px)

            pred_crop = cv2.resize(
                pred_256, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            full_pred[y1:y2, x1:x2] = np.maximum(
                full_pred[y1:y2, x1:x2], pred_crop)

            vis_crop = draw_overlay(crop_256, pred_256)
            crop_results.append(((x1, y1, x2, y2), vis_crop))
    else:
        # YOLO found nothing → UNet runs on full image with stricter threshold
        # to reduce false positives on normal tissue
        yolo_missed = use_yolo_gate and yolo_model is not None
        fallback_thresh = min(lichen_thresh + 0.15, 0.95) if yolo_missed else lichen_thresh
        img_256 = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        pred_256, probs_256 = predict_unet(
            unet_models, img_256, fallback_thresh, use_tta, device)
        pred_256 = remove_small_blobs(pred_256, min_blob_px, min_other_blob_px)
        full_pred = cv2.resize(
            pred_256, (W, H), interpolation=cv2.INTER_NEAREST)

    overlay_rgb = draw_overlay(img_rgb, cv2.resize(
        full_pred, (W, H), interpolation=cv2.INTER_NEAREST))

    lichen_pct = (full_pred == 1).mean() * 100
    other_pct = (full_pred == 2).mean() * 100

    return {
        "yolo_boxes":    yolo_boxes,
        "yolo_detected": yolo_detected,
        "full_pred":     full_pred,
        "overlay_rgb":   overlay_rgb,
        "lichen_pct":    float(lichen_pct),
        "other_pct":     float(other_pct),
        "crop_results":  crop_results,
    }


# ── Load models ───────────────────────────────────────────────────────────────
yolo_model   = load_yolo(YOLO_PT)
unet_models  = load_unet_ensemble(str(UNET_DIR), N_FOLDS, str(DEVICE))

with st.sidebar:
    st.divider()
    if yolo_model:
        st.success(f"YOLO loaded ({YOLO_PT.name})")
    else:
        st.warning(f"YOLO not found: {YOLO_PT}")
    st.success(f"UNet ({MODEL_VERSION}): {len(unet_models)}/{N_FOLDS} folds loaded")
    st.info(f"Device: {DEVICE}")

if not unet_models:
    st.error(f"No UNet checkpoints found in {UNET_DIR}/UNet_fold{{k}}_best.pth")
    st.stop()

# ── Feedback administration (admin only) ──────────────────────────────────────
# Exporting or deleting ALL feedback needs `admin_password` from Streamlit secrets.
# Without that secret both actions stay disabled.
st.sidebar.divider()
st.sidebar.markdown("### Feedback")
admin_password = str(st.secrets.get("admin_password", ""))
is_admin = False
if not admin_password:
    st.sidebar.caption("Download and delete are disabled: no admin password is configured.")
else:
    entered = st.sidebar.text_input("Admin password", type="password")
    is_admin = hmac.compare_digest(entered.encode(), admin_password.encode())
    if entered and not is_admin:
        st.sidebar.error("Wrong password.")

if is_admin:
    if st.sidebar.button("Download Feedback ZIP"):
        zip_path = create_feedback_zip()
        if zip_path and zip_path.exists():
            with open(zip_path, "rb") as f:
                st.sidebar.download_button(
                    "⬇ Download feedback_data.zip",
                    data=f.read(),
                    file_name=f"feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                    mime="application/zip",
                )
        else:
            st.sidebar.info("No feedback yet.")

    # ── Danger zone ──
    feedback_count = count_feedback()
    if feedback_count:
        with st.sidebar.expander("⚠️ Danger zone"):
            st.warning("This permanently deletes every feedback entry and its images. This cannot be undone.")
            st.caption(f"{feedback_count} feedback entries currently stored.")
            confirm_delete = st.checkbox("I understand this will permanently delete all feedback data")
            if st.button("Remove All Feedback", disabled=not confirm_delete):
                delete_all_feedback()
                st.success("All feedback removed.")
                st.rerun()

st.divider()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "Upload oral images (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)
if not uploaded_files:
    st.info("Upload images to run detection.")
    st.stop()

# ── Process images ────────────────────────────────────────────────────────────
uploaded_files = list(uploaded_files)[::-1]

for i in range(0, len(uploaded_files), row_cols):
    cols = st.columns(row_cols, gap="small", vertical_alignment="top", border=True)
    for j, uf in enumerate(uploaded_files[i:i + row_cols]):
        img_pil  = Image.open(uf).convert("RGB")
        img_rgb  = np.array(img_pil)
        img_bgr  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        H, W     = img_rgb.shape[:2]
        iid      = image_id(uf.name)

        col = cols[j]
        with col:
            st.markdown(f"#### {uf.name}")
            show_image(img_rgb, "Original")

            # ── Run model pipeline ───────────────────────────────────────
            result = run_inference(
                yolo_model, unet_models, img_rgb, img_bgr,
                use_yolo_gate, yolo_conf, yolo_padding,
                lichen_thresh, use_tta, min_blob_px, min_other_blob_px, DEVICE,
            )
            yolo_boxes    = result["yolo_boxes"]
            yolo_detected = result["yolo_detected"]
            full_pred     = result["full_pred"]
            overlay_rgb   = result["overlay_rgb"]
            lichen_pct    = result["lichen_pct"]
            other_pct     = result["other_pct"]

            # ── YOLO gate status ──────────────────────────────────────────
            if use_yolo_gate and yolo_model:
                if yolo_detected:
                    st.markdown(
                        f"<span style='color:#2ecc71;font-weight:bold'>"
                        f"✓ YOLO: {len(yolo_boxes)} lesion region(s) detected</span>",
                        unsafe_allow_html=True,
                    )
                else:
                    fallback_thresh = min(lichen_thresh + 0.15, 0.95)   # must match _run_inference_impl
                    st.markdown(
                        f"<span style='color:#e67e22;font-weight:bold'>"
                        f"⚠ YOLO: no lesion detected — UNet on full image (stricter threshold: {fallback_thresh:.2f})</span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    "<span style='color:#95a5a6'>YOLO gate disabled</span>",
                    unsafe_allow_html=True,
                )

            # ── Crop visualisations ──────────────────────────────────────
            if show_yolo_roi:
                for (x1, y1, x2, y2), vis_crop in result["crop_results"]:
                    show_image(vis_crop, f"Crop ({x1},{y1})→({x2},{y2})")

            if lichen_pct > 0.5:
                st.markdown(
                    f"<span style='color:#e74c3c;font-weight:bold'>"
                    f"→ Lichen detected: {lichen_pct:.1f}% of image</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<span style='color:#27ae60;font-weight:bold'>"
                    "→ No significant lichen detected</span>",
                    unsafe_allow_html=True,
                )
            if other_pct > 0.5:
                st.markdown(
                    f"<span style='color:#2ecc71'>Other lesion: {other_pct:.1f}%</span>",
                    unsafe_allow_html=True,
                )

            # Single discrete label per image, using the same area-based rule as the
            # case app's image_label_and_confidence(): whichever class covers more area
            # wins, unless both are under 0.5% in which case it's Normal. Kept separate
            # from the two area readouts above (which stay independent/non-exclusive) —
            # this is purely for building a confusion matrix against ground truth.
            if lichen_pct < 0.5 and other_pct < 0.5:
                eval_label = "Normal"
            elif lichen_pct >= other_pct:
                eval_label = "OLP"
            else:
                eval_label = "Other"
            st.markdown(f"**Evaluation label:** {eval_label}")

            show_image(overlay_rgb, "🔴 Lichen  🟢 Other")

            # ── Feedback ──────────────────────────────────────────────────
            predictions = {
                "yolo_detected":  yolo_detected,
                "yolo_boxes":     yolo_boxes,
                "lichen_pct":     float(lichen_pct),
                "other_pct":      float(other_pct),
                "lichen_thresh":  lichen_thresh,
                "yolo_conf":      yolo_conf,
            }
            models_used = {
                "yolo":  YOLO_PT.name if yolo_model else None,
                "unet":  f"{len(unet_models)}-fold ensemble (efficientnet-b0, {MODEL_VERSION})",
                "tta":   use_tta,
            }
            if show_feedback:
                render_feedback_widget(
                    col, img_rgb, overlay_rgb, iid,
                    predictions, uf.name, models_used,
                )

st.success("Done.")
