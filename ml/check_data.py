"""Read-only data checks: masks and test/training overlap.

    python ml/check_data.py --dev UNET_DATA --test TEST_DIR [--yolo YOLO_DATASET] [--crop-check]

UNET_DATA and TEST_DIR layout: {normal,lichen,other}/{images,masks}/ ; YOLO_DATASET: images/{train,val}/.
Writes to ml/data/checks/: mask_check.csv, test_overlap.csv, summary.md.
Only file names and numbers are written, never image content.

Look-alike = identical file (SHA-256) or correlation >= 0.90 between 48x48 grey thumbnails.
--crop-check also searches the test images for cropped / re-scaled copies (SIFT features + affine RANSAC),
with a threshold calibrated on simulated crops of the test images themselves (about 2-3 minutes).
No patient identifiers exist in the data, so none of these checks can tell whether two photos share a patient.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CLASSES = ("normal", "lichen", "other")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SIMILAR = 0.90
ML_DIR = Path(__file__).resolve().parent


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def fingerprint(path: Path):
    g = np.asarray(Image.open(path).convert("L").resize((48, 48), Image.BILINEAR), np.float32).ravel()
    return hashlib.sha256(path.read_bytes()).hexdigest(), (g - g.mean()) / (g.std() + 1e-6)


def lookalikes(a, b):
    """a, b: lists of (name, path). Returns (name_a, name_b, identical, correlation) for every look-alike pair."""
    fa, fb = [fingerprint(p) for _, p in a], [fingerprint(p) for _, p in b]
    corr = np.stack([g for _, g in fa]) @ np.stack([g for _, g in fb]).T / fa[0][1].size
    hits = []
    for i, j in zip(*np.nonzero(corr >= SIMILAR)):
        hits.append((a[i][0], b[j][0], fa[i][0] == fb[j][0], round(float(corr[i, j]), 3)))
    return hits


def check_masks(root: Path):
    counts, problems = {}, []
    for cls in CLASSES:
        images = list_images(root / cls / "images")
        counts[cls] = len(images)
        stems = {p.stem for p in images}
        problems += [(f"{cls}/masks/{m.name}", "mask without image")
                     for m in sorted((root / cls / "masks").iterdir()) if m.stem not in stems]
        for p in images:
            name, mask_path = f"{cls}/images/{p.name}", root / cls / "masks" / f"{p.stem}.png"
            if not mask_path.exists():
                problems.append((name, "missing mask"))
                continue
            try:
                m = np.asarray(Image.open(mask_path).convert("L"))
            except OSError:
                problems.append((name, "unreadable mask"))
                continue
            area = float((m > 0).mean())
            if m.shape[::-1] != Image.open(p).size:
                problems.append((name, "mask size differs from image"))
            if set(np.unique(m).tolist()) - {0, 255}:
                problems.append((name, "mask values other than 0/255"))
            if cls == "normal" and area > 0:
                problems.append((name, "lesion pixels on a normal image"))
            if cls != "normal" and area == 0:
                problems.append((name, "empty mask on a lesion image"))
            if cls != "normal" and area > 0.99:
                problems.append((name, "mask covers the whole image"))
    return counts, problems


# ── cropped / re-scaled copies ───────────────────────────────────────────────
def crop_check(test, dev, test_root: Path):
    """Returns (per-test best score rows, threshold)."""
    cv2.setRNGSeed(42)
    sift, matcher = cv2.SIFT_create(nfeatures=700), cv2.BFMatcher(cv2.NORM_L2)

    def read(path, flag=cv2.IMREAD_GRAYSCALE):
        im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
        return im[..., 0] if flag == cv2.IMREAD_GRAYSCALE and im.ndim == 3 else im

    def features(gray):
        scale = 640 / max(gray.shape)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        kp, d = sift.detectAndCompute(gray, None)
        if d is None:
            return None, None
        return np.float32([k.pt for k in kp]), np.sqrt(d / (np.abs(d).sum(1, keepdims=True) + 1e-7)).astype(np.float32)

    def inliers(a, b):
        if a[1] is None or b[1] is None or min(len(a[1]), len(b[1])) < 8:
            return 0
        good = [m[0] for m in matcher.knnMatch(a[1], b[1], k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) < 8:
            return 0
        _, mask = cv2.estimateAffine2D(a[0][[g.queryIdx for g in good]], b[0][[g.trainIdx for g in good]],
                                       method=cv2.RANSAC, ransacReprojThreshold=4.0)
        return 0 if mask is None else int(mask.sum())

    def simulated_crop(name, path):
        """The crop the development images were made with: lesion box + 60 px (normal: centre square), 512x512."""
        img = read(path)
        h, w = img.shape[:2]
        mask_path = test_root / name.split("/")[0] / "masks" / f"{path.stem}.png"
        if not name.startswith("normal") and mask_path.exists():
            ys, xs = np.where(read(mask_path) > 127)
            y0, x0, y1, x1 = max(0, ys.min() - 60), max(0, xs.min() - 60), min(h, ys.max() + 60), min(w, xs.max() + 60)
        else:
            c = min(h, w, 512)
            y0, x0 = (h - c) // 2, (w - c) // 2
            y1, x1 = y0 + c, x0 + c
        return inliers(features(cv2.resize(img[y0:y1, x0:x1], (512, 512))), features(img))

    ft = [features(read(p)) for _, p in test]
    fd = [features(read(p)) for _, p in dev]
    scores = np.array([[inliers(a, b) for b in fd] for a in ft], np.float32)
    row_bg, col_bg = np.median(scores, axis=1), np.median(scores, axis=0)
    # a match counts only if it stands out from the usual score of both images
    norm = scores / (np.maximum(row_bg[:, None], col_bg[None, :]) + 3)
    sim = [simulated_crop(n, p) / (max(row_bg[i], np.median(col_bg)) + 3) for i, (n, p) in enumerate(test)]
    threshold = float(np.percentile(sim, 10))
    rows = [(n, dev[int(norm[i].argmax())][0], round(float(norm[i].max()), 2)) for i, (n, _) in enumerate(test)]
    return rows, threshold


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True, type=Path, help="U-Net development data")
    ap.add_argument("--test", required=True, type=Path, help="test set")
    ap.add_argument("--yolo", type=Path, help="YOLO dataset (images/train, images/val)")
    ap.add_argument("--crop-check", action="store_true")
    ap.add_argument("--out", type=Path, default=ML_DIR / "data" / "checks")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dev = [(f"{c}/images/{p.name}", p) for c in CLASSES for p in list_images(args.dev / c / "images")]
    test = [(f"{c}/images/{p.name}", p) for c in CLASSES for p in list_images(args.test / c / "images")]
    lines = ["# Data check summary", "", "Generated by `python ml/check_data.py` (file names and numbers only).", ""]

    print("1/2 masks")
    lines += ["## 1. Masks", "", "| Set | Images (normal / OLP / other) | Problems found |", "|---|---|---|"]
    mask_rows = []
    for label, root in (("U-Net development", args.dev), ("Test", args.test)):
        counts, problems = check_masks(root)
        mask_rows += [(label, *p) for p in problems]
        lines.append(f"| {label} | {' / '.join(str(counts[c]) for c in CLASSES)} | {len(problems)} |")
    write_csv(args.out / "mask_check.csv", ["set", "file", "problem"], mask_rows)

    print("2/2 test set against training data")
    pools = [("U-Net development", dev)]
    if args.yolo:
        pools += [(f"YOLO {s}", [(p.name, p) for p in list_images(args.yolo / "images" / s)]) for s in ("train", "val")]
    overlap_rows = []
    lines += ["", "## 2. Test set against the training data", "",
              "| Compared with | Images | Identical files | Similar images (correlation >= 0.90) |", "|---|---|---|---|"]
    for label, pool in pools:
        hits = lookalikes(test, pool)
        overlap_rows += [(label, *h) for h in hits]
        lines.append(f"| {label} | {len(pool)} | {sum(h[2] for h in hits)} | {sum(not h[2] for h in hits)} |")
    write_csv(args.out / "test_overlap.csv", ["compared_with", "test_image", "other_image", "identical", "correlation"],
              overlap_rows)
    names = {Path(n).stem.lower() for n, _ in dev}
    lines += ["", f"Test images whose file name (without extension) also exists in the development set: "
                  f"{sum(Path(n).stem.lower() in names for n, _ in test)} of {len(test)}."]

    if args.crop_check:
        print("crop check (SIFT)")
        rows, threshold = crop_check(test, dev, args.test)
        write_csv(args.out / "test_crop_check.csv", ["test_image", "best_development_image", "score"], rows)
        lines += ["", "Cropped / re-scaled copies (SIFT + affine): test images reaching the threshold "
                      f"{threshold:.1f} (10th percentile of simulated crops): "
                      f"**{sum(r[2] >= threshold for r in rows)} of {len(rows)}**; highest score {max(r[2] for r in rows):.1f}."]

    lines += ["", "## What these checks cannot show", "",
              "The data carry no patient or case identifiers, so two different photographs of the same patient cannot be",
              "detected reliably.", ""]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
