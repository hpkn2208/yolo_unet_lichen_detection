# Evaluation results (89-image test set)

| Item | Value |
|---|---|
| Model version | v1: `models/yolo_best.pt` + `models/unet_folds/UNet_fold{0-4}_best.pth` (SHA-256 in [`../weights_sha256.txt`](../weights_sha256.txt)) |
| Configuration | [`../configs/final_config.yaml`](../configs/final_config.yaml) (also copied into `metrics.json`) |
| Libraries | [`../requirements-ml.txt`](../requirements-ml.txt); Python and PyTorch versions of the run are in `metrics.json` |
| Last re-run | 2026-12-15: per-image predictions, confusion matrices and metrics identical to the previous run; 95% confidence intervals added |

## Files

| File | Content |
|---|---|
| `metrics_summary.md` | Accuracy, sensitivity, specificity, precision, F1, Dice, IoU, the image-level confusion matrix and 95% confidence intervals |
| `metrics.json` | The same numbers plus configuration, weight checksums and environment |
| `per_image_results.csv` | Ground truth, prediction, lesion area and Dice / IoU for every test image |
| `confusion_matrix_image_level.csv` / `.png` | 3 x 3 confusion matrix per image |
| `confusion_matrix_pixel_level.csv` | 3 x 3 confusion matrix over all pixels |
| `yolo_val_metrics.json` | Detector precision, recall and mAP on the YOLO validation split (not the test set) |

## Run it again

From the repository root, with the test set (not distributed) in `TEST_DIR/{normal,lichen,other}/{images,masks}/`:

```bash
sha256sum -c ml/weights_sha256.txt
```

```bash
python ml/evaluate.py --test-dir TEST_DIR --out rerun
```

Then compare the files in `rerun/` with the files in this folder.
