# Oral Lesion Segmentation Model — Performance Summary

**Status: research prototype.** It has not been validated for clinical screening or diagnosis and is not ready for that use.

## What the model does

Given a photo of the oral cavity, the model locates and outlines (pixel-by-pixel) two types of lesions — **lichen planus** and **other oral lesions** — and distinguishes them from healthy tissue. The delivered pipeline runs in two stages: a detector locates the lesion region(s) in the photo, then a segmentation model traces the precise lesion boundary within that region.

## Test setup

- Evaluated on an **89-image test set**: 30 healthy (normal) images, 29 lichen planus images, 30 other-lesion images. None of these images is in the training data (checked by image content, see `ml/data/README.md`).
- Data split: 939 development images in 5-fold cross-validation (U-Net), 588 train and 185 validation images (detector), 89 test images kept apart. The clinical images are not permitted to be shared outside the study, including on request.
- Model: YOLOv8s-seg detector + 5-model U-Net ensemble (averaged predictions, 384 x 384 input). All parameters are in `ml/configs/final_config.yaml`; the numbers below are produced by `python ml/evaluate.py` (full tables in `ml/results/`).

## Headline results

| Lesion type | Dice (overlap score) | IoU (overlap score) | Specificity on lesion-free images |
|---|---|---|---|
| Lichen planus (29 images) | 0.564 ± 0.324 (95% CI 0.443 to 0.677) | 0.457 ± 0.299 (95% CI 0.347 to 0.562) | 96.1% |
| Other lesions (30 images) | 0.492 ± 0.347 (95% CI 0.369 to 0.616) | 0.395 ± 0.314 (95% CI 0.287 to 0.509) | 99.2% |

Deciding which of the three groups a whole photo belongs to (normal / lichen planus / other lesion) gives **66.3% accuracy** (59 of 89 photos; 95% CI 56.0 to 75.3%):

| Group | Sensitivity (lesion found) | Specificity (no false alarm) |
|---|---|---|
| Lichen planus | 82.8% (65.5 to 92.4) | 65.0% (52.4 to 75.8) |
| Other lesions | 73.3% (55.6 to 85.8) | 88.1% (77.5 to 94.1) |
| Normal | 43.3% (27.4 to 60.8) | 96.6% (88.5 to 99.1) |

**How to read this**: Dice and IoU both measure how closely the model's outlined region matches the true lesion boundary drawn by a clinician — 1.0 would be a perfect pixel-for-pixel match, 0 means no overlap at all. They are only calculated on images that actually contain that lesion type (29 lichen images, 30 other-lesion images), since there is nothing to measure overlap against on a lesion-free image. The ± value is the spread between images. The pixel-level specificity column shows how rarely healthy pixels are marked as lesion; the whole-photo table shows how often a photo is given the right group.

Figures in brackets are 95% confidence intervals: Wilson score for percentages, bootstrap over images for mean Dice and IoU.

## What the results show

- **Most lichen planus photos are flagged** (82.8%), but the model often marks healthy mucosa as lichen planus: 14 of 30 normal photos were labelled lichen planus (image-level specificity 65.0%).
- **Outline quality is moderate** (Dice 0.56 for lichen planus, 0.49 for other lesions) and varies a lot from photo to photo (± 0.32 to 0.35): some lesions are outlined well, others poorly.
- **Other lesions are a harder target.** This category groups several visually distinct conditions together, so it is inherently harder than lichen planus alone. More training data per condition, or splitting it into finer categories, is the area to improve.

## Limitations to disclose

- No clinical or external validation.
- The test images were not used for training, but they were looked at during development, so this is not a blind test.
- The model was developed on cropped lesion images, while the test uses full photographs.
- Test set size is small (29-30 images per group), so the 95% confidence intervals are wide.
- Images were split by photograph, not by patient (no patient identifiers are available), so the check shows that no image is shared between training and test, not that no patient is.
- "Other lesions" is a mixed category covering multiple distinct conditions; the reported score is an average across that mix, not a guarantee for any specific sub-condition.
- Current inference speed was measured on CPU only (no GPU acceleration); expect substantially faster inference once deployed with GPU.
