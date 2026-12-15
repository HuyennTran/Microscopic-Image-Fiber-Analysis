# Microscopic Textile Fiber Analysis - DIP + Simple CNN

**Objective:** classify microscopic fabric images into three material-composition
classes: `natural`, `synthetic`, `blended`. Each experiment uses the same
**3-block CNN** and a different DIP preprocessing method.

## Seven experiments

| ID | Method | From coursework |
|---|---|---|
| E0 | Original grayscale (baseline) | No DIP filter |
| E1 | Gaussian smoothing | 03.DIP Filtering - spatial filtering |
| E2 | Median filtering | 03.DIP Filtering - order-statistic filtering |
| E3 | Unsharp masking | 03.DIP Filtering - sharpening |
| E4 | Sobel gradient magnitude | 07.DIP EdgeDetection |
| E5 | Canny edges | 07.DIP EdgeDetection |
| E6 | Gaussian high-pass in FFT domain | 04.DIP Filtering.Frequency |

Run methods as **separate experimental inputs**, not sequentially on one image.
The input is grayscale for all seven runs. Default resolution is 256x256.
These are *starting parameters*, not validated best settings.

## Dataset organization

```text
data/raw/
  natural/sample001/*.webp
  synthetic/sample002/*.webp
  blended/sample003/*.webp
```

One `sampleXXX` folder = one independent physical fabric sample.
See `data/README.md`. Do not infer the fiber class from fabric names like denim.

## Quick start

Run all commands in the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.index_data     # Data indexing -> data/metadata.csv
python -m src.split_data     # Data splitting by sample_id -> CSV splits
python -m src.preview_dip --image data/raw/natural/sample001/photo01.webp
python -m src.run_all        # Train baseline + 6 DIP variants
python -m src.compare        # Compare VALIDATION results (7 methods)
python -m src.evaluate --method sobel  # FINAL TEST: replace sobel with validation winner
```

The model saves `results/<method>/best.pt` and `val_metrics.json`.
Final test evaluation saves `test_metrics.json` and confusion matrix PNG/CSV.
`data/raw/` and generated results are ignored by Git by default.

## Metrics and protocol

- **Primary metric:** Macro-F1 (critical when class sizes differ).
- **Secondary:** Accuracy, Macro-Precision, Macro-Recall.
- **Analysis:** Per-class Precision/Recall/F1, confusion matrix, train/val loss.
- **Split:** 70/15/15 *target by physical sample ID*; actual image ratios may differ.
- **Training augmentation:** flips, right-angle rotations, mild brightness shifts.
- **Test:** select method using *validation* only; do not select/tune on test.
- **Fair comparison:** fixed split, grayscale input, seed, CNN, training schedule.

## Notes

- A resized full image may lose microscopic detail; consider patch-based
  training later, but preserve sample IDs and aggregate patch predictions.
- Class `blended` may not be identifiable from every small patch.
- This is a reproducible **course-project starter**, not a ready-made research
  model. Adapt preprocessing strengths and validate independently.
- Coursework sources: 03.DIP. Filtering.pdf, 04.DIP. Filtering.Frequency.pdf,
  07.DIP.EdgeDetection.pdf.
