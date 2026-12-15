# Three-person project plan

## Shared objective
- Three classes: natural / synthetic / blended; verify composition labels.
- Seven controlled experiments: original + six individual DIP methods.
- Same grayscale input, CNN architecture, hyperparameters and group-level split.
- Compare validation Macro-F1, Accuracy, Macro-Precision, Macro-Recall.
- Pick the best approach using validation ONLY, then evaluate it on test once.

## Work distribution
1. Member 1 - Dataset, QA, sample IDs, indexing, group-aware splitting,
   augmentation; implement Gaussian and Median filters.
   Ownership: `src/index_data.py`, `src/split_data.py`, `src/dataset.py`,
   `src/dip/spatial_smoothing.py` (Gaussian, Median).
2. Member 2 - Remaining DIP methods, Fourier-domain explanation,
   visual comparisons, method documentation and parameter choices.
   Ownership: `src/dip/spatial_sharpening.py` (Unsharp), `src/dip/edges.py`,
   `src/dip/frequency.py`, `src/preview_dip.py`.
3. Member 3 - CNN, training, consistent experiments, all metrics,
   confusion matrix, evaluation report and integration.
   Ownership: `src/model.py`, `src/train.py`, `src/metrics.py`,
   `src/evaluate.py`, `src/compare.py`, `src/run_all.py`.

## Timeline suggestion (10 working days)
- Days 1-2: Verify samples and labels; index and split data.
- Days 3-4: Implement six methods; save original/filter image panels.
- Days 5-6: Train seven experiments with one fixed CNN.
- Days 7-8: Validation comparison; error analysis; final test evaluation.
- Days 9-10: Report, slides, reproducibility check, live demo.

## Reproducibility rules
- Never augment before splitting.
- Do not move images of one sample across splits.
- Never tune hyperparameters or select the winner using the test set.
- Keep all six DIP methods as *separate branches*, not one filter chain.
- Dataset variability and possible shortcuts from dyes/weave are limitations.
- For small sample counts, later repeat with grouped cross-validation.
