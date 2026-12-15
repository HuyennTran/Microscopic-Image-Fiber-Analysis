# Repository structure (comment = file responsibility)

```text
fiber-dip-cnn-template/
|-- README.md                     # Setup and experiment protocol
|-- requirements.txt              # Python dependencies
|-- .gitignore                    # Exclude datasets and model weights
|-- configs/
|   `-- default.yaml              # Shared seed / hyperparameters / classes
|-- data/
|   |-- README.md                 # Fabric-sample folder convention
|   |-- metadata.example.csv      # Example image-path / label / sample_id
|   |-- raw/
|   |   |-- natural/              # Class 1: images grouped by physical sample
|   |   |-- synthetic/            # Class 2: images grouped by physical sample
|   |   `-- blended/              # Class 3: images grouped by physical sample
|   `-- splits/                   # Generated train/val/test CSV files
|-- src/
|   |-- index_data.py             # Dataset indexing (member 1)
|   |-- split_data.py             # Data splitting by sample_id (member 1)
|   |-- dataset.py                # Data loading + train augmentation (member 1)
|   |-- dip/
|   |   |-- spatial_smoothing.py  # Gaussian + Median filters (member 1)
|   |   |-- spatial_sharpening.py # Unsharp Masking (member 2)
|   |   |-- edges.py              # Sobel + Canny (member 2)
|   |   |-- frequency.py          # Gaussian HPF using FFT (member 2)
|   |   `-- __init__.py           # DIP method dispatch (shared interface)
|   |-- preview_dip.py            # Visual comparison of 7 inputs (member 2)
|   |-- model.py                  # 3-block CNN (member 3)
|   |-- train.py                  # CNN train / early stopping (member 3)
|   |-- metrics.py                # Accuracy, macro P/R/F1, confusion matrix (member 3)
|   |-- evaluate.py               # Final test report (member 3)
|   |-- compare.py                # Validation leaderboard (member 3)
|   `-- run_all.py                # Run 7 experiments (member 3)
|-- results/                      # Auto-generated models / metrics / figures
`-- docs/
    |-- experiment_plan.md        # Work allocation and timeline
    `-- repository_tree.md        # This annotated tree
```
