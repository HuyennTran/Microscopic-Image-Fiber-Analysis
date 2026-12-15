# Dataset layout and group-aware splitting

Store photos in a separate subfolder for each **physical fabric sample**:

```text
data/raw/
  natural/
    fabric001/
      photo01.webp
      photo02.webp
  synthetic/
    fabric002/
      photo01.webp
  blended/
    fabric003/
      photo01.webp
```

Do not use the word `denim` as a composition label without verified material information.
For a blended sample, label it based on verified composition, not inferred appearance.

Run `python -m src.index_data` to write `data/metadata.csv` with columns:
`path,label,sample_id`.

Run `python -m src.split_data` to write `train.csv`, `val.csv`, `test.csv`.
Each physical fabric sample is allocated to only one split. At least three
independent samples **per class** are required to make three splits; much more
are recommended for meaningful evaluation. Image counts may not match 70/15/15
exactly because the split is based on physical samples, not photo counts.

Keep private datasets out of Git by default (`.gitignore` excludes photos).
