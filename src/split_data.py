# Data splitting: stratified by class at fabric-sample GROUP level.
# Never split correlated photos from one physical sample across datasets.
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    df = pd.read_csv(ROOT / "data/metadata.csv")
    required = {"path", "label", "sample_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"metadata.csv must contain columns: {required}")
    if df["path"].duplicated().any():
        raise ValueError("Duplicate image paths in metadata.csv")
    if (df.groupby("sample_id")["label"].nunique() > 1).any():
        raise ValueError("Each sample_id must belong to exactly one class")
    train_ratio, val_ratio, test_ratio = map(float, cfg["split_ratios"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("split_ratios must sum to 1")
    rng = np.random.default_rng(cfg["seed"])
    groups = {"train": set(), "val": set(), "test": set()}
    for label in cfg["classes"]:
        subset = df[df["label"] == label]
        sample_ids = sorted(subset["sample_id"].unique())
        n = len(sample_ids)
        if n < 3:
            raise ValueError(
                f"Class {label!r} contains only {n} independent fabric samples. "
                "At least 3 are needed for train/val/test; more is strongly recommended."
            )
        shuffled = rng.permutation(sample_ids)
        n_val = max(1, int(round(val_ratio * n)))
        n_test = max(1, int(round(test_ratio * n)))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        groups["val"].update(shuffled[:n_val])
        groups["test"].update(shuffled[n_val:n_val + n_test])
        groups["train"].update(shuffled[n_val + n_test:])
    out_dir = ROOT / "data/splits"
    out_dir.mkdir(exist_ok=True, parents=True)
    for split_name, group_ids in groups.items():
        selected = df[df["sample_id"].isin(group_ids)].copy()
        selected.to_csv(out_dir / f"{split_name}.csv", index=False)
        print(f"{split_name}: {len(selected)} images, {len(group_ids)} samples, "
              f"labels={selected['label'].value_counts().to_dict()}")
    assert all(not (groups[a] & groups[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))


if __name__ == "__main__":
    main()
