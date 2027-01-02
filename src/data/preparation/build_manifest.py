
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"

LABELS_CSV = DATA_DIR / "metadata" / "dataset_labels.csv"
SPLIT_DIR = DATA_DIR / "dataset_split"
AUGMENTATION_CSV = DATA_DIR / "processed" / "train" / "augmentation_manifest.csv"

SPLIT_DIRS = {
    "train": DATA_DIR / "processed" / "train",
    "validation": DATA_DIR / "processed" / "validation",
    "test": DATA_DIR / "processed" / "test",
}

OUTPUT_DIR = DATA_DIR / "metadata"
MANIFEST_CSV = OUTPUT_DIR / "dataset_manifest.csv"
METADATA_JSON = OUTPUT_DIR / "dataset_metadata.json"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

SPLIT_ORDER = {
    "train": 0,
    "validation": 1,
    "test": 2,
}

MANIFEST_COLUMNS = [
    "filename",
    "file_path",
    "class",
    "sample_id",
    "split",
    "image_type",
    "source_filename",
    "source_type",
    "augmentation_method",
    "variant",
    "seed",
    "augmentation_params",
    "sha256",
]


# ============================================================
# CSV AND FILE UTILITIES
# ============================================================

def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_json(value: str) -> str:
    if not value:
        return "{}"

    try:
        parsed = json.loads(value)
        return json.dumps(
            parsed,
            ensure_ascii=False,
            sort_keys=True
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid augmentation parameters: {value}"
        ) from exc


def save_json_atomic(path: Path, data: dict) -> None:
    temp_path = path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )
        f.write("\n")

    os.replace(temp_path, path)


def save_csv_atomic(path: Path, rows: list[dict]) -> None:
    temp_path = path.with_suffix(".tmp")

    with temp_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=MANIFEST_COLUMNS
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, path)


# ============================================================
# LOAD ORIGINAL LABELS
# ============================================================

def load_labels() -> dict[str, dict]:
    rows = read_csv(LABELS_CSV)

    if not rows:
        raise ValueError("Labels CSV is empty.")

    required = {
        "filename",
        "class",
        "sample_id",
    }

    missing = required - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"Missing columns in labels CSV: {sorted(missing)}"
        )

    labels = {}

    for row in rows:
        filename = row["filename"]

        if not filename:
            raise ValueError("Empty filename in labels CSV.")

        if filename in labels:
            raise ValueError(
                f"Duplicate filename in labels: {filename}"
            )

        labels[filename] = row

    return labels


# ============================================================
# BUILD ORIGINAL IMAGE RECORDS
# ============================================================

def build_original_records(labels: dict) -> list[dict]:
    records = []
    assigned_files = set()

    for split, image_dir in SPLIT_DIRS.items():
        split_csv = SPLIT_DIR / f"{split}.csv"
        split_rows = read_csv(split_csv)

        if not split_rows:
            raise ValueError(f"Empty split CSV: {split_csv}")

        if "filename" not in split_rows[0]:
            raise ValueError(
                f"Missing filename column: {split_csv}"
            )

        for row in split_rows:
            filename = row["filename"]

            if filename in assigned_files:
                raise ValueError(
                    f"Image appears in multiple splits: {filename}"
                )

            assigned_files.add(filename)

            if filename not in labels:
                raise ValueError(
                    f"Image missing from labels CSV: {filename}"
                )

            image_path = image_dir / filename

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Original image not found: {image_path}"
                )

            label = labels[filename]

            records.append({
                "filename": filename,
                "file_path": image_path.relative_to(ROOT).as_posix(),
                "class": label["class"],
                "sample_id": label["sample_id"],
                "split": split,
                "image_type": "original",
                "source_filename": "",
                "source_type": "original",
                "augmentation_method": "none",
                "variant": "",
                "seed": "",
                "augmentation_params": "{}",
                "sha256": calculate_sha256(image_path),
            })

    if assigned_files != set(labels):
        missing = set(labels) - assigned_files
        extra = assigned_files - set(labels)

        raise ValueError(
            "Split and label mismatch. "
            f"Missing: {len(missing)}, Extra: {len(extra)}"
        )

    return records


# ============================================================
# BUILD AUGMENTED IMAGE RECORDS
# ============================================================

def build_augmented_records() -> list[dict]:
    rows = read_csv(AUGMENTATION_CSV)

    if not rows:
        raise ValueError("Augmentation manifest is empty.")

    required = {
        "filename",
        "source_filename",
        "sample_id",
        "class",
        "experiment",
        "variant",
        "seed",
        "parameters",
        "output_sha256",
    }

    missing = required - set(rows[0].keys())

    if missing:
        raise ValueError(
            "Missing columns in augmentation manifest: "
            f"{sorted(missing)}"
        )

    records = []
    seen = set()

    for row in rows:
        filename = row["filename"]

        if not filename:
            raise ValueError(
                "Empty filename in augmentation manifest."
            )

        if filename in seen:
            raise ValueError(
                f"Duplicate augmented filename: {filename}"
            )

        seen.add(filename)

        image_path = SPLIT_DIRS["train"] / filename

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Augmented image not found: {image_path}"
            )

        actual_hash = calculate_sha256(image_path)
        recorded_hash = row["output_sha256"]

        if not recorded_hash:
            raise ValueError(
                f"Missing output_sha256 for {filename}"
            )

        if actual_hash != recorded_hash:
            raise ValueError(
                f"SHA-256 mismatch: {filename}"
            )

        records.append({
            "filename": filename,
            "file_path": image_path.relative_to(ROOT).as_posix(),
            "class": row["class"],
            "sample_id": row["sample_id"],
            "split": "train",
            "image_type": "augmented",
            "source_filename": row["source_filename"],
            "source_type": row.get("source_type", "original"),
            "augmentation_method": row["experiment"],
            "variant": row["variant"],
            "seed": row["seed"],
            "augmentation_params": normalize_json(
                row["parameters"]
            ),
            "sha256": actual_hash,
        })

    return records


# ============================================================
# VALIDATE FINAL DATASET
# ============================================================

def validate_records(
    records: list[dict],
    labels: dict
) -> None:
    filenames = [row["filename"] for row in records]

    if len(filenames) != len(set(filenames)):
        raise ValueError(
            "Duplicate filename in final manifest."
        )

    train_originals = {
        row["filename"]: row
        for row in records
        if row["split"] == "train"
        and row["image_type"] == "original"
    }

    for row in records:
        if row["image_type"] != "augmented":
            continue

        source = row["source_filename"]

        if source not in train_originals:
            raise ValueError(
                f"Augmentation source is not in Train: {source}"
            )

        original = train_originals[source]

        if row["class"] != original["class"]:
            raise ValueError(
                f"Class mismatch for augmented image: "
                f"{row['filename']}"
            )

        if row["sample_id"] != original["sample_id"]:
            raise ValueError(
                f"Sample ID mismatch for augmented image: "
                f"{row['filename']}"
            )

    # Check every original label is represented exactly once.
    original_names = {
        row["filename"]
        for row in records
        if row["image_type"] == "original"
    }

    if original_names != set(labels):
        raise ValueError(
            "Original image records do not match labels."
        )


# ============================================================
# GENERATE DATASET STATISTICS
# ============================================================

def build_statistics(records: list[dict]) -> dict:
    stats = {
        "total_images": len(records),
        "original_images": 0,
        "augmented_images": 0,
        "classes": {},
        "splits": {},
        "augmentation_methods": {},
    }

    class_counts = Counter()
    split_stats = defaultdict(Counter)
    method_counts = Counter()

    for row in records:
        class_counts[row["class"]] += 1

        split_stats[row["split"]][row["image_type"]] += 1

        if row["image_type"] == "original":
            stats["original_images"] += 1
        else:
            stats["augmented_images"] += 1
            method_counts[row["augmentation_method"]] += 1

    stats["classes"] = dict(sorted(class_counts.items()))

    for split in SPLIT_ORDER:
        original = split_stats[split]["original"]
        augmented = split_stats[split]["augmented"]

        stats["splits"][split] = {
            "original": original,
            "augmented": augmented,
            "total": original + augmented,
        }

    stats["augmentation_methods"] = dict(
        sorted(method_counts.items())
    )

    return stats


# ============================================================
# GENERATE DATASET METADATA JSON
# ============================================================

def build_metadata(stats: dict) -> dict:
    return {
        "dataset_name": "DIP_Fiber",
        "version": "1.0",
        "description": (
            "Textile fiber image classification dataset."
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_statistics": {
            "total_images": stats["total_images"],
            "original_images": stats["original_images"],
            "augmented_images": stats["augmented_images"],
            "classes": stats["classes"],
        },

        "splitting": {
            "method": "group_stratified_split",
            "group_column": "sample_id",
            "random_state": 42,
            "target_ratios": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },
            "splits": stats["splits"],
            "augmentation_leakage_prevention": (
                "Augmentation is applied to training images only."
            ),
        },

        "augmentation": {
            "applied_to": ["train"],
            "experiments": {
                "A1": "Geometric transformations",
                "A2": "Brightness and contrast",
                "A3": "Gamma correction",
                "A4": "Gaussian noise",
                "A5": "Combined augmentation",
            },
            "generated_images_by_method": (
                stats["augmentation_methods"]
            ),
            "total_generated_images": stats["augmented_images"],
        },

        "data_integrity": {
            "raw_images_modified": False,
            "group_leakage": False,
            "validation_augmented": False,
            "test_augmented": False,
            "sha256_verified": True,
        },

        "files": {
            "labels": "reports/dataset_labels.csv",
            "train_split": "dataset_split/train.csv",
            "validation_split": "dataset_split/validation.csv",
            "test_split": "dataset_split/test.csv",
            "augmentation_manifest": (
                "train/augmentation_manifest.csv"
            ),
            "dataset_manifest": (
                "metadata/dataset_manifest.csv"
            ),
            "dataset_metadata": (
                "metadata/dataset_metadata.json"
            ),
        },
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("DIP_Fiber - DATASET METADATA BUILDER")
    print("=" * 65)

    print("\n[1/6] Loading original labels...")
    labels = load_labels()
    print(f"Original labels: {len(labels)}")

    print("\n[2/6] Building original image records...")
    original_records = build_original_records(labels)
    print(f"Original images: {len(original_records)}")

    print("\n[3/6] Building augmented image records...")
    augmented_records = build_augmented_records()
    print(f"Augmented images: {len(augmented_records)}")

    records = original_records + augmented_records

    print("\n[4/6] Validating dataset...")
    validate_records(records, labels)
    print("Validation passed.")

    records.sort(
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["image_type"],
            row["filename"].lower(),
        )
    )

    print("\n[5/6] Calculating dataset statistics...")
    stats = build_statistics(records)

    print("\n[6/6] Saving metadata files...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_csv_atomic(MANIFEST_CSV, records)

    metadata = build_metadata(stats)
    save_json_atomic(METADATA_JSON, metadata)

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

    print(f"Total images     : {stats['total_images']}")
    print(f"Original images  : {stats['original_images']}")
    print(f"Augmented images : {stats['augmented_images']}")

    print("\nSplit breakdown:")

    for split, values in stats["splits"].items():
        print(
            f"{split:12} | "
            f"Original: {values['original']:4} | "
            f"Augmented: {values['augmented']:4} | "
            f"Total: {values['total']:4}"
        )

    print("\nClass distribution:")

    for class_name, count in stats["classes"].items():
        print(f"{class_name:12}: {count}")

    print("\nGenerated files:")
    print(f"CSV : {MANIFEST_CSV}")
    print(f"JSON: {METADATA_JSON}")

    print("\nMetadata generation completed successfully.")


if __name__ == "__main__":
    main()
