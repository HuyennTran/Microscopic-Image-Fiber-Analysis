from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS AND EXPECTED DATASET STRUCTURE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
METADATA_DIR = DATA_ROOT / "metadata"

MANIFEST_PATH = METADATA_DIR / "dataset_manifest.csv"

SPLITS = ("train", "validation", "test")
CLASSES = ("Natural", "Artificial", "Mix")
AUGMENTATION_METHODS = ("A1", "A2", "A3", "A4", "A5")

EXPECTED_COUNTS = {
    "raw": 364,
    "train_original": 254,
    "validation_original": 55,
    "test_original": 55,
    "train_augmented": 1270,
    "total": 1634,
}

REQUIRED_COLUMNS = {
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
}


# ============================================================
# UTILITIES
# ============================================================

class ValidationError(Exception):
    """Raised when dataset validation fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def find_image(directory: Path, filename: str) -> Path | None:
    """
    Resolve an image by filename.

    First checks the direct path, then searches recursively.
    Raises an error if multiple files share the same filename.
    """
    direct_path = directory / filename

    if direct_path.is_file():
        return direct_path

    matches = list(directory.rglob(filename))

    if len(matches) > 1:
        raise ValidationError(
            f"Ambiguous filename '{filename}' in {directory}"
        )

    return matches[0] if matches else None


def require_columns(
    dataframe: pd.DataFrame,
    required: set[str],
    source: str,
) -> None:
    missing = required - set(dataframe.columns)

    if missing:
        raise ValidationError(
            f"{source} is missing columns: {sorted(missing)}"
        )


def check_unique(
    dataframe: pd.DataFrame,
    column: str,
    source: str,
) -> None:
    duplicates = dataframe.loc[
        dataframe[column].duplicated(keep=False),
        column,
    ]

    if not duplicates.empty:
        examples = duplicates.astype(str).unique()[:5].tolist()

        raise ValidationError(
            f"Duplicate {column} in {source}: {examples}"
        )


# ============================================================
# LOAD MANIFEST
# ============================================================

def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {path}"
        )

    dataframe = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    require_columns(
        dataframe,
        REQUIRED_COLUMNS,
        "dataset_manifest.csv",
    )

    if dataframe.empty:
        raise ValidationError("Dataset manifest is empty.")

    for column in dataframe.columns:
        if column in ("seed",):
            continue

        dataframe[column] = dataframe[column].str.strip()

    check_unique(
        dataframe,
        "filename",
        "dataset_manifest.csv",
    )

    return dataframe


# ============================================================
# VALIDATE RECORDS
# ============================================================

def validate_record_values(dataframe: pd.DataFrame) -> None:
    invalid_classes = (
        set(dataframe["class"]) - set(CLASSES)
    )

    if invalid_classes:
        raise ValidationError(
            f"Invalid classes: {sorted(invalid_classes)}"
        )

    invalid_splits = (
        set(dataframe["split"]) - set(SPLITS)
    )

    if invalid_splits:
        raise ValidationError(
            f"Invalid splits: {sorted(invalid_splits)}"
        )

    invalid_types = (
        set(dataframe["image_type"]) - {"original", "augmented"}
    )

    if invalid_types:
        raise ValidationError(
            f"Invalid image types: {sorted(invalid_types)}"
        )

    required_nonempty = (
        "filename",
        "class",
        "sample_id",
        "split",
        "image_type",
    )

    for column in required_nonempty:
        if dataframe[column].eq("").any():
            raise ValidationError(
                f"Empty values found in '{column}'."
            )


# ============================================================
# VALIDATE GROUP ISOLATION
# ============================================================

def validate_group_isolation(dataframe: pd.DataFrame) -> None:
    original_rows = dataframe[
        dataframe["image_type"] == "original"
    ]

    group_splits = original_rows.groupby(
        "sample_id"
    )["split"].nunique()

    leaking_groups = group_splits[
        group_splits > 1
    ].index.tolist()

    if leaking_groups:
        raise ValidationError(
            "Sample groups appear in multiple splits: "
            f"{leaking_groups[:10]}"
        )

    print("[PASS] Sample groups do not cross splits.")


# ============================================================
# VALIDATE IMAGE COUNTS
# ============================================================

def validate_counts(dataframe: pd.DataFrame) -> None:
    original = dataframe[
        dataframe["image_type"] == "original"
    ]

    augmented = dataframe[
        dataframe["image_type"] == "augmented"
    ]

    expected = {
        "train_original": EXPECTED_COUNTS["train_original"],
        "validation_original": EXPECTED_COUNTS["validation_original"],
        "test_original": EXPECTED_COUNTS["test_original"],
        "train_augmented": EXPECTED_COUNTS["train_augmented"],
    }

    actual = {
        "train_original": len(
            original[original["split"] == "train"]
        ),
        "validation_original": len(
            original[original["split"] == "validation"]
        ),
        "test_original": len(
            original[original["split"] == "test"]
        ),
        "train_augmented": len(
            augmented[augmented["split"] == "train"]
        ),
    }

    for key, expected_count in expected.items():
        actual_count = actual[key]

        print(
            f"{key:22}: {actual_count:4} "
            f"(expected {expected_count})"
        )

        if actual_count != expected_count:
            raise ValidationError(
                f"Unexpected count for {key}: "
                f"{actual_count}, expected {expected_count}"
            )

    if len(dataframe) != EXPECTED_COUNTS["total"]:
        raise ValidationError(
            f"Unexpected total: {len(dataframe)}"
        )

    print("[PASS] Dataset image counts are correct.")


# ============================================================
# VALIDATE AUGMENTATION PROVENANCE
# ============================================================

def validate_augmentation(dataframe: pd.DataFrame) -> None:
    originals = dataframe[
        dataframe["image_type"] == "original"
    ]

    augmented = dataframe[
        dataframe["image_type"] == "augmented"
    ]

    if not augmented.empty:
        invalid_splits = set(augmented["split"]) - {"train"}

        if invalid_splits:
            raise ValidationError(
                "Augmented images found outside train: "
                f"{sorted(invalid_splits)}"
            )

    train_originals = originals[
        originals["split"] == "train"
    ]

    source_lookup = {
        row["filename"]: row
        for row in train_originals.to_dict("records")
    }

    for row in augmented.to_dict("records"):
        source_filename = row["source_filename"]

        if not source_filename:
            raise ValidationError(
                f"Missing source filename: {row['filename']}"
            )

        source = source_lookup.get(source_filename)

        if source is None:
            raise ValidationError(
                f"Augmentation source is not a train original: "
                f"{source_filename}"
            )

        if row["sample_id"] != source["sample_id"]:
            raise ValidationError(
                f"Sample ID mismatch: {row['filename']}"
            )

        if row["class"] != source["class"]:
            raise ValidationError(
                f"Class mismatch: {row['filename']}"
            )

        if row["augmentation_method"] not in AUGMENTATION_METHODS:
            raise ValidationError(
                f"Unknown augmentation method: "
                f"{row['augmentation_method']}"
            )

        if not row["sha256"]:
            raise ValidationError(
                f"Missing SHA-256: {row['filename']}"
            )

    print("[PASS] Augmentation provenance is valid.")
    print("[PASS] Validation and test contain originals only.")


# ============================================================
# VALIDATE FILE EXISTENCE
# ============================================================

def validate_files(
    dataframe: pd.DataFrame,
    verify_hashes: bool = False,
) -> None:
    missing_processed = []
    missing_raw = []
    hash_errors = []

    original_rows = dataframe[
        dataframe["image_type"] == "original"
    ]

    for row in dataframe.to_dict("records"):
        filename = row["filename"]
        split = row["split"]

        processed_path = find_image(
            PROCESSED_DIR / split,
            filename,
        )

        if processed_path is None:
            missing_processed.append(filename)
            continue

        if verify_hashes:
            actual_hash = sha256_file(processed_path)

            if actual_hash.lower() != row["sha256"].lower():
                hash_errors.append(filename)

    for row in original_rows.to_dict("records"):
        filename = row["filename"]

        raw_path = find_image(RAW_DIR, filename)

        if raw_path is None:
            missing_raw.append(filename)

    if missing_processed:
        raise ValidationError(
            f"Missing processed images ({len(missing_processed)}): "
            f"{missing_processed[:10]}"
        )

    if missing_raw:
        raise ValidationError(
            f"Missing raw images ({len(missing_raw)}): "
            f"{missing_raw[:10]}"
        )

    if hash_errors:
        raise ValidationError(
            f"SHA-256 mismatches ({len(hash_errors)}): "
            f"{hash_errors[:10]}"
        )

    print(
        f"[PASS] All {len(dataframe)} processed images exist."
    )
    print(
        f"[PASS] All {len(original_rows)} raw originals exist."
    )

    if verify_hashes:
        print("[PASS] SHA-256 verification completed.")


# ============================================================
# VALIDATE SPLIT CSV FILES
# ============================================================

def validate_split_csvs(dataframe: pd.DataFrame) -> None:
    for split in SPLITS:
        csv_path = METADATA_DIR / f"{split}.csv"

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Split CSV not found: {csv_path}"
            )

        split_csv = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )

        require_columns(
            split_csv,
            {"filename", "sample_id", "class"},
            f"{split}.csv",
        )

        expected = set(
            dataframe.loc[
                (dataframe["split"] == split)
                & (dataframe["image_type"] == "original"),
                "filename",
            ]
        )

        actual = set(split_csv["filename"])

        if actual != expected:
            raise ValidationError(
                f"{split}.csv does not match original records "
                "in dataset_manifest.csv."
            )

    print("[PASS] Original split CSV files match the manifest.")


# ============================================================
# SUMMARY
# ============================================================

def print_summary(dataframe: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DATASET VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total images: {len(dataframe)}")

    print("\nImage types:")
    for name, count in dataframe["image_type"].value_counts().items():
        print(f"  {name:12}: {count}")

    print("\nSplits:")
    for split in SPLITS:
        subset = dataframe[dataframe["split"] == split]
        print(f"  {split:12}: {len(subset)}")

    print("\nClasses:")
    for class_name, count in (
        dataframe["class"].value_counts().items()
    ):
        print(f"  {class_name:12}: {count}")

    print("\nAugmentation methods:")
    counts = Counter(
        dataframe.loc[
            dataframe["image_type"] == "augmented",
            "augmentation_method",
        ]
    )

    for method in AUGMENTATION_METHODS:
        print(f"  {method:12}: {counts[method]}")


# ============================================================
# MAIN
# ============================================================

def validate_dataset(verify_hashes: bool = False) -> None:
    print("=" * 60)
    print("DIP_Fiber DATASET VALIDATION")
    print("=" * 60)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data root   : {DATA_ROOT}")

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {RAW_DIR}")

    if not PROCESSED_DIR.is_dir():
        raise FileNotFoundError(
            f"Processed directory not found: {PROCESSED_DIR}"
        )

    dataframe = load_manifest(MANIFEST_PATH)

    print(f"\nManifest records: {len(dataframe)}")

    print("\n[1/6] Checking manifest values...")
    validate_record_values(dataframe)
    print("[PASS] Manifest values are valid.")

    print("\n[2/6] Checking image counts...")
    validate_counts(dataframe)

    print("\n[3/6] Checking sample group isolation...")
    validate_group_isolation(dataframe)

    print("\n[4/6] Checking augmentation provenance...")
    validate_augmentation(dataframe)

    print("\n[5/6] Checking image files...")
    validate_files(dataframe, verify_hashes)

    print("\n[6/6] Checking split CSV files...")
    validate_split_csvs(dataframe)

    print_summary(dataframe)

    print("\n" + "=" * 60)
    print("[SUCCESS] DATASET VALIDATION PASSED")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the DIP_Fiber dataset."
    )

    parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Recalculate SHA-256 for all processed images.",
    )

    args = parser.parse_args()

    try:
        validate_dataset(
            verify_hashes=args.verify_hashes,
        )
    except (ValidationError, FileNotFoundError, ValueError) as exc:
        print(f"\n[FAILED] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

