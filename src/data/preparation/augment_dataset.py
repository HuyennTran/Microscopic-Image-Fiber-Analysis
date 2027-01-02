
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
METADATA_DIR = DATA_DIR / "metadata"

TRAIN_CSV = METADATA_DIR / "train.csv"
LABELS_CSV = METADATA_DIR / "dataset_labels.csv"

MANIFEST_PATH = METADATA_DIR / "augmentation_manifest.csv"

BASE_SEED = 42

EXPERIMENTS = ["A1", "A2", "A3", "A4", "A5"]

VALID_CLASSES = {"Natural", "Artificial", "Mix"}

MANIFEST_COLUMNS = [
    "filename",
    "source_filename",
    "sample_id",
    "class",
    "experiment",
    "variant",
    "seed",
    "parameters",
    "output_sha256",
]


# ============================================================
# UTILITIES
# ============================================================

def normalize_columns(df):
    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]
    return df


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def stable_seed(filename, experiment, variant):
    key = f"{BASE_SEED}|{filename}|{experiment}|{variant}"
    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def load_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def save_manifest(manifest):
    temporary_path = MANIFEST_PATH.with_name(
        MANIFEST_PATH.name + ".tmp"
    )

    manifest.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temporary_path, MANIFEST_PATH)


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(
            f"Train CSV not found: {TRAIN_CSV}. "
            "Run scripts/split.py first."
        )

    if not LABELS_CSV.is_file():
        raise FileNotFoundError(
            f"Labels CSV not found: {LABELS_CSV}"
        )

    train = normalize_columns(
        pd.read_csv(TRAIN_CSV)
    )

    labels = normalize_columns(
        pd.read_csv(LABELS_CSV)
    )

    if "filename" not in train.columns:
        raise ValueError("train.csv must contain filename.")

    required_labels = {"filename", "sample_id", "class"}

    if not required_labels.issubset(labels.columns):
        raise ValueError(
            "dataset_labels.csv must contain "
            "filename, sample_id and class."
        )

    if train["filename"].isna().any():
        raise ValueError("Empty filename in train.csv.")

    if train["filename"].duplicated().any():
        raise ValueError("Duplicate filename in train.csv.")

    if labels["filename"].duplicated().any():
        raise ValueError(
            "Duplicate filename in dataset_labels.csv."
        )

    train = train[["filename"]].merge(
        labels[["filename", "sample_id", "class"]],
        on="filename",
        how="left",
        validate="one_to_one",
    )

    if train[["sample_id", "class"]].isna().any().any():
        raise ValueError(
            "Missing sample_id or class in Train metadata."
        )

    train["filename"] = train["filename"].astype(str)
    train["sample_id"] = train["sample_id"].astype(str)
    train["class"] = train["class"].astype(str)

    invalid_classes = set(train["class"]) - VALID_CLASSES

    if invalid_classes:
        raise ValueError(
            f"Invalid classes: {sorted(invalid_classes)}"
        )

    missing_raw = [
        name for name in train["filename"]
        if not (RAW_DIR / name).is_file()
    ]

    missing_train = [
        name for name in train["filename"]
        if not (TRAIN_DIR / name).is_file()
    ]

    if missing_raw:
        raise FileNotFoundError(
            "Missing source images in raw/: "
            + ", ".join(missing_raw[:10])
        )

    if missing_train:
        raise FileNotFoundError(
            "Missing original images in train/. "
            "Run scripts/split.py first: "
            + ", ".join(missing_train[:10])
        )

    return train


# ============================================================
# MANIFEST
# ============================================================

def load_manifest():
    if not MANIFEST_PATH.is_file():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype=str,
        keep_default_na=False,
    )

    missing = set(MANIFEST_COLUMNS) - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing)}"
        )

    manifest = manifest[MANIFEST_COLUMNS].copy()

    if manifest["filename"].duplicated().any():
        raise ValueError("Duplicate filenames in manifest.")

    keys = list(zip(
        manifest["source_filename"],
        manifest["experiment"],
        manifest["variant"],
    ))

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate augmentation records.")

    return manifest


# ============================================================
# AUGMENTATION METHODS
# ============================================================

def geometric_augmentation(image, rng):
    angle = int(rng.choice([90, 180, 270]))
    image = image.rotate(angle, expand=True)

    horizontal = bool(rng.integers(0, 2))
    vertical = bool(rng.integers(0, 2))

    if horizontal:
        image = ImageOps.mirror(image)

    if vertical:
        image = ImageOps.flip(image)

    return image, {
        "rotation": angle,
        "horizontal_flip": horizontal,
        "vertical_flip": vertical,
    }


def brightness_contrast_augmentation(image, rng):
    brightness = float(rng.uniform(0.95, 1.05))
    contrast = float(rng.uniform(0.95, 1.05))

    image = ImageEnhance.Brightness(
        image
    ).enhance(brightness)

    image = ImageEnhance.Contrast(
        image
    ).enhance(contrast)

    return image, {
        "brightness_factor": round(brightness, 5),
        "contrast_factor": round(contrast, 5),
    }


def gamma_augmentation(
    image,
    rng,
    gamma_range=(0.95, 1.05),
):
    gamma = float(rng.uniform(*gamma_range))

    array = np.asarray(
        image,
        dtype=np.float32,
    ) / 255.0

    array = np.power(array, gamma)

    array = np.clip(
        array * 255.0,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(array), {
        "gamma": round(gamma, 5),
    }


def gaussian_noise_augmentation(
    image,
    rng,
    sigma_range=(2.0, 3.0),
):
    sigma = float(rng.uniform(*sigma_range))

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=array.shape,
    )

    array = np.clip(
        array + noise,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(array), {
        "noise_sigma": round(sigma, 5),
    }


def combined_augmentation(image, rng):
    parameters = {}

    image, params = geometric_augmentation(image, rng)
    parameters.update(params)

    image, params = brightness_contrast_augmentation(
        image, rng
    )
    parameters.update(params)

    image, params = gamma_augmentation(
        image,
        rng,
        gamma_range=(0.97, 1.03),
    )
    parameters.update(params)

    image, params = gaussian_noise_augmentation(
        image,
        rng,
        sigma_range=(2.0, 2.5),
    )
    parameters.update(params)

    return image, parameters


def apply_augmentation(image, experiment, rng):
    methods = {
        "A1": geometric_augmentation,
        "A2": brightness_contrast_augmentation,
        "A3": gamma_augmentation,
        "A4": gaussian_noise_augmentation,
        "A5": combined_augmentation,
    }

    if experiment not in methods:
        raise ValueError(f"Unknown experiment: {experiment}")

    return methods[experiment](image, rng)


# ============================================================
# GENERATION
# ============================================================

def generate(args):
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    train = load_metadata()
    manifest = load_manifest()

    existing_keys = set(zip(
        manifest["source_filename"],
        manifest["experiment"],
        manifest["variant"],
    ))

    existing_filenames = set(manifest["filename"])

    # Prevent collisions when different source files share a stem.
    output_names = {}

    for filename in train["filename"]:
        stem = Path(filename).stem

        if stem in output_names and output_names[stem] != filename:
            raise ValueError(
                "Two source images have the same filename stem: "
                f"{output_names[stem]} and {filename}. "
                "Rename them before augmentation."
            )

        output_names[stem] = filename

    created = 0
    skipped = 0

    print("=" * 65)
    print("TRAIN DATA AUGMENTATION")
    print("=" * 65)
    print(f"Original Train images: {len(train)}")
    print(f"Variants per experiment: {args.variants}")
    print(f"Experiments: {', '.join(args.experiments)}")
    print(f"Output directory: {TRAIN_DIR}")

    for experiment in args.experiments:
        experiment_created = 0
        experiment_skipped = 0

        print(f"\n[{experiment}]")

        for row in train.to_dict("records"):
            source_filename = row["filename"]
            sample_id = row["sample_id"]
            class_name = row["class"]

            source_path = RAW_DIR / source_filename
            source_stem = Path(source_filename).stem

            for variant_number in range(1, args.variants + 1):
                variant = f"aug{variant_number:03d}"

                key = (
                    source_filename,
                    experiment,
                    variant,
                )

                output_filename = (
                    f"{source_stem}__{experiment}__{variant}.png"
                )

                output_path = TRAIN_DIR / output_filename

                if key in existing_keys:
                    record = manifest[
                        (manifest["source_filename"] == source_filename)
                        & (manifest["experiment"] == experiment)
                        & (manifest["variant"] == variant)
                    ].iloc[0]

                    if not output_path.is_file():
                        raise FileNotFoundError(
                            f"Manifest references missing image: {output_path}"
                        )

                    if sha256_file(output_path) != record["output_sha256"]:
                        raise ValueError(
                            f"SHA-256 mismatch: {output_path}"
                        )

                    experiment_skipped += 1
                    skipped += 1
                    continue

                if output_filename in existing_filenames:
                    raise FileExistsError(
                        f"Filename already registered: {output_filename}"
                    )

                if output_path.exists():
                    raise FileExistsError(
                        "Output exists but is not recorded in manifest: "
                        f"{output_path}"
                    )

                seed = stable_seed(
                    source_filename,
                    experiment,
                    variant_number,
                )

                rng = np.random.default_rng(seed)

                image = load_image(source_path)
                original_size = image.size

                augmented, parameters = apply_augmentation(
                    image,
                    experiment,
                    rng,
                )

                if augmented.size != original_size:
                    raise RuntimeError(
                        f"Image dimensions changed: {source_filename}"
                    )

                augmented.save(output_path, format="PNG")

                record = {
                    "filename": output_filename,
                    "source_filename": source_filename,
                    "sample_id": sample_id,
                    "class": class_name,
                    "experiment": experiment,
                    "variant": variant,
                    "seed": seed,
                    "parameters": json.dumps(
                        parameters,
                        ensure_ascii=False,
                    ),
                    "output_sha256": sha256_file(output_path),
                }

                manifest = pd.concat(
                    [
                        manifest,
                        pd.DataFrame(
                            [record],
                            columns=MANIFEST_COLUMNS,
                        ),
                    ],
                    ignore_index=True,
                )

                existing_keys.add(key)
                existing_filenames.add(output_filename)

                # Save after every generated image for recovery.
                save_manifest(manifest)

                experiment_created += 1
                created += 1

        print(f"  Created: {experiment_created}")
        print(f"  Skipped and verified: {experiment_skipped}")

    print("\n" + "=" * 65)
    print("AUGMENTATION COMPLETED")
    print("=" * 65)
    print(f"Original Train images: {len(train)}")
    print(f"New augmented images: {created}")
    print(f"Existing images skipped: {skipped}")
    print(f"Manifest records: {len(manifest)}")
    print(f"Train directory: {TRAIN_DIR}")


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate augmentation directly inside train/."
    )

    parser.add_argument(
        "--variants",
        type=int,
        default=1,
        help="Number of variants per source image per experiment.",
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENTS,
        default=EXPERIMENTS,
        help="Selected augmentation experiments.",
    )

    args = parser.parse_args()

    if args.variants < 1:
        parser.error("--variants must be at least 1.")

    generate(args)


if __name__ == "__main__":
    main()
