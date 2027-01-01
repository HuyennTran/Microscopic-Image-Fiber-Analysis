
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.transforms import preprocess_image
from src.dip import METHODS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"

CLASS_TO_IDX = {
    "Natural": 0,
    "Artificial": 1,
    "Mix": 2,
}

VALID_SPLITS = ("train", "validation", "test")


class FabricDataset(Dataset):
    """
    Manifest-backed dataset for textile fiber classification.

    Images are resolved from:
        data/processed/{split}/{filename}

    Training includes original and augmented images by default.
    Validation and test include original images only.

    Args:
        split: train, validation, or test.
        method: One DIP method from src.dip.METHODS.
        image_size: Target image size.
        include_augmented: Include offline augmented images in train.
        data_root: Project data directory.
    """

    def __init__(
        self,
        split: str,
        method: str = "original",
        image_size: int = 256,
        include_augmented: bool = True,
        data_root: str | Path | None = None,
    ) -> None:

        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Choose from {VALID_SPLITS}."
            )

        if method not in METHODS:
            raise ValueError(
                f"Invalid DIP method '{method}'. "
                f"Available methods: {METHODS}"
            )

        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        self.split = split
        self.method = method
        self.image_size = image_size
        self.include_augmented = (
            include_augmented if split == "train" else False
        )

        self.data_root = (
            Path(data_root).resolve()
            if data_root is not None
            else DEFAULT_DATA_ROOT.resolve()
        )

        self.manifest_path = (
            self.data_root / "metadata" / "dataset_manifest.csv"
        )

        self.processed_dir = (
            self.data_root / "processed" / self.split
        )

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        if not self.processed_dir.is_dir():
            raise FileNotFoundError(
                f"Processed directory not found: {self.processed_dir}"
            )

        self.df = self._load_split_manifest()

        if self.df.empty:
            raise ValueError(
                f"No images found for split '{self.split}'."
            )

        self.class_to_idx = CLASS_TO_IDX.copy()

    def _load_split_manifest(self) -> pd.DataFrame:
        """
        Load and filter manifest records for this split.
        """
        dataframe = pd.read_csv(
            self.manifest_path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )

        required_columns = {
            "filename",
            "class",
            "split",
            "image_type",
            "sample_id",
        }

        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing)}"
            )

        dataframe = dataframe[
            dataframe["split"].str.strip() == self.split
        ].copy()

        if not self.include_augmented:
            dataframe = dataframe[
                dataframe["image_type"] == "original"
            ].copy()

        if self.split != "train":
            dataframe = dataframe[
                dataframe["image_type"] == "original"
            ].copy()

        dataframe = dataframe.reset_index(drop=True)

        return dataframe

    def _resolve_image_path(self, filename: str) -> Path:
        """
        Resolve an image using split and filename.

        The manifest's legacy file_path column is intentionally
        not used because the current project layout is different.
        """
        filename_path = Path(filename)

        if (
            filename_path.name != filename
            or filename_path.is_absolute()
            or filename in ("", ".", "..")
        ):
            raise ValueError(
                f"Invalid image filename in manifest: {filename}"
            )

        image_path = self.processed_dir / filename

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        return image_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]

        filename = row["filename"]
        class_name = row["class"].strip()

        if class_name not in self.class_to_idx:
            raise ValueError(
                f"Unknown class '{class_name}' "
                f"for image '{filename}'."
            )

        image_path = self._resolve_image_path(filename)

        image = preprocess_image(
            image_path=image_path,
            image_size=self.image_size,
            method=self.method,
        )

        image_tensor = torch.from_numpy(image)

        label = self.class_to_idx[class_name]

        return image_tensor, label

    def get_class_distribution(self) -> dict[str, int]:
        """
        Return the number of images per class in this dataset.
        """
        counts = self.df["class"].value_counts().to_dict()

        return {
            class_name: int(counts.get(class_name, 0))
            for class_name in CLASS_TO_IDX
        }

    def get_sample_info(self, index: int) -> dict[str, str]:
        """
        Return manifest metadata for a dataset record.
        """
        if index < 0 or index >= len(self):
            raise IndexError(index)

        row = self.df.iloc[index]

        return {
            "filename": row["filename"],
            "class": row["class"],
            "sample_id": row["sample_id"],
            "split": row["split"],
            "image_type": row["image_type"],
        }
