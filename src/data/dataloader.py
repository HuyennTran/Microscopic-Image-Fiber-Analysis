from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import FabricDataset


def seed_worker(worker_id: int) -> None:
    """
    Initialize random seeds for each DataLoader worker.
    """
    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    method: str = "original",
    image_size: int = 256,
    include_augmented: bool = True,
    pin_memory: bool = False,
    data_root: str | None = None,
) -> dict[str, DataLoader]:
    """
    Create DataLoaders for train, validation and test.

    Training:
        - Includes augmented images by default.
        - Shuffles samples.

    Validation and test:
        - Contain original images only.
        - Do not shuffle samples.

    Returns:
        Dictionary containing train, validation and test DataLoaders.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    datasets = {
        "train": FabricDataset(
            split="train",
            method=method,
            image_size=image_size,
            include_augmented=include_augmented,
            data_root=data_root,
        ),
        "validation": FabricDataset(
            split="validation",
            method=method,
            image_size=image_size,
            include_augmented=False,
            data_root=data_root,
        ),
        "test": FabricDataset(
            split="test",
            method=method,
            image_size=image_size,
            include_augmented=False,
            data_root=data_root,
        ),
    }

    dataloaders = {}

    for split, dataset in datasets.items():
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator if split == "train" else None,
        )

    return dataloaders