# Data loading and augmentation: stochastic transforms ONLY for train.
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .dip import apply_dip

ROOT = Path(__file__).resolve().parents[1]


class FabricDataset(Dataset):
    def __init__(self, split, method, classes, size=256):
        self.df = pd.read_csv(ROOT / "data/splits" / f"{split}.csv")
        self.train = (split == "train")
        self.method = method
        self.size = size
        self.class_to_idx = {label: i for i, label in enumerate(classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        img = cv2.imread(str(ROOT / row["path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {row['path']}")
        # All experiments use GRAYSCALE, so edge methods are compared fairly.
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.train:
            # Modest transforms; do not create augmented copies before splitting.
            if np.random.random() < 0.5:
                img = cv2.flip(img, 1)
            if np.random.random() < 0.5:
                img = cv2.flip(img, 0)
            img = np.rot90(img, k=int(np.random.randint(0, 4))).copy()
            gain = float(np.random.uniform(0.9, 1.1))
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        img = apply_dip(img, self.method)
        x = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0) / 255.0
        return x, int(self.class_to_idx[row["label"]])
