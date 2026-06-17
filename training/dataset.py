"""
PyTorch Dataset for HAM10000 skin lesion classification.
Supports per-sample weights for bias mitigation (reweighting).
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class HAM10000Dataset(Dataset):
    """
    Args:
        manifest_csv: Path to the processed manifest CSV.
        split: One of 'train', 'val', 'test'.
        transform: Torchvision transform pipeline.
        sample_weights: Optional array of per-sample weights for resampling.
    """

    def __init__(
        self,
        manifest_csv: str,
        split: str,
        transform=None,
        sample_weights: Optional[np.ndarray] = None,
    ):
        df = pd.read_csv(manifest_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform
        self.sample_weights = sample_weights

        self.image_paths = self.df["image_path"].tolist()
        self.labels = self.df["label"].tolist()
        self.skin_tone_groups = self.df["skin_tone_group"].tolist()
        self.image_ids = self.df["image_id"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return {
            "image": img,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "skin_tone_group": self.skin_tone_groups[idx],
            "image_id": self.image_ids[idx],
        }

    def get_sample_weights(self) -> np.ndarray:
        """
        Compute inverse-frequency weights so that all classes are
        sampled equally — reduces majority class (nv) dominance.
        """
        labels = np.array(self.labels)
        class_counts = np.bincount(labels)
        class_weights = 1.0 / (class_counts + 1e-6)
        weights = class_weights[labels]
        return weights / weights.sum()


def build_weighted_sampler(dataset: HAM10000Dataset) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler for class-balanced training.
    This is the baseline reweighting to handle class imbalance.
    For skin tone debiasing, use build_skin_tone_weighted_sampler.
    """
    weights = dataset.get_sample_weights()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=len(weights),
        replacement=True,
    )


def build_skin_tone_weighted_sampler(
    dataset: HAM10000Dataset,
    tone_weight_multiplier: dict[str, float] = None,
) -> WeightedRandomSampler:
    """
    Build a sampler that oversamples underrepresented skin tone groups.

    tone_weight_multiplier: e.g. {"dark": 3.0, "medium": 1.5, "light": 1.0}
    This boosts darker skin tone samples relative to their frequency.
    """
    if tone_weight_multiplier is None:
        tone_weight_multiplier = {"dark": 3.0, "medium": 1.5, "light": 1.0, "unknown": 1.0}

    labels = np.array(dataset.labels)
    tones = np.array(dataset.skin_tone_groups)

    # Start with class-balancing weights
    class_counts = np.bincount(labels)
    class_weights = 1.0 / (class_counts + 1e-6)
    weights = class_weights[labels].copy()

    # Multiply by skin tone upsampling factor
    for tone, multiplier in tone_weight_multiplier.items():
        mask = tones == tone
        weights[mask] *= multiplier

    weights = weights / weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=len(weights),
        replacement=True,
    )
