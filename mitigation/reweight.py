"""
Advanced bias mitigation strategies.

Beyond the basic oversampling in training/dataset.py, this module provides:

1. Mixup with skin tone blending — augments by mixing images across skin tone groups
2. Domain adversarial training — gradient reversal to remove skin tone signal from features
3. Post-hoc threshold calibration — adjust per-group decision thresholds to equalize TPR
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# 1. Mixup augmentation across skin tone groups
# ---------------------------------------------------------------------------

def mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    skin_tone_groups: list[str],
    alpha: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Cross-group Mixup: preferentially mix samples from different skin tone groups.

    Standard Mixup mixes random pairs. Here we bias pairing so that a "light"
    image is mixed with a "dark" or "medium" one. This forces the model to learn
    features that are consistent across skin tones.

    Returns: mixed_images, labels_a, labels_b, lambda
    """
    batch_size = images.size(0)
    lam = np.random.beta(alpha, alpha)

    # Group indices by skin tone
    tone_to_indices = {}
    for i, tone in enumerate(skin_tone_groups):
        tone_to_indices.setdefault(tone, []).append(i)

    # Build cross-group pairs where possible
    indices_b = []
    tones = list(skin_tone_groups)
    all_tones = sorted(set(tones))

    for i, tone in enumerate(tones):
        # Find a different tone to mix with
        other_tones = [t for t in all_tones if t != tone and t in tone_to_indices]
        if other_tones:
            partner_tone = np.random.choice(other_tones)
            j = np.random.choice(tone_to_indices[partner_tone])
        else:
            j = np.random.randint(0, batch_size)
        indices_b.append(j)

    indices_b = torch.tensor(indices_b, dtype=torch.long)
    images_b = images[indices_b]
    labels_b = labels[indices_b]

    mixed = lam * images + (1 - lam) * images_b
    return mixed, labels, labels_b, lam


def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ---------------------------------------------------------------------------
# 2. Gradient Reversal Layer for adversarial debiasing
# ---------------------------------------------------------------------------

class GradientReversalFunction(torch.autograd.Function):
    """
    Reverses gradients during backprop.
    Used to make the feature extractor learn representations that
    do NOT encode skin tone information.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grads: torch.Tensor):
        return -ctx.lambda_ * grads, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)


class SkinToneDiscriminator(nn.Module):
    """
    Auxiliary head that tries to predict skin tone from features.
    Combined with gradient reversal, it forces the backbone to learn
    skin-tone-invariant representations.

    Usage:
      features = backbone(images)
      reversed_features = gradient_reversal(features)
      tone_logits = discriminator(reversed_features)
      tone_loss = ce(tone_logits, tone_labels)
      (tone_loss.backward() will push backbone to NOT encode skin tone)
    """

    def __init__(self, feature_dim: int, num_tone_groups: int = 3, lambda_: float = 0.1):
        super().__init__()
        self.reversal = GradientReversalLayer(lambda_=lambda_)
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_tone_groups),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        reversed_feats = self.reversal(features)
        return self.fc(reversed_feats)


# ---------------------------------------------------------------------------
# 3. Post-hoc threshold calibration to equalize sensitivity across groups
# ---------------------------------------------------------------------------

def calibrate_thresholds(
    predictions_csv: str,
    target_metric: str = "sensitivity",
    target_value: float = 0.80,
    melanoma_class_idx: int = 4,
) -> dict[str, float]:
    """
    Compute per-skin-tone-group decision thresholds that achieve
    equal sensitivity (True Positive Rate) for melanoma detection.

    This is a post-processing fairness intervention:
    instead of a global threshold of 0.5, use separate thresholds
    per group so each group achieves the target sensitivity.

    Args:
        predictions_csv: CSV with columns [label, prob_mel, skin_tone_group]
        target_value: Desired sensitivity for each group
        melanoma_class_idx: Index of the melanoma class

    Returns:
        {group_name: threshold}
    """
    df = pd.read_csv(predictions_csv)
    thresholds = {}

    for group in df["skin_tone_group"].unique():
        if group == "unknown":
            continue
        group_df = df[df["skin_tone_group"] == group]
        y_true = (group_df["label"] == melanoma_class_idx).astype(int).values
        y_score = group_df["prob_mel"].values

        # Sweep thresholds from 0.1 to 0.9
        best_threshold = 0.5
        best_diff = float("inf")

        for thresh in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_score >= thresh).astype(int)
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            sensitivity = tp / (tp + fn + 1e-9)
            diff = abs(sensitivity - target_value)
            if diff < best_diff:
                best_diff = diff
                best_threshold = thresh

        thresholds[group] = round(best_threshold, 3)
        achieved_sens = None
        y_pred = (y_score >= best_threshold).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        achieved_sens = tp / (tp + fn + 1e-9)
        print(f"  Group '{group}': threshold={best_threshold:.3f}, achieved sensitivity={achieved_sens:.4f}")

    return thresholds


def apply_calibrated_thresholds(
    predictions_csv: str,
    thresholds: dict[str, float],
    melanoma_class_idx: int = 4,
) -> pd.DataFrame:
    """
    Apply per-group thresholds to predictions and recompute final labels.
    Returns updated predictions DataFrame.
    """
    df = pd.read_csv(predictions_csv)
    df["calibrated_pred"] = df["pred"].copy()  # Default to original prediction

    for group, threshold in thresholds.items():
        mask = df["skin_tone_group"] == group
        mel_prob = df.loc[mask, "prob_mel"]

        # Override prediction: classify as melanoma if prob >= group threshold
        df.loc[mask & (mel_prob >= threshold), "calibrated_pred"] = melanoma_class_idx
        df.loc[mask & (mel_prob < threshold), "calibrated_pred"] = df.loc[
            mask & (mel_prob < threshold), "pred"
        ]

    return df


if __name__ == "__main__":
    print("Mitigation module. Import and use individual functions as needed.")
    print("For threshold calibration, run:")
    print("  from mitigation.reweight import calibrate_thresholds, apply_calibrated_thresholds")
    print("  thresholds = calibrate_thresholds('results/predictions_baseline.csv')")
    print("  calibrated_df = apply_calibrated_thresholds('results/predictions_baseline.csv', thresholds)")
