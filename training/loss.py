"""
Loss functions for skin lesion classification with bias mitigation.

Includes:
- Focal Loss: Down-weights easy examples, improves rare-class performance
- Class-weighted cross-entropy
- Adversarial debiasing loss (penalizes encoding of skin tone information)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Heavily imbalanced datasets (like HAM10000 where 'nv' class
    is ~67% of data) benefit from focal loss over vanilla CE.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # Per-class weights tensor
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class SkinToneAdversarialLoss(nn.Module):
    """
    Adversarial debiasing: penalize the feature extractor for encoding
    skin tone information that is not relevant to diagnosis.

    Usage:
      1. Train a small 'skin tone predictor' on top of frozen features
      2. Add -lambda * skin_tone_loss to the main task loss
      3. This pushes the backbone to produce skin-tone-invariant features

    This implements gradient reversal at the loss level (simpler than GRL).
    """

    def __init__(self, lambda_adv: float = 0.1):
        super().__init__()
        self.lambda_adv = lambda_adv
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        skin_tone_logits: torch.Tensor,
        skin_tone_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns adversarial loss term (negated cross entropy).
        Add this to the main classification loss to confuse the skin tone predictor.
        """
        adv_loss = self.ce(skin_tone_logits, skin_tone_labels)
        return -self.lambda_adv * adv_loss  # Negative: we WANT to confuse the predictor


def compute_class_weights(label_counts: dict, num_classes: int, device: str = "cpu") -> torch.Tensor:
    """
    Compute inverse-frequency class weights for weighted cross entropy.

    Args:
        label_counts: {class_idx: count}
        num_classes: Total number of classes
    Returns:
        Tensor of shape (num_classes,)
    """
    counts = torch.zeros(num_classes)
    for idx, count in label_counts.items():
        counts[idx] = count

    # Inverse frequency, normalized
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights.to(device)
