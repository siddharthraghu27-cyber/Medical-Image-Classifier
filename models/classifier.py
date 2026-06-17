"""
Skin lesion classifier based on EfficientNet-B3 pretrained on ImageNet.

Architecture:
- EfficientNet-B3 backbone (pretrained)
- Dropout for regularization
- Linear classification head for 7 HAM10000 classes

We expose the feature embeddings so downstream bias analysis
can inspect representation per skin tone group.
"""

import torch
import torch.nn as nn
import timm


NUM_CLASSES = 7

# ImageNet normalization stats (used since we fine-tune from ImageNet weights)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Input resolution for EfficientNet-B3
INPUT_SIZE = 300


class SkinLesionClassifier(nn.Module):
    """
    EfficientNet-B3 fine-tuned for skin lesion classification.

    Args:
        num_classes: Number of output classes (default 7 for HAM10000).
        pretrained: Whether to load ImageNet pretrained weights.
        dropout_rate: Dropout before classifier head.
        freeze_backbone: If True, freeze all backbone layers (linear probe mode).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            num_classes=0,  # Remove the default classifier head
        )
        self.feature_dim = self.backbone.num_features  # 1536 for B3

        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)          # (B, feature_dim)
        features = self.dropout(features)
        logits = self.classifier(features)   # (B, num_classes)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature embeddings (useful for bias analysis / t-SNE)."""
        with torch.no_grad():
            features = self.backbone(x)
        return features


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
    freeze_backbone: bool = False,
    device: str = "cpu",
) -> SkinLesionClassifier:
    model = SkinLesionClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        freeze_backbone=freeze_backbone,
    )
    model = model.to(device)
    return model


def get_transforms(train: bool = True):
    """
    Return torchvision transforms for train or eval mode.
    Augmentations for training include flips, color jitter, and random crops
    to improve generalization across skin tone presentations.
    """
    import torchvision.transforms as T

    if train:
        return T.Compose([
            T.Resize((INPUT_SIZE + 32, INPUT_SIZE + 32)),
            T.RandomCrop(INPUT_SIZE),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            T.RandomRotation(degrees=20),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize((INPUT_SIZE, INPUT_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
