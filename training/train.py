"""
Training script for the skin lesion classifier.

Supports two training modes:
  1. baseline  - Standard fine-tuning (reveals bias)
  2. debiased  - Fine-tuning with skin tone oversampling + focal loss

Usage:
  python training/train.py --mode baseline --epochs 20
  python training/train.py --mode debiased --epochs 20
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import numpy as np

# Make imports work from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.classifier import build_model, get_transforms, NUM_CLASSES
from training.dataset import HAM10000Dataset, build_weighted_sampler, build_skin_tone_weighted_sampler
from training.loss import FocalLoss, compute_class_weights

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler=None,
) -> float:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.autocast(device_type=device):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def build_criterion(mode: str, manifest_csv: Path, device: str) -> nn.Module:
    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"]
    label_counts = train_df["label"].value_counts().to_dict()

    class_weights = compute_class_weights(label_counts, NUM_CLASSES, device=device)

    if mode == "debiased":
        # Focal loss with class weights is more aggressive at hard/rare cases
        criterion = FocalLoss(gamma=2.0, alpha=class_weights)
        print("Using Focal Loss with class weights (debiased mode)")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Using weighted CrossEntropyLoss (baseline mode)")

    return criterion


def train(args):
    device = get_device()
    print(f"Using device: {device}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_csv = PROCESSED_DIR / "manifest.csv"

    if not manifest_csv.exists():
        print(f"Manifest not found at {manifest_csv}. Run data/preprocess.py first.")
        return

    # Datasets
    train_dataset = HAM10000Dataset(
        manifest_csv=str(manifest_csv),
        split="train",
        transform=get_transforms(train=True),
    )
    val_dataset = HAM10000Dataset(
        manifest_csv=str(manifest_csv),
        split="val",
        transform=get_transforms(train=False),
    )

    # Sampler: debiased mode oversamples darker skin tones
    if args.mode == "debiased":
        sampler = build_skin_tone_weighted_sampler(
            train_dataset,
            tone_weight_multiplier={"dark": 3.0, "medium": 1.5, "light": 1.0, "unknown": 1.0},
        )
        print("Using skin tone oversampling sampler")
    else:
        sampler = build_weighted_sampler(train_dataset)
        print("Using class-balanced sampler")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Model
    model = build_model(
        num_classes=NUM_CLASSES,
        pretrained=True,
        dropout_rate=0.3,
        device=device,
    )

    # Two-phase training:
    # Phase 1: Freeze backbone, train head only (warm-up)
    # Phase 2: Unfreeze all, fine-tune end-to-end
    model.backbone.requires_grad_(False)

    criterion = build_criterion(args.mode, manifest_csv, device)

    # Phase 1: Head only
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.warmup_epochs
    )
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

    print(f"\n=== Phase 1: Warming up classification head ({args.warmup_epochs} epochs) ===")
    best_val_acc = 0.0

    for epoch in range(args.warmup_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(
            f"Epoch {epoch+1}/{args.warmup_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

    # Phase 2: Unfreeze all layers
    print(f"\n=== Phase 2: Full fine-tuning ({args.epochs} epochs) ===")
    model.unfreeze_backbone()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    history = []

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = CHECKPOINT_DIR / f"best_{args.mode}.pt"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "mode": args.mode,
            }, ckpt_path)
            print(f"  -> Saved best checkpoint (val_acc={val_acc:.4f})")

    # Save training history
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(CHECKPOINT_DIR / f"history_{args.mode}.csv", index=False)
    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train skin lesion classifier")
    parser.add_argument("--mode", choices=["baseline", "debiased"], default="baseline",
                        help="Training mode: baseline (reveals bias) or debiased (fixes bias)")
    parser.add_argument("--epochs", type=int, default=20, help="Fine-tuning epochs")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Head warm-up epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
