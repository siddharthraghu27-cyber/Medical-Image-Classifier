"""
Bias evaluation: measure model performance stratified by skin tone group.

Metrics computed per skin tone group and per class:
- Accuracy
- Balanced accuracy
- AUC-ROC (one-vs-rest)
- Sensitivity (recall) per class
- Specificity per class
- Equal Opportunity difference (gap in true positive rate between groups)

This is the core fairness analysis that will reveal whether the model
performs worse on darker skin tones.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.classifier import build_model, get_transforms, NUM_CLASSES
from training.dataset import HAM10000Dataset

LABEL_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def collect_predictions(model, loader, device) -> pd.DataFrame:
    """Run inference and collect predictions, probabilities, and metadata."""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_skin_tones = []
    all_image_ids = []

    for batch in tqdm(loader, desc="Inference"):
        images = batch["image"].to(device)
        labels = batch["label"]

        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.append(probs)
        all_skin_tones.extend(batch["skin_tone_group"])
        all_image_ids.extend(batch["image_id"])

    all_probs = np.vstack(all_probs)

    df = pd.DataFrame({
        "image_id": all_image_ids,
        "label": all_labels,
        "pred": all_preds,
        "skin_tone_group": all_skin_tones,
    })
    for i, name in enumerate(LABEL_NAMES):
        df[f"prob_{name}"] = all_probs[:, i]

    return df


def metrics_for_group(df: pd.DataFrame, group_name: str = "all") -> dict:
    """Compute classification metrics for a subset of predictions."""
    y_true = df["label"].values
    y_pred = df["pred"].values
    prob_cols = [f"prob_{n}" for n in LABEL_NAMES]
    y_prob = df[prob_cols].values

    acc = (y_true == y_pred).mean()
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # AUC only computable if all classes present
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    # Melanoma-specific metrics (class index 4)
    mel_idx = LABEL_NAMES.index("mel")
    mel_true = (y_true == mel_idx).astype(int)
    mel_pred = (y_pred == mel_idx).astype(int)
    mel_tp = ((mel_pred == 1) & (mel_true == 1)).sum()
    mel_fn = ((mel_pred == 0) & (mel_true == 1)).sum()
    mel_tn = ((mel_pred == 0) & (mel_true == 0)).sum()
    mel_fp = ((mel_pred == 1) & (mel_true == 0)).sum()

    mel_sensitivity = mel_tp / (mel_tp + mel_fn + 1e-9)
    mel_specificity = mel_tn / (mel_tn + mel_fp + 1e-9)

    return {
        "group": group_name,
        "n_samples": len(df),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "auc_macro": round(auc, 4) if not np.isnan(auc) else None,
        "melanoma_sensitivity": round(mel_sensitivity, 4),
        "melanoma_specificity": round(mel_specificity, 4),
    }


def compute_equity_scaled_auc(group_metrics: list[dict]) -> float:
    """
    ES-AUC (Equity Scaled AUC): overall AUC penalized by variance across groups.
    A lower variance across groups means more equitable performance.

    ES-AUC = mean(AUC_groups) * (1 - std(AUC_groups))
    """
    aucs = [m["auc_macro"] for m in group_metrics if m["auc_macro"] is not None]
    if len(aucs) < 2:
        return float("nan")
    return np.mean(aucs) * (1 - np.std(aucs))


def plot_bias_report(group_metrics: list[dict], mode: str, output_dir: Path):
    """Generate visual bias report comparing metrics across skin tone groups."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(group_metrics)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Bias Analysis — {mode} model", fontsize=14, fontweight="bold")

    metrics_to_plot = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("melanoma_sensitivity", "Melanoma Sensitivity (Recall)"),
        ("auc_macro", "Macro AUC-ROC"),
    ]

    colors = {"light": "#4CAF50", "medium": "#FF9800", "dark": "#F44336", "unknown": "#9E9E9E", "all": "#2196F3"}

    for ax, (metric, title) in zip(axes, metrics_to_plot):
        groups = df["group"].tolist()
        values = df[metric].tolist()
        bar_colors = [colors.get(g, "#9E9E9E") for g in groups]

        bars = ax.bar(groups, values, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_ylim(0, 1.05)

        for bar, val in zip(bars, values):
            if val is not None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        # Highlight disparity
        valid_vals = [v for v in values if v is not None and not np.isnan(v)]
        if len(valid_vals) >= 2:
            disparity = max(valid_vals) - min(valid_vals)
            ax.set_xlabel(f"Disparity: {disparity:.3f}", fontsize=9, color="red" if disparity > 0.05 else "green")

    plt.tight_layout()
    plt.savefig(output_dir / f"bias_report_{mode}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Bias report saved to {output_dir / f'bias_report_{mode}.png'}")


def run_bias_evaluation(mode: str = "baseline"):
    device = get_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_csv = PROCESSED_DIR / "manifest.csv"
    ckpt_path = CHECKPOINT_DIR / f"best_{mode}.pt"

    if not ckpt_path.exists():
        print(f"Checkpoint not found at {ckpt_path}. Train the model first.")
        return

    # Load model
    model = build_model(num_classes=NUM_CLASSES, pretrained=False, device=device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded {mode} model (val_acc={checkpoint.get('val_acc', '?'):.4f})")

    # Test set
    test_dataset = HAM10000Dataset(
        manifest_csv=str(manifest_csv),
        split="test",
        transform=get_transforms(train=False),
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    # Collect predictions
    pred_df = collect_predictions(model, test_loader, device)
    pred_df.to_csv(RESULTS_DIR / f"predictions_{mode}.csv", index=False)

    # Compute metrics: overall + per skin tone group
    results = []
    results.append(metrics_for_group(pred_df, group_name="all"))

    for group in ["light", "medium", "dark"]:
        group_df = pred_df[pred_df["skin_tone_group"] == group]
        if len(group_df) > 10:
            results.append(metrics_for_group(group_df, group_name=group))
        else:
            print(f"Warning: Too few samples for group '{group}' ({len(group_df)}), skipping.")

    # Print summary table
    results_df = pd.DataFrame(results)
    print(f"\n{'='*60}")
    print(f"BIAS EVALUATION REPORT — {mode.upper()} MODEL")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

    # Compute and print equity-scaled AUC
    group_only = [r for r in results if r["group"] != "all"]
    es_auc = compute_equity_scaled_auc(group_only)
    print(f"\nEquity-Scaled AUC: {es_auc:.4f}")
    print("  (Higher = better + more equitable performance across skin tones)")

    # Check for disparity
    mel_sensitivities = {r["group"]: r["melanoma_sensitivity"] for r in results if r["group"] != "all"}
    if mel_sensitivities:
        max_group = max(mel_sensitivities, key=mel_sensitivities.get)
        min_group = min(mel_sensitivities, key=mel_sensitivities.get)
        disparity = mel_sensitivities[max_group] - mel_sensitivities[min_group]

        print(f"\nMelanoma Detection Sensitivity Disparity:")
        for g, s in mel_sensitivities.items():
            print(f"  {g:8s}: {s:.4f}")
        print(f"  Gap ({max_group} vs {min_group}): {disparity:.4f}")

        if disparity > 0.05:
            print("\n  ⚠️  Significant disparity detected (>5%). See bias_analysis.md for causes.")
        else:
            print("\n  ✓  Disparity within acceptable range (<5%).")

    # Save results
    results_df.to_csv(RESULTS_DIR / f"bias_metrics_{mode}.csv", index=False)
    plot_bias_report(results, mode=mode, output_dir=RESULTS_DIR)

    # Confusion matrices per group
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, result in zip(axes, results):
        group = result["group"]
        sub_df = pred_df if group == "all" else pred_df[pred_df["skin_tone_group"] == group]
        cm = confusion_matrix(sub_df["label"], sub_df["pred"], labels=list(range(NUM_CLASSES)))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

        sns.heatmap(
            cm_norm,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            cbar=False,
        )
        ax.set_title(f"Confusion Matrix ({group})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"confusion_matrices_{mode}.png", dpi=150, bbox_inches="tight")
    plt.close()

    return results_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "debiased"], default="baseline")
    args = parser.parse_args()
    run_bias_evaluation(args.mode)
