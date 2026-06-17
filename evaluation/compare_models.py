"""
Compare baseline vs debiased model metrics side by side.

Run this after both models have been evaluated:
  python evaluation/compare_models.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path(__file__).parent.parent / "results"


def compare():
    baseline_path = RESULTS_DIR / "bias_metrics_baseline.csv"
    debiased_path = RESULTS_DIR / "bias_metrics_debiased.csv"

    if not baseline_path.exists() or not debiased_path.exists():
        print("Run evaluate_bias.py for both baseline and debiased models first.")
        return

    baseline_df = pd.read_csv(baseline_path)
    debiased_df = pd.read_csv(debiased_path)

    baseline_df["model"] = "baseline"
    debiased_df["model"] = "debiased"

    combined = pd.concat([baseline_df, debiased_df])

    print("=" * 70)
    print("MODEL COMPARISON: Baseline vs Debiased")
    print("=" * 70)

    metrics = ["balanced_accuracy", "melanoma_sensitivity", "auc_macro"]
    groups = ["all", "light", "medium", "dark"]

    comparison_rows = []
    for group in groups:
        b_row = baseline_df[baseline_df["group"] == group]
        d_row = debiased_df[debiased_df["group"] == group]
        if b_row.empty or d_row.empty:
            continue
        row = {"group": group}
        for m in metrics:
            b_val = b_row[m].values[0]
            d_val = d_row[m].values[0]
            delta = d_val - b_val if (b_val is not None and d_val is not None) else None
            row[f"baseline_{m}"] = b_val
            row[f"debiased_{m}"] = d_val
            row[f"delta_{m}"] = round(delta, 4) if delta is not None else None
        comparison_rows.append(row)

    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df.to_string(index=False))
    comp_df.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    # Plot: melanoma sensitivity by skin tone group
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Baseline vs Debiased: Performance by Skin Tone", fontsize=14)

    for ax, metric in zip(axes, metrics):
        plot_data = []
        for group in groups:
            for model, df in [("Baseline", baseline_df), ("Debiased", debiased_df)]:
                row = df[df["group"] == group]
                if not row.empty and row[metric].values[0] is not None:
                    plot_data.append({
                        "Skin Tone Group": group,
                        "Model": model,
                        "Value": row[metric].values[0],
                    })

        plot_df = pd.DataFrame(plot_data)
        if not plot_df.empty:
            sns.barplot(
                data=plot_df,
                x="Skin Tone Group",
                y="Value",
                hue="Model",
                ax=ax,
                palette={"Baseline": "#FF6B6B", "Debiased": "#4ECDC4"},
            )
            ax.set_title(metric.replace("_", " ").title())
            ax.set_ylim(0, 1.05)
            ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nComparison chart saved to {RESULTS_DIR / 'model_comparison.png'}")

    # Report whether debiasing helped
    dark_b = baseline_df[baseline_df["group"] == "dark"]["melanoma_sensitivity"].values
    dark_d = debiased_df[debiased_df["group"] == "dark"]["melanoma_sensitivity"].values

    if len(dark_b) and len(dark_d):
        improvement = dark_d[0] - dark_b[0]
        if improvement > 0:
            print(f"\n✓ Debiasing improved melanoma sensitivity on dark skin tones by {improvement:.4f}")
        else:
            print(f"\n⚠️  Debiasing did not improve dark skin tone sensitivity ({improvement:+.4f})")
            print("   Consider trying: adversarial debiasing, augmentation-based approaches,")
            print("   or incorporating the Fitzpatrick17k auxiliary dataset.")


if __name__ == "__main__":
    compare()
