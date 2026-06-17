"""
End-to-end pipeline runner.

Usage:
  python run_pipeline.py --step all          # Run everything
  python run_pipeline.py --step preprocess   # Just preprocess
  python run_pipeline.py --step train        # Train both models
  python run_pipeline.py --step evaluate     # Evaluate bias
  python run_pipeline.py --step compare      # Compare models
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}")
        sys.exit(result.returncode)


def main(step: str, epochs: int, batch_size: int):
    python = sys.executable

    if step in ("all", "preprocess"):
        print("\n" + "=" * 50)
        print("STEP 1: Preprocessing & ITA computation")
        print("=" * 50)
        run([python, "data/preprocess.py"])

    if step in ("all", "train"):
        print("\n" + "=" * 50)
        print("STEP 2a: Training BASELINE model (no debiasing)")
        print("=" * 50)
        run([python, "training/train.py", "--mode", "baseline",
             "--epochs", str(epochs), "--batch-size", str(batch_size)])

        print("\n" + "=" * 50)
        print("STEP 2b: Training DEBIASED model (skin tone oversampling + focal loss)")
        print("=" * 50)
        run([python, "training/train.py", "--mode", "debiased",
             "--epochs", str(epochs), "--batch-size", str(batch_size)])

    if step in ("all", "evaluate"):
        print("\n" + "=" * 50)
        print("STEP 3a: Evaluating BASELINE model bias")
        print("=" * 50)
        run([python, "evaluation/evaluate_bias.py", "--mode", "baseline"])

        print("\n" + "=" * 50)
        print("STEP 3b: Evaluating DEBIASED model bias")
        print("=" * 50)
        run([python, "evaluation/evaluate_bias.py", "--mode", "debiased"])

    if step in ("all", "compare"):
        print("\n" + "=" * 50)
        print("STEP 4: Comparing models")
        print("=" * 50)
        run([python, "evaluation/compare_models.py"])

    print("\n" + "=" * 50)
    print("Pipeline complete. Check results/ directory for charts and metrics.")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["all", "preprocess", "train", "evaluate", "compare"],
                        default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    main(args.step, args.epochs, args.batch_size)
