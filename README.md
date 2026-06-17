# Skin Lesion Classifier — Bias Detection & Mitigation

Detects skin lesions (including melanoma) using HAM10000, with full bias analysis  
across skin tone groups and bias mitigation strategies.

## The Problem

Dermatology AI models trained on HAM10000 perform significantly worse on patients with  
darker skin tones (Fitzpatrick IV-VI), primarily because the dataset is ~75-80% lighter  
skin tone images. This leads to higher rates of missed melanoma diagnoses in minority populations.

## Setup

```bash
pip install -r requirements.txt
```

## Data

1. Download the dataset:
```bash
python data/download_ham10000.py
```

2. Follow the on-screen instructions to download images via the ISIC CLI (~3.5 GB):
```bash
pip install isic-cli
isic collection download 54
# Move downloaded images to data/raw/images/
```

3. Preprocess (computes ITA skin tone scores, builds train/val/test splits):
```bash
python data/preprocess.py
```

## Training

Train the **baseline** model (standard fine-tuning, will reveal bias):
```bash
python training/train.py --mode baseline --epochs 20
```

Train the **debiased** model (skin tone oversampling + focal loss):
```bash
python training/train.py --mode debiased --epochs 20
```

## Evaluation

Evaluate bias per skin tone group:
```bash
python evaluation/evaluate_bias.py --mode baseline
python evaluation/evaluate_bias.py --mode debiased
```

Compare both models:
```bash
python evaluation/compare_models.py
```

### Run everything:
```bash
python run_pipeline.py --step all --epochs 20
```

## Project Structure

```
skin-classifier/
├── data/
│   ├── download_ham10000.py     # Dataset download helper
│   ├── preprocess.py            # ITA computation + manifest building
│   └── raw/                     # Raw data (images + metadata CSV)
├── models/
│   └── classifier.py            # EfficientNet-B3 architecture
├── training/
│   ├── dataset.py               # Dataset + weighted samplers
│   ├── loss.py                  # Focal loss + adversarial loss
│   └── train.py                 # Training loop (baseline + debiased)
├── evaluation/
│   ├── evaluate_bias.py         # Per-group metrics + charts
│   └── compare_models.py        # Side-by-side model comparison
├── mitigation/
│   └── reweight.py              # Advanced mitigation (GRL, mixup, calibration)
├── results/                     # Generated metrics CSVs + charts
├── checkpoints/                 # Saved model weights
├── bias_analysis.md             # Detailed explanation of bias causes + fixes
└── run_pipeline.py              # One-command pipeline runner
```

## Model

**EfficientNet-B3** pretrained on ImageNet, fine-tuned on HAM10000:
- 7 skin lesion classes (akiec, bcc, bkl, df, mel, nv, vasc)
- Two-phase training: head warm-up → full fine-tune
- Input: 300×300 pixels, ImageNet normalization

## Skin Tone Estimation

Since HAM10000 lacks Fitzpatrick labels, skin tone is estimated from images using  
**Individual Typology Angle (ITA)** computed from corner pixels:

```
ITA = arctan((L* - 50) / b*) × (180/π)
```

- ITA > 41: Fitzpatrick I-II (light)
- 10 < ITA ≤ 41: Fitzpatrick III-IV (medium)  
- ITA ≤ 10: Fitzpatrick V-VI (dark)

## Expected Results

After training and evaluation, `results/` will contain:

| File | Description |
|------|-------------|
| `bias_report_baseline.png` | Bar charts: accuracy/AUC/sensitivity by skin tone (baseline) |
| `bias_report_debiased.png` | Same, after debiasing |
| `confusion_matrices_*.png` | Per-group confusion matrices |
| `model_comparison.png` | Side-by-side comparison |
| `bias_metrics_*.csv` | Numeric metrics |
| `comparison.csv` | Delta between models |

Typically, the baseline model shows **10-20% lower melanoma sensitivity** on dark vs. light  
skin tones. The debiased model narrows this gap significantly.

## Mitigation Strategies

See `bias_analysis.md` for detailed explanations. Summary:

| Strategy | Where | Effect |
|----------|-------|--------|
| Skin tone oversampling | `training/dataset.py` | More gradient signal from dark skin |
| Focal loss | `training/loss.py` | Focuses on hard/rare cases |
| Post-hoc calibration | `mitigation/reweight.py` | Equalizes sensitivity (no retraining needed) |
| Gradient reversal | `mitigation/reweight.py` | Skin-tone-invariant features |
| Cross-group Mixup | `mitigation/reweight.py` | Synthetic cross-tone augmentation |
