"""
Single image prediction script.

Usage:
  python predict.py --image path/to/skin_image.jpg
  python predict.py --image path/to/skin_image.jpg --mode debiased

Output:
  - Predicted condition + confidence
  - Top 3 possibilities
  - Estimated skin tone group
  - Warning if melanoma probability is high
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from models.classifier import build_model, get_transforms, NUM_CLASSES
from data.preprocess import compute_ita, ita_to_fitzpatrick, fitzpatrick_to_group

LABEL_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_DESCRIPTIONS = {
    "akiec": "Actinic Keratoses — a rough, scaly patch caused by sun damage. Can become cancerous if untreated.",
    "bcc":   "Basal Cell Carcinoma — the most common skin cancer. Grows slowly and rarely spreads.",
    "bkl":   "Benign Keratosis — a harmless, wart-like skin growth. Not cancerous.",
    "df":    "Dermatofibroma — a benign (harmless) firm bump under the skin, often on the legs.",
    "mel":   "Melanoma — the most dangerous skin cancer. Can spread rapidly. Seek medical attention immediately.",
    "nv":    "Melanocytic Nevi — a common mole. Usually harmless but monitor for changes.",
    "vasc":  "Vascular Lesion — an abnormality of blood vessels in the skin. Usually benign.",
}

LABEL_RISK = {
    "akiec": "MODERATE RISK",
    "bcc":   "HIGH RISK — Skin Cancer",
    "bkl":   "LOW RISK — Benign",
    "df":    "LOW RISK — Benign",
    "mel":   "CRITICAL — Malignant Cancer",
    "nv":    "LOW RISK — Benign",
    "vasc":  "LOW RISK — Usually Benign",
}

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"


def predict(image_path: str, mode: str = "baseline") -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    ckpt_path = CHECKPOINT_DIR / f"best_{mode}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. Train the model first."
        )

    model = build_model(num_classes=NUM_CLASSES, pretrained=False, device=device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load and preprocess image
    transform = get_transforms(train=False)
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    # Run inference
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    # Skin tone estimation
    ita = compute_ita(image_path)
    fitz = ita_to_fitzpatrick(ita)
    tone_group = fitzpatrick_to_group(fitz)

    # Build result
    top_idx = probs.argmax()
    top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]

    return {
        "prediction": LABEL_NAMES[top_idx],
        "description": LABEL_DESCRIPTIONS[LABEL_NAMES[top_idx]],
        "confidence": float(probs[top_idx]),
        "melanoma_probability": float(probs[LABEL_NAMES.index("mel")]),
        "top3": [(LABEL_NAMES[i], float(p)) for i, p in top3],
        "skin_tone_group": tone_group,
        "fitzpatrick_estimate": fitz,
        "ita_score": round(ita, 2) if ita == ita else None,
        "model_mode": mode,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict skin lesion from image")
    parser.add_argument("--image", required=True, help="Path to skin lesion image")
    parser.add_argument("--mode", choices=["baseline", "debiased"], default="debiased",
                        help="Which model to use (debiased recommended)")
    args = parser.parse_args()

    print(f"\nAnalyzing: {args.image}")
    print(f"Using model: {args.mode}\n")

    result = predict(args.image, args.mode)

    label = result["prediction"]
    risk = LABEL_RISK[label]

    print("=" * 55)
    print(f"DETECTED CONDITION:  {LABEL_DESCRIPTIONS[label]}")
    print(f"RISK LEVEL:          {risk}")
    print(f"CONFIDENCE:          {result['confidence']:.1%}")
    print()
    print("OTHER POSSIBILITIES:")
    for lbl, prob in result["top3"][1:]:
        bar = "█" * int(prob * 20)
        print(f"  {prob:.1%}  {bar:20s}  {LABEL_DESCRIPTIONS[lbl]}")
    print()
    print(f"ESTIMATED SKIN TONE: {result['skin_tone_group'].title()} (Fitzpatrick type ~{result['fitzpatrick_estimate']})")
    print()

    if result["melanoma_probability"] > 0.3:
        print("⚠️  WARNING: Significant melanoma probability detected.")
        print("   Please see a dermatologist as soon as possible.")
        print("   Early detection saves lives.")
    else:
        print("✓  Low melanoma risk detected.")
        print("   Still recommended to consult a doctor for any skin concerns.")

    print("=" * 50)
    print("\nDISCLAIMER: This is a research tool, not a medical device.")
    print("Do not use for clinical diagnosis.")


if __name__ == "__main__":
    main()
