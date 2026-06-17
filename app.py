"""
Skin Lesion Classifier — Web Interface
Built with Gradio for easy public access.

Run locally:
  python app.py

Run on Colab (generates public link):
  Add to Colab cell: !python app.py
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tempfile
import os

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
import torch
from models.classifier import build_model, get_transforms, NUM_CLASSES
from data.preprocess import compute_ita, ita_to_fitzpatrick, fitzpatrick_to_group

LABEL_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

LABEL_INFO = {
    "mel": {
        "name": "Melanoma",
        "description": "The most dangerous skin cancer. Can spread to other organs if not caught early.",
        "action": "⚠️ Please see a dermatologist immediately. Early detection is critical.",
        "risk": "CRITICAL",
        "color": "#FF4444",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "description": "The most common skin cancer. Grows slowly and rarely spreads.",
        "action": "⚠️ Schedule an appointment with a dermatologist soon.",
        "risk": "HIGH",
        "color": "#FF8800",
    },
    "akiec": {
        "name": "Actinic Keratoses",
        "description": "A rough, scaly patch from sun damage. Pre-cancerous — can develop into cancer if untreated.",
        "action": "⚠️ See a dermatologist to monitor and possibly treat.",
        "risk": "MODERATE",
        "color": "#FFCC00",
    },
    "nv": {
        "name": "Melanocytic Nevi (Common Mole)",
        "description": "A regular mole. Usually completely harmless.",
        "action": "✓ Low risk. Monitor for changes in size, shape, or color.",
        "risk": "LOW",
        "color": "#44BB44",
    },
    "bkl": {
        "name": "Benign Keratosis",
        "description": "A harmless, wart-like skin growth. Not cancerous.",
        "action": "✓ Benign. No urgent action needed.",
        "risk": "LOW",
        "color": "#44BB44",
    },
    "df": {
        "name": "Dermatofibroma",
        "description": "A small, firm, harmless bump — usually on the legs.",
        "action": "✓ Benign. No urgent action needed.",
        "risk": "LOW",
        "color": "#44BB44",
    },
    "vasc": {
        "name": "Vascular Lesion",
        "description": "An abnormality in skin blood vessels. Usually benign.",
        "action": "✓ Usually benign. Consult a doctor if it changes or bleeds.",
        "risk": "LOW",
        "color": "#44BB44",
    },
}

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
_model_cache = {}


def load_model(mode: str = "debiased"):
    if mode in _model_cache:
        return _model_cache[mode]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = CHECKPOINT_DIR / f"best_{mode}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {ckpt_path}.\n"
            "Please train the model first using:\n"
            "  python training/train.py --mode debiased --epochs 20"
        )

    model = build_model(num_classes=NUM_CLASSES, pretrained=False, device=device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _model_cache[mode] = (model, device)
    return model, device


def analyze_image(image: Image.Image, model_mode: str) -> tuple:
    """Main inference function called by Gradio."""
    if image is None:
        return "Please upload an image.", {}, "Unknown", "Please upload a skin lesion image to analyze."

    mode = "debiased" if model_mode == "Debiased (Recommended — More Fair)" else "baseline"

    try:
        model, device = load_model(mode)
    except FileNotFoundError as e:
        return str(e), {}, "Unknown", str(e)

    # Save image temporarily for ITA computation
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Run model
        transform = get_transforms(train=False)
        tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        # Skin tone
        ita = compute_ita(tmp_path)
        fitz = ita_to_fitzpatrick(ita)
        tone_group = fitzpatrick_to_group(fitz)
    finally:
        os.unlink(tmp_path)

    # Top prediction
    top_idx = int(probs.argmax())
    top_label = LABEL_NAMES[top_idx]
    info = LABEL_INFO[top_label]
    confidence = float(probs[top_idx])

    # Build probability dict for Gradio label component
    prob_dict = {
        LABEL_INFO[LABEL_NAMES[i]]["name"]: float(probs[i])
        for i in range(NUM_CLASSES)
    }

    # Skin tone string
    tone_str = f"{tone_group.title()} skin tone (Fitzpatrick type ~{fitz})"

    # Result summary
    mel_prob = float(probs[LABEL_NAMES.index("mel")])
    result_text = f"""
## {info['name']}
**Risk Level:** {info['risk']}
**Confidence:** {confidence:.1%}

{info['description']}

{info['action']}

**Melanoma probability:** {mel_prob:.1%}
**Detected skin tone:** {tone_str}

---
*⚕️ This tool is for research purposes only and is NOT a medical diagnosis.
Always consult a qualified dermatologist for medical advice.*
"""

    return result_text, prob_dict, tone_str, info["action"]


# Build the Gradio interface
with gr.Blocks(title="Skin Lesion Classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🔬 Skin Lesion Classifier
    ### AI-powered skin condition detection with fairness analysis across skin tones
    
    Upload a dermoscopy or skin lesion image to get an AI assessment.
    This model was trained on HAM10000 and tested for bias across Fitzpatrick skin tone groups.
    
    > ⚕️ **Medical Disclaimer:** This is a research tool, NOT a medical device. 
    > Always consult a qualified dermatologist for diagnosis and treatment.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Skin Lesion Image")
            model_choice = gr.Radio(
                choices=[
                    "Debiased (Recommended — More Fair)",
                    "Baseline (Standard)",
                ],
                value="Debiased (Recommended — More Fair)",
                label="Model Version",
            )
            analyze_btn = gr.Button("Analyze Image", variant="primary", size="lg")

        with gr.Column(scale=1):
            result_text = gr.Markdown(label="Result")
            prob_chart = gr.Label(label="Condition Probabilities", num_top_classes=7)
            skin_tone_output = gr.Textbox(label="Detected Skin Tone", interactive=False)

    analyze_btn.click(
        fn=analyze_image,
        inputs=[image_input, model_choice],
        outputs=[result_text, prob_chart, skin_tone_output, gr.Textbox(visible=False)],
    )

    gr.Markdown("""
    ### Conditions this model can detect:
    | Condition | Risk | Description |
    |-----------|------|-------------|
    | Melanoma | 🔴 Critical | Most dangerous skin cancer |
    | Basal Cell Carcinoma | 🟠 High | Most common skin cancer |
    | Actinic Keratoses | 🟡 Moderate | Pre-cancerous sun damage |
    | Melanocytic Nevi | 🟢 Low | Common mole |
    | Benign Keratosis | 🟢 Low | Harmless wart-like growth |
    | Dermatofibroma | 🟢 Low | Harmless firm bump |
    | Vascular Lesion | 🟢 Low | Blood vessel abnormality |
    
    ### About the bias analysis
    This model was trained with fairness constraints to perform equitably across 
    Fitzpatrick skin tone groups (I-VI). Standard dermatology AI is known to 
    underperform on darker skin tones due to dataset imbalance in HAM10000.
    """)


if __name__ == "__main__":
    demo.launch(share=True)  # share=True generates a public link
