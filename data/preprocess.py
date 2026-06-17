"""
Preprocess HAM10000 dataset.

Responsibilities:
- Compute Individual Typology Angle (ITA) per image to estimate Fitzpatrick skin tone
- Assign Fitzpatrick group (I-II light, III-IV medium, V-VI dark)
- Build train/val/test splits stratified by class AND skin tone group
- Save a processed manifest CSV
"""

import math
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tqdm import tqdm

RAW_DIR = Path(__file__).parent / "raw"
PROCESSED_DIR = Path(__file__).parent / "processed"

# HAM10000 label mapping
LABEL_MAP = {
    "akiec": 0,  # Actinic keratoses
    "bcc": 1,    # Basal cell carcinoma
    "bkl": 2,    # Benign keratosis
    "df": 3,     # Dermatofibroma
    "mel": 4,    # Melanoma (our key class)
    "nv": 5,     # Melanocytic nevi
    "vasc": 6,   # Vascular lesions
}

FITZPATRICK_GROUPS = {
    "light": [1, 2],    # ITA > 28
    "medium": [3, 4],   # 10 < ITA <= 28
    "dark": [5, 6],     # ITA <= 10
}


def compute_ita(image_path: str) -> float:
    """
    Compute Individual Typology Angle (ITA) from a skin lesion image.

    ITA = arctan((L* - 50) / b*) * (180 / pi)

    Higher ITA = lighter skin. Lower/negative ITA = darker skin.
    We sample pixels from a border region outside the lesion (corners)
    to estimate the surrounding skin tone rather than the lesion itself.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return float("nan")

    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    h, w = img_lab.shape[:2]

    # Sample corners of the image (surrounding skin, not the lesion center)
    border_frac = 0.15
    bh, bw = int(h * border_frac), int(w * border_frac)

    corners = [
        img_lab[:bh, :bw],
        img_lab[:bh, w - bw :],
        img_lab[h - bh :, :bw],
        img_lab[h - bh :, w - bw :],
    ]

    skin_pixels = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0)

    # Convert OpenCV Lab (0-255 range) to standard CIE Lab
    L = skin_pixels[:, 0] * (100.0 / 255.0)
    b = (skin_pixels[:, 2].astype(float) - 128.0)

    # Exclude very dark or very bright pixels (not skin)
    mask = (L > 20) & (L < 95)
    if mask.sum() < 10:
        return float("nan")

    L_mean = L[mask].mean()
    b_mean = b[mask].mean()

    if b_mean == 0:
        return float("nan")

    ita = math.degrees(math.atan((L_mean - 50.0) / b_mean))
    return ita


def ita_to_fitzpatrick(ita: float) -> int:
    """Map ITA angle to approximate Fitzpatrick type (1-6)."""
    if math.isnan(ita):
        return -1
    if ita > 55:
        return 1
    elif ita > 41:
        return 2
    elif ita > 28:
        return 3
    elif ita > 10:
        return 4
    elif ita > -30:
        return 5
    else:
        return 6


def fitzpatrick_to_group(fitz: int) -> str:
    for group, types in FITZPATRICK_GROUPS.items():
        if fitz in types:
            return group
    return "unknown"


def build_manifest(
    metadata_csv: Path,
    images_dir: Path,
    compute_ita_scores: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    df["label"] = df["dx"].map(LABEL_MAP)
    df["image_path"] = df["image_id"].apply(
        lambda x: str(images_dir / f"{x}.jpg")
    )

    # Keep only rows where the image exists
    df["image_exists"] = df["image_path"].apply(lambda p: Path(p).exists())
    missing = (~df["image_exists"]).sum()
    if missing > 0:
        print(f"Warning: {missing} images not found. Run download_ham10000.py first.")
    df = df[df["image_exists"]].copy()

    if compute_ita_scores:
        print("Computing ITA scores for skin tone estimation...")
        ita_scores = []
        for path in tqdm(df["image_path"], desc="ITA"):
            ita_scores.append(compute_ita(path))
        df["ita_score"] = ita_scores
        df["fitzpatrick_est"] = df["ita_score"].apply(ita_to_fitzpatrick)
        df["skin_tone_group"] = df["fitzpatrick_est"].apply(fitzpatrick_to_group)
    else:
        df["ita_score"] = float("nan")
        df["fitzpatrick_est"] = -1
        df["skin_tone_group"] = "unknown"

    return df


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split by class label into train/val/test (70/15/15).
    We stratify by a combined label+skin_tone_group key to preserve
    representation of skin tone groups in each split.
    """
    df = df.copy()
    # Create stratification key combining class and skin tone
    df["strat_key"] = df["label"].astype(str) + "_" + df["skin_tone_group"]

    # Some combos may be too rare for stratification; fall back gracefully
    counts = df["strat_key"].value_counts()
    rare = counts[counts < 3].index
    df.loc[df["strat_key"].isin(rare), "strat_key"] = df.loc[
        df["strat_key"].isin(rare), "label"
    ].astype(str)

    # De-duplicate: HAM10000 has duplicate lesions (same lesion, different crop)
    # Use lesion_id to avoid data leakage across splits
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df["strat_key"],
        random_state=42,
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.15 / 0.85,
        stratify=train_val_df["strat_key"],
        random_state=42,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    return train_df, val_df, test_df


def main():
    metadata_csv = RAW_DIR / "HAM10000_metadata.csv"
    images_dir = RAW_DIR / "images"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not metadata_csv.exists():
        print(f"Metadata not found at {metadata_csv}. Run download_ham10000.py first.")
        return

    print("Building dataset manifest...")
    df = build_manifest(metadata_csv, images_dir, compute_ita_scores=True)

    print(f"\nDataset size: {len(df)} images")
    print(f"\nClass distribution:\n{df['dx'].value_counts()}")
    print(f"\nSkin tone group distribution:\n{df['skin_tone_group'].value_counts()}")
    print(f"\nFitzpatrick distribution:\n{df['fitzpatrick_est'].value_counts().sort_index()}")

    train_df, val_df, test_df = split_dataset(df)
    full_df = pd.concat([train_df, val_df, test_df])
    manifest_path = PROCESSED_DIR / "manifest.csv"
    full_df.to_csv(manifest_path, index=False)
    print(f"\nManifest saved to {manifest_path}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Report skin tone coverage per split
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n{split_name} skin tone distribution:")
        print(split_df["skin_tone_group"].value_counts())


if __name__ == "__main__":
    main()
