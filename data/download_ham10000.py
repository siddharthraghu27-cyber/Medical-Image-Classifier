"""
Download HAM10000 dataset from ISIC Archive.

HAM10000 is available at:
  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

This script downloads metadata and provides instructions for the image files
(which are large ~3.5GB and require manual download or ISIC API key).
"""

import os
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).parent / "raw"
METADATA_URL = (
    "https://dataverse.harvard.edu/api/access/datafile/:persistentId"
    "?persistentId=doi:10.7910/DVN/DBW86T/AHF9YR"
)


def download_metadata():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / "HAM10000_metadata.csv"
    if dest.exists():
        print(f"Metadata already exists at {dest}")
        return dest

    print("Downloading HAM10000 metadata...")
    try:
        urllib.request.urlretrieve(METADATA_URL, dest)
        print(f"Saved to {dest}")
    except Exception as e:
        print(f"Auto-download failed: {e}")
        print(
            "\nPlease download manually from:\n"
            "  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T\n"
            "and place HAM10000_metadata.csv in data/raw/"
        )
    return dest


def print_image_instructions():
    print(
        "\n--- Image Download Instructions ---\n"
        "HAM10000 images (~3.5 GB) must be downloaded manually:\n\n"
        "Option A (Recommended): ISIC Archive CLI\n"
        "  pip install isic-cli\n"
        "  isic collection download 54\n"
        "  Move images to data/raw/images/\n\n"
        "Option B: Harvard Dataverse\n"
        "  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T\n"
        "  Download HAM10000_images_part1.zip and HAM10000_images_part2.zip\n"
        "  Extract both into data/raw/images/\n\n"
        "Expected structure after download:\n"
        "  data/raw/\n"
        "    HAM10000_metadata.csv\n"
        "    images/\n"
        "      ISIC_0024306.jpg\n"
        "      ISIC_0024307.jpg\n"
        "      ...\n"
    )


if __name__ == "__main__":
    download_metadata()
    print_image_instructions()
