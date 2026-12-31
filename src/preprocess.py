
import os
import json
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "Img"
CSV_PATH = DATASET_DIR / "english.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Image configuration
IMAGE_SIZE = (64, 64)


def resolve_image_path(image_path):
    """Find the image inside the dataset folder."""

    path = Path(str(image_path))

    candidates = [
        path,
        DATASET_DIR / path,
        IMAGE_DIR / path.name
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def preprocess_image(image_path):
    """Convert an image into a normalized grayscale array."""

    with Image.open(image_path) as image:
        image = image.convert("L")

        # Preserve aspect ratio and center on a white canvas
        image.thumbnail(IMAGE_SIZE, Image.Resampling.LANCZOS)

        canvas = Image.new("L", IMAGE_SIZE, 255)

        x = (IMAGE_SIZE[0] - image.width) // 2
        y = (IMAGE_SIZE[1] - image.height) // 2

        canvas.paste(image, (x, y))

        # Normalize pixel values between 0 and 1
        return np.asarray(canvas, dtype=np.float32) / 255.0


def main():

    print("\n========== HANDWRITTEN DATASET PREPROCESSING ==========\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load CSV
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print("CSV loaded successfully!")
    print("Columns:", df.columns.tolist())
    print("Total CSV rows:", len(df))

    # Identify required columns
    columns = {col.lower().strip(): col for col in df.columns}

    if "image" not in columns or "label" not in columns:
        raise ValueError("CSV must contain image and label columns.")

    image_column = columns["image"]
    label_column = columns["label"]

    images = []
    labels = []

    missing = 0
    failed = 0

    print("\nProcessing handwritten images...\n")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        image_path = resolve_image_path(row[image_column])

        if image_path is None:
            missing += 1
            continue

        try:
            processed = preprocess_image(image_path)

            images.append(processed)
            labels.append(str(row[label_column]))

        except Exception as error:
            failed += 1
            print(f"\nCould not process {image_path}: {error}")

    if not images:
        raise RuntimeError("No images were successfully processed.")

    # Convert to NumPy arrays
    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels)

    # Encode character labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Save processed dataset
    np.savez_compressed(
        OUTPUT_DIR / "processed_dataset.npz",
        images=X,
        labels=y_encoded
    )

    # Save label mapping
    label_mapping = {
        str(index): str(character)
        for index, character in enumerate(encoder.classes_)
    }

    with open(OUTPUT_DIR / "label_mapping.json", "w") as file:
        json.dump(label_mapping, file, indent=4)

    print("\n========== PREPROCESSING COMPLETE ==========")
    print("Successful images:", len(X))
    print("Missing images:", missing)
    print("Failed images:", failed)
    print("Image shape:", X.shape)
    print("Number of classes:", len(encoder.classes_))
    print("Saved dataset: outputs/processed_dataset.npz")
    print("Saved labels: outputs/label_mapping.json")


if __name__ == "__main__":
    main()
