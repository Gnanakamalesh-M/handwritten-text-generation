
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "experiments" /
    "experiments_10" / "handwriting_model.keras"
)

LABEL_PATH = BASE_DIR / "outputs" / "label_mapping.json"

IMAGE_SIZE = (64, 64)


# ==========================================
# LOAD MODEL AND LABELS
# ==========================================

def load_resources():

    print("Loading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_PATH, "r") as file:
        label_mapping = json.load(file)

    print("Model loaded successfully!")

    return model, label_mapping


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path):

    with Image.open(image_path) as image:

        image = image.convert("L")

        image.thumbnail(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        canvas = Image.new(
            "L",
            IMAGE_SIZE,
            255
        )

        x = (IMAGE_SIZE[0] - image.width) // 2
        y = (IMAGE_SIZE[1] - image.height) // 2

        canvas.paste(image, (x, y))

        image_array = (
            np.asarray(canvas, dtype=np.float32) / 255.0
        )

    image_array = image_array[np.newaxis, ..., np.newaxis]

    return image_array


# ==========================================
# CHARACTER PREDICTION
# ==========================================

def predict_character(model, label_mapping, image_path):

    image = preprocess_image(image_path)

    predictions = model.predict(
        image,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:5]

    print("\n========== PREDICTION RESULTS ==========\n")

    for rank, index in enumerate(top_indices, start=1):

        character = label_mapping[str(int(index))]

        confidence = predictions[index] * 100

        print(
            f"{rank}. Character: {character} | "
            f"Confidence: {confidence:.2f}%"
        )

    best_index = int(np.argmax(predictions))

    best_character = label_mapping[str(best_index)]

    print("\n========================================")

    print("PREDICTED CHARACTER:", best_character)

    print(
        f"CONFIDENCE: {predictions[best_index] * 100:.2f}%"
    )

    print("========================================")


# ==========================================
# MAIN
# ==========================================

def main():

    model, label_mapping = load_resources()

    image_path = input(
        "\nEnter handwritten image path: "
    ).strip().strip('"')

    image_path = Path(image_path)

    if not image_path.is_file():

        print("\nError: Image file not found!")

        return

    predict_character(
        model,
        label_mapping,
        image_path
    )


if __name__ == "__main__":

    main()
