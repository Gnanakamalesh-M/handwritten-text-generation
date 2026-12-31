
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "processed_dataset.npz"
LABEL_PATH = BASE_DIR / "outputs" / "label_mapping.json"


def main():

    print("Loading processed dataset...")

    data = np.load(DATA_PATH)

    images = data["images"]
    labels = data["labels"]

    with open(LABEL_PATH, "r") as file:
        label_mapping = json.load(file)

    print("Images loaded:", len(images))
    print("Image dimensions:", images.shape)

    # Display 25 random samples
    rng = np.random.default_rng(42)
    indices = rng.choice(len(images), size=min(25, len(images)), replace=False)

    fig, axes = plt.subplots(5, 5, figsize=(12, 10))

    for ax, index in zip(axes.flat, indices):

        image = images[index]
        label = label_mapping[str(int(labels[index]))]

        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Character: {label}", fontsize=11)
        ax.axis("off")

    plt.suptitle(
        "Handwritten Character Dataset - Sample Visualization",
        fontsize=15
    )

    plt.tight_layout()

    output_path = BASE_DIR / "outputs" / "sample_visualization.png"

    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    print("Visualization saved:", output_path)

    plt.show()


if __name__ == "__main__":
    main()
