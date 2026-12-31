
import numpy as np
import json
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "processed_dataset.npz"
LABEL_PATH = BASE_DIR / "outputs" / "label_mapping.json"


def main():

    print("\n========== DATASET ANALYSIS ==========\n")

    data = np.load(DATA_PATH)

    X = data["images"]
    y = data["labels"]

    with open(LABEL_PATH, "r") as file:
        label_mapping = json.load(file)

    print("Image shape:", X.shape)
    print("Label shape:", y.shape)
    print("Total images:", len(X))
    print("Unique classes:", len(np.unique(y)))

    counts = Counter(y)

    print("\n========== CLASS DISTRIBUTION ==========")

    for label, count in sorted(counts.items()):
        character = label_mapping[str(int(label))]
        print(f"{character!r}: {count} images")

    values = list(counts.values())

    print("\nMinimum samples:", min(values))
    print("Maximum samples:", max(values))
    print("Average samples:", np.mean(values))
    print("Standard deviation:", np.std(values))

    # Class distribution graph

    plt.figure(figsize=(14, 5))

    plt.bar(
        range(len(counts)),
        values
    )

    plt.title("Dataset Class Distribution")
    plt.xlabel("Character Class")
    plt.ylabel("Number of Images")

    plt.grid(axis="y")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "outputs" / "class_distribution.png",
        dpi=150
    )

    plt.show()

    # Pixel statistics

    print("\n========== IMAGE STATISTICS ==========")

    print("Minimum pixel:", X.min())
    print("Maximum pixel:", X.max())
    print("Mean pixel:", X.mean())
    print("Standard deviation:", X.std())

    print("\nDataset analysis completed!")


if __name__ == "__main__":
    main()
