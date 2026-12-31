
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "processed_dataset.npz"

LABEL_PATH = BASE_DIR / "outputs" / "label_mapping.json"

OUTPUT_DIR = BASE_DIR / "outputs"

EXPERIMENTS = {
    "Experiment 10": (
        BASE_DIR / "experiments" /
        "experiments_10" / "handwriting_model.keras"
    ),

    "Experiment 11": (
        BASE_DIR / "experiments" /
        "experiments_11" / "handwriting_model.keras"
    )
}


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42

BATCH_SIZE = 32

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():

    print("\nLoading dataset...")

    data = np.load(DATA_PATH)

    X = data["images"].astype("float32")

    y = data["labels"].astype("int32")

    X = X[..., np.newaxis]

    # Recreate original test split

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Test samples:", len(X_test))

    return X_test, y_test


# ==========================================
# LOAD CLASS NAMES
# ==========================================

def load_class_names():

    with open(LABEL_PATH, "r") as file:

        label_mapping = json.load(file)

    class_names = [
        str(label_mapping[str(i)])
        for i in range(len(label_mapping))
    ]

    return class_names


# ==========================================
# CONFUSION MATRIX
# ==========================================

def generate_confusion_matrix(
    y_test,
    y_pred,
    class_names,
    experiment_name
):

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(22, 18))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True
    )

    plt.title(
        f"{experiment_name} - Confusion Matrix"
    )

    plt.xlabel("Predicted Character")

    plt.ylabel("Actual Character")

    plt.xticks(rotation=90, fontsize=7)

    plt.yticks(rotation=0, fontsize=7)

    plt.tight_layout()

    filename = experiment_name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"confusion_matrix_{filename}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Confusion matrix saved!")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

def generate_classification_report(
    y_test,
    y_pred,
    class_names,
    experiment_name
):

    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(experiment_name)

    print(report)

    filename = experiment_name.lower().replace(" ", "_")

    with open(
        OUTPUT_DIR / f"classification_report_{filename}.txt",
        "w"
    ) as file:

        file.write(report)

    return accuracy_score(y_test, y_pred)


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(
    experiment_name,
    model_path,
    X_test,
    y_test,
    class_names
):

    print("\n==========================================")

    print(f" EVALUATING {experiment_name.upper()}")

    print("==========================================")

    if not model_path.exists():

        print("Model not found:", model_path)

        return None

    print("\nLoading model...")

    model = tf.keras.models.load_model(model_path)

    print("\nGenerating predictions...")

    predictions = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    y_pred = np.argmax(predictions, axis=1)

    # Generate confusion matrix

    generate_confusion_matrix(
        y_test,
        y_pred,
        class_names,
        experiment_name
    )

    # Generate classification report

    accuracy = generate_classification_report(
        y_test,
        y_pred,
        class_names,
        experiment_name
    )

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    del model

    return accuracy


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== FINAL MODEL CONFUSION ANALYSIS ==========\n")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load test dataset

    X_test, y_test = load_dataset()

    # Load class names

    class_names = load_class_names()

    print("Number of classes:", len(class_names))

    results = {}

    # Evaluate both experiments

    for experiment_name, model_path in EXPERIMENTS.items():

        accuracy = evaluate_model(
            experiment_name,
            model_path,
            X_test,
            y_test,
            class_names
        )

        results[experiment_name] = accuracy

    # ======================================
    # FINAL COMPARISON
    # ======================================

    print("\n========== FINAL MODEL COMPARISON ==========\n")

    for name, accuracy in results.items():

        if accuracy is not None:

            print(
                f"{name}: {accuracy * 100:.2f}%"
            )

    valid_results = {
        name: accuracy
        for name, accuracy in results.items()
        if accuracy is not None
    }

    if valid_results:

        best_model = max(
            valid_results,
            key=valid_results.get
        )

        print("\nBest model:", best_model)

        print(
            f"Best accuracy: "
            f"{valid_results[best_model] * 100:.2f}%"
        )

    # Save comparison

    with open(
        OUTPUT_DIR / "final_model_comparison.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n==========================================")

    print("FINAL CONFUSION ANALYSIS COMPLETED!")

    print("==========================================")


if __name__ == "__main__":

    main()
