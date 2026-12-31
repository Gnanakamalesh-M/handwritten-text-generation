
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from model import build_model


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "processed_dataset.npz"

EXPERIMENT_DIR = BASE_DIR / "experiments" / "experiments_11"

MODEL_DIR = EXPERIMENT_DIR
OUTPUT_DIR = EXPERIMENT_DIR


# ==========================================
# CONFIGURATION
# ==========================================

EPOCHS = 100
BATCH_SIZE = 32
RANDOM_STATE = 42

TARGET_ACCURACY = 0.85

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomRotation(0.02),

    tf.keras.layers.RandomTranslation(
        height_factor=0.025,
        width_factor=0.025
    ),

    tf.keras.layers.RandomZoom(0.025)

], name="data_augmentation")


def main():

    print("\n========== EXPERIMENT 11 ==========\n")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ======================================
    # LOAD DATASET
    # ======================================

    print("Loading dataset...")

    data = np.load(DATA_PATH)

    X = data["images"].astype("float32")
    y = data["labels"].astype("int32")

    X = X[..., np.newaxis]

    num_classes = len(np.unique(y))

    print("Dataset shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Number of classes:", num_classes)

    # ======================================
    # DATASET SPLITTING
    # ======================================

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_val
    )

    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    # ======================================
    # ONE-HOT ENCODING
    # ======================================

    y_train = tf.keras.utils.to_categorical(
        y_train,
        num_classes
    )

    y_val = tf.keras.utils.to_categorical(
        y_val,
        num_classes
    )

    y_test = tf.keras.utils.to_categorical(
        y_test,
        num_classes
    )

    # ======================================
    # TRAINING PIPELINE
    # ======================================

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (X_train, y_train)
    )

    train_dataset = train_dataset.shuffle(
        buffer_size=len(X_train),
        seed=RANDOM_STATE,
        reshuffle_each_iteration=True
    )

    train_dataset = train_dataset.batch(BATCH_SIZE)

    train_dataset = train_dataset.map(
        lambda images, labels: (
            data_augmentation(images, training=True),
            labels
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    # ======================================
    # VALIDATION PIPELINE
    # ======================================

    val_dataset = tf.data.Dataset.from_tensor_slices(
        (X_val, y_val)
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # ======================================
    # TEST PIPELINE
    # ======================================

    test_dataset = tf.data.Dataset.from_tensor_slices(
        (X_test, y_test)
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    print("\nData augmentation pipeline ready!")

    # ======================================
    # BUILD MODEL
    # ======================================

    model = build_model(
        num_classes=num_classes
    )

    # ======================================
    # CALLBACKS
    # ======================================

    checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=str(MODEL_DIR / "best_model.keras"),

        monitor="val_accuracy",

        save_best_only=True,

        mode="max",

        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=15,

        restore_best_weights=True,

        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=4,

        min_lr=0.000001,

        verbose=1
    )

    # ======================================
    # START TRAINING
    # ======================================

    print("\n========== STARTING EXPERIMENT 11 ==========\n")

    history = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=EPOCHS,

        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr
        ],

        verbose=1
    )

    # ======================================
    # LOAD BEST MODEL
    # ======================================

    print("\nLoading best model...")

    best_model = tf.keras.models.load_model(
        MODEL_DIR / "best_model.keras"
    )

    # ======================================
    # TEST EVALUATION
    # ======================================

    print("\nEvaluating test dataset...")

    loss, accuracy = best_model.evaluate(
        test_dataset,
        verbose=1
    )

    best_val_accuracy = max(
        history.history["val_accuracy"]
    )

    print("\n========== EXPERIMENT 11 RESULTS ==========")

    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")

    print(f"Test Loss: {loss:.4f}")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print(f"Target Accuracy: {TARGET_ACCURACY * 100:.2f}%")

    if accuracy >= TARGET_ACCURACY:

        print("\nTARGET ACHIEVED!")

    else:

        print("\nTarget not achieved.")

    # ======================================
    # SAVE FINAL MODEL
    # ======================================

    best_model.save(
        MODEL_DIR / "handwriting_model.keras"
    )

    print("\nModel saved successfully!")

    # ======================================
    # SAVE TRAINING HISTORY
    # ======================================

    training_history = {

        key: [float(value) for value in values]

        for key, values in history.history.items()

    }

    with open(
        OUTPUT_DIR / "training_history.json",
        "w"
    ) as file:

        json.dump(
            training_history,
            file,
            indent=4
        )

    # ======================================
    # ACCURACY GRAPH
    # ======================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("CNN-BiLSTM Training Accuracy - Experiment 11")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        OUTPUT_DIR / "training_accuracy.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

    # ======================================
    # LOSS GRAPH
    # ======================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("CNN-BiLSTM Training Loss - Experiment 11")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        OUTPUT_DIR / "training_loss.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

    print("\n========== EXPERIMENT 11 COMPLETED ==========")


if __name__ == "__main__":

    main()
