
import tensorflow as tf

from tensorflow.keras import layers, models, regularizers


def build_model(num_classes=62):

    inputs = layers.Input(shape=(64, 64, 1))

    l2_reg = regularizers.l2(0.0001)

    # ==================================
    # CNN BLOCK 1
    # ==================================

    x = layers.Conv2D(
        32, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        32, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(0.15)(x)

    # ==================================
    # CNN BLOCK 2
    # ==================================

    x = layers.Conv2D(
        64, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        64, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(0.20)(x)

    # ==================================
    # CNN BLOCK 3
    # ==================================

    x = layers.Conv2D(
        128, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        128, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)

    # ==================================
    # CNN BLOCK 4
    # ==================================

    x = layers.Conv2D(
        160, (3, 3),
        padding="same",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.SpatialDropout2D(0.20)(x)

    # ==================================
    # SEQUENCE CONVERSION
    # ==================================

    x = layers.Reshape((8, 8 * 160))(x)

    # ==================================
    # BIDIRECTIONAL LSTM
    # ==================================

    x = layers.Bidirectional(
        layers.LSTM(
            96,
            return_sequences=True,
            dropout=0.20
        )
    )(x)

    x = layers.LSTM(
        48,
        dropout=0.20
    )(x)

    # ==================================
    # CLASSIFICATION
    # ==================================

    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=l2_reg
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    # ==================================
    # BUILD MODEL
    # ==================================

    model = models.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0002
        ),

        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=0.02
        ),

        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

    print("\nExperiment 11 CNN-BiLSTM created successfully!")
