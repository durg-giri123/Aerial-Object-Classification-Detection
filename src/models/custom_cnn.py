"""Custom CNN architecture for binary aerial classification (Bird vs Drone)."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    learning_rate: float = 5e-4,
) -> tf.keras.Model:
    """Build a 4-block Custom CNN with Conv2D, BatchNormalization, MaxPooling, and Dropout."""
    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    x = inputs

    for block_idx, (filters, drop_rate) in enumerate(
        [(16, 0.10), (32, 0.15), (64, 0.20), (128, 0.25)], start=1
    ):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"conv_{block_idx}",
        )(x)
        x = tf.keras.layers.BatchNormalization(momentum=0.9, name=f"bn_{block_idx}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{block_idx}")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{block_idx}")(x)
        x = tf.keras.layers.Dropout(drop_rate, name=f"drop_{block_idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(128, use_bias=False, name="fc_1")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn_fc1")(x)
    x = tf.keras.layers.Activation("relu", name="relu_fc1")(x)
    x = tf.keras.layers.Dropout(0.35, name="drop_fc1")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CustomCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
