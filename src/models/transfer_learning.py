"""Transfer learning model builders (ResNet50, MobileNetV2, EfficientNetB0)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import tensorflow as tf


def _apply_resnet50_preprocess(inputs: tf.Tensor) -> tf.Tensor:
    """Convert [0, 1] RGB tensors into ResNet50 BGR zero-centered tensors via Conv2D."""
    pre_conv = tf.keras.layers.Conv2D(
        3, kernel_size=1, use_bias=True, trainable=False, name="resnet_preprocess_conv"
    )
    out = pre_conv(inputs)
    kernel = np.zeros((1, 1, 3, 3), dtype="float32")
    kernel[0, 0, 0, 2] = 255.0
    kernel[0, 0, 1, 1] = 255.0
    kernel[0, 0, 2, 0] = 255.0
    bias = np.array([-103.939, -116.779, -123.68], dtype="float32")
    pre_conv.set_weights([kernel, bias])
    return out


def _compile_binary_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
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


def build_transfer_model(
    backbone_name: str,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    learning_rate: float = 5e-4,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build a frozen-base transfer learning model and return (full_model, base_model)."""
    name_key = backbone_name.lower()
    inputs = tf.keras.Input(shape=input_shape, name="image_input")

    if name_key == "mobilenetv2":
        x = tf.keras.layers.Rescaling(2.0, offset=-1.0, name="mobilenet_scale")(inputs)
        base_model = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        display_name = "MobileNetV2"
    elif name_key == "efficientnetb0":
        x = tf.keras.layers.Rescaling(255.0, name="effnet_scale")(inputs)
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        display_name = "EfficientNetB0"
    elif name_key == "resnet50":
        x = _apply_resnet50_preprocess(inputs)
        base_model = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
        display_name = "ResNet50"
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    base_model.trainable = False
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_drop_1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_drop_2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=display_name)
    _compile_binary_model(model, learning_rate=learning_rate)
    return model, base_model


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_fraction: float = 0.25,
    learning_rate: float = 5e-5,
) -> tf.keras.Model:
    """Unfreeze top fraction of backbone layers (keeping BatchNorm frozen) and recompile."""
    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = int(total_layers * (1.0 - unfreeze_fraction))

    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return _compile_binary_model(model, learning_rate=learning_rate)
