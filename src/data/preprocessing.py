"""Classification data loading, [0, 1] normalization, augmentation, and class weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

AUTOTUNE = tf.data.AUTOTUNE


def build_augmentation_layer(cfg: Dict[str, Any]) -> tf.keras.Sequential:
    """Build Keras augmentation pipeline: rotation, flip, zoom, brightness, contrast, crop."""
    img_h, img_w = cfg["classification"]["image_size"]
    aug_cfg = cfg["classification"]["augmentation"]
    seed = int(cfg["project"]["seed"])

    crop_scale = float(aug_cfg.get("crop_min_scale", 0.85))
    pre_h = int(round(img_h / crop_scale))
    pre_w = int(round(img_w / crop_scale))

    layers = [
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(
            float(aug_cfg["rotation_factor"]), fill_mode="reflect", seed=seed + 1
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-float(aug_cfg["zoom_factor"]), float(aug_cfg["zoom_factor"])),
            width_factor=(-float(aug_cfg["zoom_factor"]), float(aug_cfg["zoom_factor"])),
            fill_mode="reflect",
            seed=seed + 2,
        ),
        tf.keras.layers.RandomBrightness(
            factor=float(aug_cfg["brightness_factor"]),
            value_range=(0.0, 1.0),
            seed=seed + 3,
        ),
        tf.keras.layers.RandomContrast(
            factor=float(aug_cfg["contrast_factor"]), seed=seed + 4
        ),
        tf.keras.layers.Resizing(pre_h, pre_w),
        tf.keras.layers.RandomCrop(img_h, img_w, seed=seed + 5),
    ]
    return tf.keras.Sequential(layers, name="aerial_data_augmentation")


def compute_balanced_class_weights(train_dir: Path, class_names: List[str]) -> Dict[int, float]:
    """Compute balanced class weights from directory counts to mitigate class imbalance."""
    labels: List[int] = []
    for idx, cls_name in enumerate(class_names):
        cls_dir = train_dir / cls_name
        count = sum(1 for p in cls_dir.iterdir() if p.is_file())
        labels.extend([idx] * count)

    labels_arr = np.array(labels)
    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(labels_arr), y=labels_arr
    )
    return {int(cls_idx): float(w) for cls_idx, w in zip(np.unique(labels_arr), weights)}


def build_classification_datasets(
    cfg: Dict[str, Any],
    augment_train: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str], Dict[int, float]]:
    """Load train/valid/test datasets resized to 224x224 and normalized to [0, 1]."""
    cls_paths = cfg["paths"]["classification"]
    img_size = tuple(cfg["classification"]["image_size"])
    batch_size = int(cfg["classification"]["batch_size"])
    seed = int(cfg["project"]["seed"])

    train_raw = tf.keras.utils.image_dataset_from_directory(
        cls_paths["train_dir"],
        labels="inferred",
        label_mode="binary",
        image_size=img_size,
        batch_size=None,
        shuffle=False,
    )
    valid_raw = tf.keras.utils.image_dataset_from_directory(
        cls_paths["valid_dir"],
        labels="inferred",
        label_mode="binary",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        cls_paths["test_dir"],
        labels="inferred",
        label_mode="binary",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    class_names = list(train_raw.class_names)
    class_weights = compute_balanced_class_weights(Path(cls_paths["train_dir"]), class_names)

    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    aug_layer = build_augmentation_layer(cfg) if augment_train else None

    def _prepare_train(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        x = rescale(tf.cast(images, tf.float32))
        if aug_layer is not None:
            x = tf.clip_by_value(aug_layer(x, training=True), 0.0, 1.0)
        return x, labels

    def _prepare_eval(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        x = rescale(tf.cast(images, tf.float32))
        return x, labels

    # Cache uint8 resized tensors (~400 MB) in RAM so OneDrive JPEG I/O happens once
    train_ds = (
        train_raw.map(lambda x, y: (tf.cast(x, tf.uint8), y), num_parallel_calls=AUTOTUNE)
        .cache()
        .shuffle(3000, seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size)
        .map(_prepare_train, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    valid_ds = valid_raw.map(_prepare_eval, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
    test_ds = test_raw.map(_prepare_eval, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

    return train_ds, valid_ds, test_ds, class_names, class_weights


def save_augmentation_preview(cfg: Dict[str, Any], out_path: Path) -> None:
    """Save a visual comparison grid showing augmented variants of sample images."""
    cls_paths = cfg["paths"]["classification"]
    img_size = tuple(cfg["classification"]["image_size"])
    aug_layer = build_augmentation_layer(cfg)

    samples = []
    for cls_name in cfg["project"]["classes"]:
        cls_dir = Path(cls_paths["train_dir"]) / cls_name
        first_img = sorted(p for p in cls_dir.iterdir() if p.is_file())[0]
        raw = tf.keras.utils.load_img(first_img, target_size=img_size)
        arr = tf.keras.utils.img_to_array(raw) / 255.0
        samples.append((cls_name.title(), tf.expand_dims(arr, axis=0)))

    fig, axes = plt.subplots(len(samples), 5, figsize=(15, 6))
    for row_idx, (label, img_tensor) in enumerate(samples):
        axes[row_idx, 0].imshow(np.clip(img_tensor[0].numpy(), 0.0, 1.0))
        axes[row_idx, 0].set_title(f"{label} (Original [0,1])", fontsize=9)
        axes[row_idx, 0].axis("off")
        for col_idx in range(1, 5):
            aug_img = aug_layer(img_tensor, training=True)[0].numpy()
            axes[row_idx, col_idx].imshow(np.clip(aug_img, 0.0, 1.0))
            axes[row_idx, col_idx].set_title(f"Augmented #{col_idx}", fontsize=9)
            axes[row_idx, col_idx].axis("off")

    fig.suptitle(
        "Data Augmentation Pipeline (Flip, Rotation, Zoom, Brightness, Contrast, Crop)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
