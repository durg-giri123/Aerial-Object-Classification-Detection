"""Smoke tests for config, dataset audit, preprocessing shapes, and model builders."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.preprocessing import build_augmentation_layer
from src.models.custom_cnn import build_custom_cnn
from src.models.transfer_learning import build_transfer_model
from src.models.yolo_detector import prepare_yolo_data_yaml


def test_config_and_paths() -> None:
    cfg = load_config()
    for path in cfg["paths"]["classification"].values():
        assert Path(path).exists(), f"Missing path: {path}"
    for key, path in cfg["paths"]["detection"].items():
        if key != "yolo_data_yaml":
            assert Path(path).exists(), f"Missing path: {path}"


def test_augmentation_output_range_and_shape() -> None:
    cfg = load_config()
    aug = build_augmentation_layer(cfg)
    dummy = tf.random.uniform((4, 224, 224, 3), minval=0.0, maxval=1.0)
    out = aug(dummy, training=True).numpy()
    assert out.shape == (4, 224, 224, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_classifier_architectures() -> None:
    dummy = np.random.rand(2, 224, 224, 3).astype(np.float32)
    cnn = build_custom_cnn()
    assert cnn.predict(dummy, verbose=0).shape == (2, 1)

    for backbone in ("mobilenetv2", "efficientnetb0", "resnet50"):
        model, _ = build_transfer_model(backbone)
        out = model.predict(dummy, verbose=0)
        assert out.shape == (2, 1)
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_yolo_yaml_creation() -> None:
    cfg = load_config()
    yaml_path = prepare_yolo_data_yaml(cfg)
    assert yaml_path.exists()
    text = yaml_path.read_text(encoding="utf-8")
    assert "nc: 2" in text
    assert "0: Bird" in text
    assert "1: Drone" in text


if __name__ == "__main__":
    test_config_and_paths()
    test_augmentation_output_range_and_shape()
    test_classifier_architectures()
    test_yolo_yaml_creation()
    print("All smoke tests passed!")
