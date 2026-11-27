"""Unified trainer for Custom CNN and Transfer Learning models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import tensorflow as tf

from src.models.custom_cnn import build_custom_cnn
from src.models.transfer_learning import (
    ResNet50Preprocess,
    build_transfer_model,
    unfreeze_for_finetuning,
)


def _make_callbacks(
    ckpt_path: Path,
    early_stopping_patience: int,
    reduce_lr_patience: int,
) -> List[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-6,
            mode="min",
            verbose=1,
        ),
    ]


def _append_f1_to_history(history_dict: Dict[str, List[float]]) -> Dict[str, List[float]]:
    for prefix in ("", "val_"):
        p_key = f"{prefix}precision"
        r_key = f"{prefix}recall"
        f1_key = f"{prefix}f1"
        if p_key in history_dict and r_key in history_dict:
            f1_vals = []
            for p, r in zip(history_dict[p_key], history_dict[r_key]):
                denom = p + r
                f1_vals.append((2.0 * p * r / denom) if denom > 0 else 0.0)
            history_dict[f1_key] = f1_vals
    return history_dict


def _merge_histories(
    h1: Dict[str, List[float]], h2: Dict[str, List[float]]
) -> Dict[str, List[float]]:
    merged: Dict[str, List[float]] = {}
    for key in set(h1) | set(h2):
        merged[key] = list(h1.get(key, [])) + list(h2.get(key, []))
    return merged


def train_single_classifier(
    model_key: str,
    cfg: Dict[str, Any],
    train_ds: tf.data.Dataset,
    valid_ds: tf.data.Dataset,
    class_weights: Dict[int, float],
) -> Dict[str, Any]:
    """Train Custom CNN or a Transfer Learning model and persist checkpoint & history."""
    cls_cfg = cfg["classification"]
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    img_shape = (*cls_cfg["image_size"], 3)
    ckpt_path = models_dir / f"{model_key}.keras"
    patience_es = int(cls_cfg["early_stopping_patience"])
    patience_lr = int(cls_cfg["reduce_lr_patience"])

    start_time = time.perf_counter()
    finetune_start_epoch = None

    if model_key == "custom_cnn":
        model = build_custom_cnn(
            input_shape=img_shape,
            learning_rate=float(cls_cfg["learning_rate_cnn"]),
        )
        history = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=int(cls_cfg["epochs_custom_cnn"]),
            class_weight=class_weights,
            callbacks=_make_callbacks(ckpt_path, max(patience_es, 6), patience_lr),
            verbose=2,
        )
        merged_history = {k: [float(x) for x in v] for k, v in history.history.items()}
    else:
        model, base_model = build_transfer_model(
            backbone_name=model_key,
            input_shape=img_shape,
            learning_rate=float(cls_cfg["learning_rate_head"]),
        )
        print(f"\n[{model_key}] Phase 1: Training classification head (base frozen)...")
        h1 = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=int(cls_cfg["epochs_transfer_head"]),
            class_weight=class_weights,
            callbacks=_make_callbacks(ckpt_path, patience_es, patience_lr),
            verbose=2,
        )
        h1_dict = {k: [float(x) for x in v] for k, v in h1.history.items()}
        finetune_start_epoch = len(h1_dict.get("loss", []))

        print(f"\n[{model_key}] Phase 2: Fine-tuning top backbone layers...")
        unfreeze_for_finetuning(
            model,
            base_model,
            unfreeze_fraction=0.25,
            learning_rate=float(cls_cfg["learning_rate_finetune"]),
        )
        h2 = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=int(cls_cfg["epochs_transfer_finetune"]),
            class_weight=class_weights,
            callbacks=_make_callbacks(ckpt_path, patience_es, patience_lr),
            verbose=2,
        )
        h2_dict = {k: [float(x) for x in v] for k, v in h2.history.items()}
        merged_history = _merge_histories(h1_dict, h2_dict)

    elapsed_sec = time.perf_counter() - start_time
    merged_history = _append_f1_to_history(merged_history)

    # Ensure best checkpoint is saved cleanly without optimizer state (<100 MB for GitHub)
    if ckpt_path.exists():
        best_loaded = tf.keras.models.load_model(
            ckpt_path,
            custom_objects={"ResNet50Preprocess": ResNet50Preprocess},
            safe_mode=False,
        )
        infer_model = tf.keras.Model(
            best_loaded.inputs, best_loaded.outputs, name=best_loaded.name
        )
        infer_model.save(ckpt_path)
    else:
        infer_model = tf.keras.Model(model.inputs, model.outputs, name=model.name)
        infer_model.save(ckpt_path)

    payload = {
        "model_key": model_key,
        "checkpoint_path": str(ckpt_path),
        "training_time_sec": round(elapsed_sec, 2),
        "epochs_completed": len(merged_history.get("loss", [])),
        "finetune_start_epoch": finetune_start_epoch,
        "history": merged_history,
    }
    (reports_dir / f"{model_key}_history.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload
