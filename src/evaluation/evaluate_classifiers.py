"""Evaluate trained classification models on the held-out test split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.models.transfer_learning import ResNet50Preprocess

sns.set_theme(style="whitegrid", context="notebook")


def load_saved_classifier(model_path: str | Path) -> tf.keras.Model:
    """Load a saved Keras classifier across both Keras 2 (TF 2.15) and Keras 3 (TF 2.16+)."""
    try:
        return tf.keras.models.load_model(
            str(model_path),
            custom_objects={"ResNet50Preprocess": ResNet50Preprocess},
            safe_mode=False,
        )
    except (TypeError, ModuleNotFoundError, ValueError):
        import tf_keras

        class _LegacyResNet50Preprocess(tf_keras.layers.Layer):
            def call(self, inputs):
                return tf_keras.applications.resnet50.preprocess_input(inputs * 255.0)

        tf_keras.utils.get_custom_objects()["aerial_cls>ResNet50Preprocess"] = (
            _LegacyResNet50Preprocess
        )
        return tf_keras.models.load_model(
            str(model_path),
            custom_objects={"ResNet50Preprocess": _LegacyResNet50Preprocess},
            compile=False,
        )


def plot_training_history(
    model_key: str,
    history_payload: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot training & validation accuracy, loss, and F1-score curves."""
    hist = history_payload["history"]
    epochs = list(range(1, len(hist.get("loss", [])) + 1))
    ft_epoch = history_payload.get("finetune_start_epoch")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    specs = [
        ("accuracy", "val_accuracy", "Accuracy"),
        ("loss", "val_loss", "Binary Cross-Entropy Loss"),
        ("f1", "val_f1", "F1-Score"),
    ]
    for ax, (tr_k, val_k, title) in zip(axes, specs):
        if tr_k in hist:
            ax.plot(epochs, hist[tr_k], marker="o", markersize=3, label="Train")
        if val_k in hist:
            ax.plot(epochs, hist[val_k], marker="s", markersize=3, label="Validation")
        if ft_epoch is not None and ft_epoch < len(epochs):
            ax.axvline(
                x=ft_epoch + 0.5,
                color="gray",
                linestyle="--",
                linewidth=1.2,
                label="Fine-tune Start",
            )
        ax.set_title(f"{model_key}: {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    model_key: str,
    out_path: Path,
) -> None:
    """Plot annotated confusion matrix with counts and row percentages."""
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
    annot = np.array(
        [
            [f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=[c.title() for c in class_names],
        yticklabels=[c.title() for c in class_names],
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"{model_key} — Test Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_classifier(
    model_key: str,
    cfg: Dict[str, Any],
    test_ds: tf.data.Dataset,
    class_names: List[str],
) -> Dict[str, Any]:
    """Run test-set evaluation, save plots, and return full metrics & predictions."""
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    figures_dir = Path(cfg["paths"]["outputs"]["figures_dir"])

    ckpt_path = models_dir / f"{model_key}.keras"
    history_path = reports_dir / f"{model_key}_history.json"
    history_payload = json.loads(history_path.read_text(encoding="utf-8"))

    model = load_saved_classifier(ckpt_path)

    y_true_batches: List[np.ndarray] = []
    x_batches: List[np.ndarray] = []
    for x_b, y_b in test_ds:
        x_batches.append(x_b.numpy())
        y_true_batches.append(y_b.numpy().ravel())

    x_test = np.concatenate(x_batches, axis=0)
    y_true = np.concatenate(y_true_batches, axis=0).astype(int)

    # Warmup + timed inference
    _ = model.predict(x_test[: min(8, len(x_test))], verbose=0)
    t0 = time.perf_counter()
    y_prob = model.predict(x_test, batch_size=32, verbose=0).ravel()
    infer_sec = time.perf_counter() - t0
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(
        y_true, y_pred, target_names=[c.title() for c in class_names], output_dict=True
    )
    cls_report_text = classification_report(
        y_true, y_pred, target_names=[c.title() for c in class_names]
    )
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    plot_training_history(
        model_key, history_payload, figures_dir / f"{model_key}_training_curves.png"
    )
    plot_confusion_matrix(
        cm, class_names, model_key, figures_dir / f"{model_key}_confusion_matrix.png"
    )

    model_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    result = {
        "model_key": model_key,
        "checkpoint_path": str(ckpt_path),
        "model_size_mb": round(model_size_mb, 2),
        "training_time_sec": history_payload["training_time_sec"],
        "epochs_completed": history_payload["epochs_completed"],
        "inference_ms_per_image": round((infer_sec / len(y_true)) * 1000.0, 2),
        "test_accuracy": round(acc, 4),
        "test_precision": round(prec, 4),
        "test_recall": round(rec, 4),
        "test_f1": round(f1, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "classification_report_text": cls_report_text,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "y_true": y_true.tolist(),
        "y_prob": y_prob.tolist(),
        "y_pred": y_pred.tolist(),
    }
    (reports_dir / f"{model_key}_eval.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
