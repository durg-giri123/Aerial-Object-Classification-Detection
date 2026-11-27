"""CLI entrypoint to train, evaluate, and compare classification models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_output_dirs, load_config
from src.data.preprocessing import (
    build_classification_datasets,
    save_augmentation_preview,
)
from src.evaluation.compare_models import compare_and_select_best
from src.evaluation.evaluate_classifiers import evaluate_classifier
from src.training.train_classifiers import train_single_classifier

DEFAULT_MODELS = ["custom_cnn", "mobilenetv2", "efficientnetb0", "resnet50"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate aerial classifiers.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Subset of models to train/evaluate.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate existing checkpoints.",
    )
    args = parser.parse_args()

    cfg = load_config()
    ensure_output_dirs(cfg)
    tf.keras.utils.set_random_seed(int(cfg["project"]["seed"]))

    save_augmentation_preview(
        cfg, Path(cfg["paths"]["outputs"]["figures_dir"]) / "augmentation_preview.png"
    )
    train_ds, valid_ds, test_ds, class_names, class_weights = build_classification_datasets(cfg)
    print(f"Classes: {class_names} | Balanced class weights: {class_weights}")

    if not args.eval_only:
        for model_key in args.models:
            print(f"\n{'=' * 60}\nTraining {model_key}\n{'=' * 60}")
            train_single_classifier(model_key, cfg, train_ds, valid_ds, class_weights)

    eval_results = []
    for model_key in args.models:
        print(f"\nEvaluating {model_key} on test set...")
        res = evaluate_classifier(model_key, cfg, test_ds, class_names)
        print(res["classification_report_text"])
        eval_results.append(res)

    best_info = compare_and_select_best(eval_results, cfg)
    print("\nBest Classifier Summary:")
    print(json.dumps(best_info, indent=2))


if __name__ == "__main__":
    main()
