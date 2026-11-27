"""CLI entrypoint to train, validate, and test YOLOv8 object detection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_output_dirs, load_config
from src.models.yolo_detector import train_yolo_detector, validate_and_test_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate YOLOv8 detector.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and validate existing best weights.",
    )
    args = parser.parse_args()

    cfg = load_config()
    ensure_output_dirs(cfg)

    if not args.eval_only:
        train_info = train_yolo_detector(cfg)
        print("YOLOv8 Training Completed:")
        print(json.dumps(train_info, indent=2))

    eval_summary = validate_and_test_yolo(cfg)
    print("\nYOLOv8 Validation & Test Summary:")
    print(json.dumps(eval_summary, indent=2))


if __name__ == "__main__":
    main()
