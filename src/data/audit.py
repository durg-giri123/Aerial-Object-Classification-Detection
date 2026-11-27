"""Dataset auditing and integrity checks for Classification and YOLOv8 Detection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def audit_classification_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Audit train/valid/test splits of the classification dataset."""
    cls_paths = cfg["paths"]["classification"]
    splits = {
        "train": Path(cls_paths["train_dir"]),
        "valid": Path(cls_paths["valid_dir"]),
        "test": Path(cls_paths["test_dir"]),
    }

    split_summary: Dict[str, Any] = {}
    corrupt_files: List[str] = []
    image_records: List[Dict[str, Any]] = []

    for split_name, split_dir in splits.items():
        if not split_dir.exists():
            raise FileNotFoundError(f"Classification split directory not found: {split_dir}")

        class_counts: Dict[str, int] = {}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = class_dir.name
            files = sorted(p for p in class_dir.iterdir() if _is_image_file(p))
            class_counts[class_name] = len(files)

            for img_path in files:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        arr = np.asarray(rgb, dtype=np.float32) / 255.0
                        r_mean, g_mean, b_mean = arr.mean(axis=(0, 1)).tolist()
                        brightness = float(arr.mean())
                        contrast = float(arr.std())
                        image_records.append(
                            {
                                "split": split_name,
                                "class": class_name,
                                "path": str(img_path),
                                "width": int(w),
                                "height": int(h),
                                "aspect_ratio": round(w / max(h, 1), 4),
                                "brightness": brightness,
                                "contrast": contrast,
                                "r_mean": r_mean,
                                "g_mean": g_mean,
                                "b_mean": b_mean,
                                "mode": im.mode,
                            }
                        )
                except (UnidentifiedImageError, OSError, ValueError):
                    corrupt_files.append(str(img_path))

        total = sum(class_counts.values())
        minority = min(class_counts.values()) if class_counts else 0
        majority = max(class_counts.values()) if class_counts else 0
        split_summary[split_name] = {
            "counts": class_counts,
            "total": total,
            "imbalance_ratio": round(majority / minority, 3) if minority else None,
        }

    return {
        "splits": split_summary,
        "total_images": sum(v["total"] for v in split_summary.values()),
        "corrupt_files": corrupt_files,
        "records": image_records,
    }


def _parse_yolo_label_file(
    label_path: Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse one YOLOv8 .txt label file and validate normalized bbox coordinates."""
    boxes: List[Dict[str, Any]] = []
    issues: List[str] = []
    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return boxes, issues

    for line_no, raw in enumerate(content.splitlines(), start=1):
        parts = raw.strip().split()
        if len(parts) != 5:
            issues.append(f"{label_path.name}:L{line_no} expected 5 columns, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = (float(x) for x in parts[1:])
        except ValueError:
            issues.append(f"{label_path.name}:L{line_no} non-numeric label values")
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            issues.append(
                f"{label_path.name}:L{line_no} out-of-range coords ({xc}, {yc}, {bw}, {bh})"
            )
        boxes.append(
            {
                "class_id": cls_id,
                "x_center": xc,
                "y_center": yc,
                "width": bw,
                "height": bh,
                "area": bw * bh,
                "aspect_ratio": bw / max(bh, 1e-6),
            }
        )
    return boxes, issues


def audit_detection_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Audit train/valid/test splits of the YOLOv8 object detection dataset."""
    det_paths = cfg["paths"]["detection"]
    splits = {
        "train": (Path(det_paths["train_images"]), Path(det_paths["train_labels"])),
        "valid": (Path(det_paths["valid_images"]), Path(det_paths["valid_labels"])),
        "test": (Path(det_paths["test_images"]), Path(det_paths["test_labels"])),
    }

    split_summary: Dict[str, Any] = {}
    box_records: List[Dict[str, Any]] = []
    corrupt_images: List[str] = []
    label_issues: List[str] = []

    for split_name, (img_dir, lbl_dir) in splits.items():
        if not img_dir.exists() or not lbl_dir.exists():
            raise FileNotFoundError(
                f"Detection split missing images or labels: {img_dir}, {lbl_dir}"
            )

        img_map = {p.stem: p for p in img_dir.iterdir() if _is_image_file(p)}
        lbl_map = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"}

        missing_labels = sorted(set(img_map) - set(lbl_map))
        orphan_labels = sorted(set(lbl_map) - set(img_map))

        empty_labels = 0
        class_counter: Counter[int] = Counter()
        boxes_per_image: List[int] = []

        for stem, img_path in sorted(img_map.items()):
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                corrupt_images.append(str(img_path))

            lbl_path = lbl_map.get(stem)
            if lbl_path is None:
                continue
            boxes, issues = _parse_yolo_label_file(lbl_path)
            label_issues.extend(issues)
            if not boxes:
                empty_labels += 1
            boxes_per_image.append(len(boxes))
            for b in boxes:
                class_counter[b["class_id"]] += 1
                box_records.append(
                    {
                        "split": split_name,
                        "stem": stem,
                        "image_path": str(img_path),
                        "label_path": str(lbl_path),
                        **b,
                    }
                )

        split_summary[split_name] = {
            "num_images": len(img_map),
            "num_labels": len(lbl_map),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "empty_label_files": empty_labels,
            "total_boxes": sum(class_counter.values()),
            "boxes_by_class_id": {str(k): v for k, v in sorted(class_counter.items())},
            "avg_boxes_per_image": round(float(np.mean(boxes_per_image)), 3)
            if boxes_per_image
            else 0.0,
            "max_boxes_per_image": int(max(boxes_per_image)) if boxes_per_image else 0,
        }

    return {
        "splits": split_summary,
        "total_images": sum(v["num_images"] for v in split_summary.values()),
        "total_boxes": sum(v["total_boxes"] for v in split_summary.values()),
        "corrupt_images": corrupt_images,
        "label_issues": label_issues,
        "box_records": box_records,
    }
