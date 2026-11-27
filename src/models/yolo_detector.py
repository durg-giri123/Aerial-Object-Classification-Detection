"""YOLOv8 Object Detection training, validation, and inference wrapper."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO


def prepare_yolo_data_yaml(cfg: Dict[str, Any]) -> Path:
    """Write a YOLOv8 data.yaml with verified absolute paths to train/valid/test splits."""
    det_paths = cfg["paths"]["detection"]
    yaml_path = Path(det_paths["yolo_data_yaml"])
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    content = "\n".join(
        [
            f"train: {Path(det_paths['train_images']).as_posix()}",
            f"val: {Path(det_paths['valid_images']).as_posix()}",
            f"test: {Path(det_paths['test_images']).as_posix()}",
            "",
            "nc: 2",
            "names:",
            "  0: Bird",
            "  1: Drone",
            "",
        ]
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def train_yolo_detector(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Train YOLOv8 on the aerial Bird/Drone object detection dataset."""
    det_cfg = cfg["detection"]
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    yolo_runs_dir = Path(cfg["paths"]["outputs"]["yolo_runs_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    yolo_runs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = prepare_yolo_data_yaml(cfg)
    model = YOLO(str(det_cfg["model_weights"]))

    t0 = time.perf_counter()
    results = model.train(
        data=str(data_yaml),
        imgsz=int(det_cfg["imgsz"]),
        epochs=int(det_cfg["epochs"]),
        patience=int(det_cfg["patience"]),
        batch=int(det_cfg["batch"]),
        workers=int(det_cfg["workers"]),
        cache=det_cfg.get("cache", True),
        freeze=det_cfg.get("freeze", None),
        seed=int(cfg["project"]["seed"]),
        project=str(yolo_runs_dir),
        name="yolov8_aerial",
        exist_ok=True,
        device="cpu",
        pretrained=True,
        verbose=True,
    )
    train_sec = time.perf_counter() - t0

    run_dir = Path(results.save_dir)
    best_pt_src = run_dir / "weights" / "best.pt"
    best_pt_dst = models_dir / "yolov8_best.pt"
    if best_pt_src.exists():
        shutil.copy2(best_pt_src, best_pt_dst)

    return {
        "run_dir": str(run_dir),
        "best_weights": str(best_pt_dst),
        "training_time_sec": round(train_sec, 2),
        "data_yaml": str(data_yaml),
    }


def validate_and_test_yolo(cfg: Dict[str, Any], weights_path: Path | None = None) -> Dict[str, Any]:
    """Evaluate trained YOLOv8 on validation & held-out test splits and run sample inference."""
    det_cfg = cfg["detection"]
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    yolo_runs_dir = Path(cfg["paths"]["outputs"]["yolo_runs_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    figures_dir = Path(cfg["paths"]["outputs"]["figures_dir"])

    best_pt = weights_path or (models_dir / "yolov8_best.pt")
    if not best_pt.exists():
        raise FileNotFoundError(f"Trained YOLOv8 weights not found: {best_pt}")

    data_yaml = prepare_yolo_data_yaml(cfg)
    model = YOLO(str(best_pt))

    val_metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(det_cfg["imgsz"]),
        batch=int(det_cfg["batch"]),
        project=str(yolo_runs_dir),
        name="yolov8_val",
        exist_ok=True,
        device="cpu",
    )
    test_metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(det_cfg["imgsz"]),
        batch=int(det_cfg["batch"]),
        project=str(yolo_runs_dir),
        name="yolov8_test",
        exist_ok=True,
        device="cpu",
    )

    # Copy key Ultralytics plots to reports/figures for unified documentation
    train_run_dir = yolo_runs_dir / "yolov8_aerial"
    for fname, out_name in [
        ("results.png", "yolo_training_results.png"),
    ]:
        src = train_run_dir / fname
        if src.exists():
            shutil.copy2(src, figures_dir / out_name)

    test_run_dir = Path(test_metrics.save_dir)
    for src_name, dst_name in [
        ("confusion_matrix.png", "yolo_test_confusion_matrix.png"),
        ("confusion_matrix_normalized.png", "yolo_test_confusion_matrix_norm.png"),
        ("BoxPR_curve.png", "yolo_test_pr_curve.png"),
        ("PR_curve.png", "yolo_test_pr_curve.png"),
        ("BoxF1_curve.png", "yolo_test_f1_curve.png"),
        ("F1_curve.png", "yolo_test_f1_curve.png"),
    ]:
        src = test_run_dir / src_name
        if src.exists():
            shutil.copy2(src, figures_dir / dst_name)

    # Run inference on 8 test images and build a visual grid
    test_imgs = sorted(Path(cfg["paths"]["detection"]["test_images"]).glob("*.jpg"))[:8]
    if test_imgs:
        preds = model.predict(
            source=[str(p) for p in test_imgs],
            imgsz=int(det_cfg["imgsz"]),
            conf=float(det_cfg["conf_threshold"]),
            iou=float(det_cfg["iou_threshold"]),
            device="cpu",
            verbose=False,
        )
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, res in zip(axes.flat, preds):
            plotted_bgr = res.plot()
            plotted_rgb = plotted_bgr[:, :, ::-1]
            ax.imshow(plotted_rgb)
            ax.set_title(f"{len(res.boxes)} det(s)", fontsize=9)
            ax.axis("off")
        fig.suptitle("YOLOv8 Test Set Detections (Bird vs Drone)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(figures_dir / "yolo_test_predictions.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def _extract_box_metrics(m: Any) -> Dict[str, Any]:
        box = m.box
        per_class = {}
        names = m.names
        for idx, cid in enumerate(box.ap_class_index):
            cls_name = names.get(int(cid), str(cid))
            per_class[cls_name] = {
                "precision": round(float(box.p[idx]), 4),
                "recall": round(float(box.r[idx]), 4),
                "ap50": round(float(box.ap50[idx]), 4),
                "ap50_95": round(float(box.ap[idx]), 4),
            }
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
            "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()},
            "per_class": per_class,
        }

    summary = {
        "weights_path": str(best_pt),
        "val": _extract_box_metrics(val_metrics),
        "test": _extract_box_metrics(test_metrics),
    }
    (reports_dir / "yolo_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_yolo_inference_on_image(
    weights_path: str | Path,
    image: Image.Image,
    imgsz: int = 416,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, Any]:
    """Run YOLOv8 inference on a single PIL image and return annotated image + detections."""
    model = YOLO(str(weights_path))
    results = model.predict(
        source=image.convert("RGB"),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device="cpu",
        verbose=False,
    )
    res = results[0]
    annotated_rgb = res.plot()[:, :, ::-1]
    detections: List[Dict[str, Any]] = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        detections.append(
            {
                "class_id": cls_id,
                "class_name": res.names.get(cls_id, str(cls_id)),
                "confidence": round(float(box.conf[0]), 4),
                "bbox_xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            }
        )
    return {
        "annotated_image": Image.fromarray(annotated_rgb),
        "detections": detections,
        "inference_ms": round(float(res.speed.get("inference", 0.0)), 2),
    }
