"""Streamlit application for Aerial Object Classification (CNN/Transfer Learning) & YOLOv8 Detection."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import load_config
from src.evaluation.evaluate_classifiers import load_saved_classifier
from src.models.yolo_detector import run_yolo_inference_on_image

_IMAGE_WIDTH_KW = (
    {"use_container_width": True}
    if "use_container_width" in inspect.signature(st.image).parameters
    else {"use_column_width": True}
)

st.set_page_config(
    page_title="Aerial Object Classification & YOLOv8 Detection",
    page_icon="🛸",
    layout="wide",
)


@st.cache_resource
def get_config() -> Dict:
    return load_config()


@st.cache_resource
def get_classifier(model_path: str):
    return load_saved_classifier(model_path)


def _discover_classifiers(models_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    best_info_path = models_dir / "best_classifier_info.json"
    if best_info_path.exists():
        info = json.loads(best_info_path.read_text(encoding="utf-8"))
        raw_best = Path(info["best_model_path"])
        best_path = raw_best if raw_best.is_absolute() else (models_dir.parent / raw_best)
        if best_path.exists():
            found[f"Best Model ({info['best_model_key']})"] = best_path

    for key, label in [
        ("mobilenetv2", "MobileNetV2 (98.6% Acc)"),
        ("efficientnetb0", "EfficientNetB0 (98.1% Acc)"),
        ("custom_cnn", "Custom CNN (83.7% Acc)"),
        ("resnet50", "ResNet50 (98.6% Acc)"),
    ]:
        p = models_dir / f"{key}.keras"
        if p.exists():
            found[label] = p
    return found


def _classify_image(model, image: Image.Image, classes: List[str], img_size=(224, 224)) -> Dict:
    resized = image.convert("RGB").resize(img_size)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)

    t0 = time.perf_counter()
    prob_pos = float(model.predict(batch, verbose=0)[0][0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Binary alphabetical mapping: 0 -> bird, 1 -> drone
    prob_bird = 1.0 - prob_pos
    prob_drone = prob_pos
    if prob_pos >= 0.5:
        pred_label = classes[1].title()
        confidence = prob_drone
    else:
        pred_label = classes[0].title()
        confidence = prob_bird

    return {
        "label": pred_label,
        "confidence": confidence,
        "prob_bird": prob_bird,
        "prob_drone": prob_drone,
        "latency_ms": latency_ms,
    }


def _list_sample_test_images(cfg: Dict) -> Dict[str, Path]:
    samples: Dict[str, Path] = {}
    bundled_dir = Path(cfg["project_root"]) / "assets" / "samples"
    if bundled_dir.exists():
        for p in sorted(bundled_dir.glob("*.jpg")):
            samples[f"Demo Sample: {p.stem}"] = p

    test_det_dir = Path(cfg["paths"]["detection"]["test_images"])
    if test_det_dir.exists():
        for p in sorted(test_det_dir.glob("*.jpg"))[:12]:
            samples[f"Detection Test: {p.name[:24]}"] = p

    test_cls_dir = Path(cfg["paths"]["classification"]["test_dir"])
    for cls_name in cfg["project"]["classes"]:
        cls_sub = test_cls_dir / cls_name
        if cls_sub.exists():
            for p in sorted(cls_sub.glob("*.jpg"))[:4]:
                samples[f"Class Test ({cls_name.title()}): {p.name[:20]}"] = p
    return samples


def main() -> None:
    cfg = get_config()
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    figures_dir = Path(cfg["paths"]["outputs"]["figures_dir"])
    classes = cfg["project"]["classes"]

    st.title("Aerial Object Classification & YOLOv8 Detection")
    st.caption(
        "Real-time Bird vs. Drone aerial surveillance using Custom CNN, Transfer Learning, and YOLOv8."
    )

    classifiers = _discover_classifiers(models_dir)
    yolo_weights = models_dir / "yolov8_best.pt"

    with st.sidebar:
        st.header("Inference Controls")
        mode = st.radio(
            "Pipeline Mode",
            ["Both (Classification + YOLOv8)", "Classification Only", "YOLOv8 Detection Only"],
        )

        selected_cls_label = None
        if classifiers and mode != "YOLOv8 Detection Only":
            selected_cls_label = st.selectbox(
                "Classification Model", list(classifiers.keys())
            )
        elif mode != "YOLOv8 Detection Only":
            st.warning("No trained `.keras` classifier found in `models/`. Run `scripts/run_classification.py` first.")

        conf_thresh = st.slider("YOLOv8 Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
        iou_thresh = st.slider("YOLOv8 IoU (NMS) Threshold", 0.10, 0.90, 0.45, 0.05)

        st.divider()
        st.subheader("Quick Test Sample")
        sample_map = _list_sample_test_images(cfg)
        sample_choice = st.selectbox(
            "Optional: Pick a test image", ["None (use uploaded image)"] + list(sample_map.keys())
        )

    tab_infer, tab_metrics, tab_yolo = st.tabs(
        ["Live Prediction & Detection", "Model Comparison & EDA", "YOLOv8 Architecture"]
    )

    with tab_infer:
        uploaded = st.file_uploader(
            "Upload an aerial image (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"]
        )

        input_image: Image.Image | None = None
        source_caption = ""
        if uploaded is not None:
            input_image = Image.open(uploaded).convert("RGB")
            source_caption = f"Uploaded: {uploaded.name}"
        elif sample_choice != "None (use uploaded image)":
            sample_path = sample_map[sample_choice]
            input_image = Image.open(sample_path).convert("RGB")
            source_caption = f"Sample: {sample_path.name}"

        if input_image is None:
            st.info("Upload an image above or select a quick test sample from the sidebar to run inference.")
        else:
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("Image Classification (224x224)")
                st.image(input_image, caption=source_caption, **_IMAGE_WIDTH_KW)

                if mode != "YOLOv8 Detection Only" and selected_cls_label:
                    cls_model = get_classifier(str(classifiers[selected_cls_label]))
                    res = _classify_image(
                        cls_model,
                        input_image,
                        classes,
                        tuple(cfg["classification"]["image_size"]),
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Predicted Class", res["label"])
                    m2.metric("Confidence", f"{res['confidence'] * 100:.2f}%")
                    m3.metric("Latency", f"{res['latency_ms']:.1f} ms")

                    st.write("**Class Probability Breakdown**")
                    st.progress(res["prob_bird"], text=f"Bird: {res['prob_bird'] * 100:.2f}%")
                    st.progress(res["prob_drone"], text=f"Drone: {res['prob_drone'] * 100:.2f}%")

            with col_right:
                st.subheader("YOLOv8 Object Detection")
                if mode == "Classification Only":
                    st.info("Switch Pipeline Mode in the sidebar to enable YOLOv8 detection.")
                elif not yolo_weights.exists():
                    st.warning("Trained YOLOv8 weights (`models/yolov8_best.pt`) not found. Run `scripts/run_yolo.py` first.")
                else:
                    det_out = run_yolo_inference_on_image(
                        yolo_weights,
                        input_image,
                        imgsz=int(cfg["detection"]["imgsz"]),
                        conf=conf_thresh,
                        iou=iou_thresh,
                    )
                    st.image(
                        det_out["annotated_image"],
                        caption=f"YOLOv8 Detections ({len(det_out['detections'])} found)",
                        **_IMAGE_WIDTH_KW,
                    )
                    birds_n = sum(1 for d in det_out["detections"] if d["class_name"].lower() == "bird")
                    drones_n = sum(1 for d in det_out["detections"] if d["class_name"].lower() == "drone")
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Birds Detected", birds_n)
                    d2.metric("Drones Detected", drones_n)
                    d3.metric("Inference Time", f"{det_out['inference_ms']:.1f} ms")

                    if det_out["detections"]:
                        det_df = pd.DataFrame(det_out["detections"])
                        st.dataframe(det_df, use_container_width=True)
                    else:
                        st.info("No objects exceeded the current confidence threshold.")

    with tab_metrics:
        st.subheader("Classification & Detection Benchmarks")
        comp_csv = reports_dir / "model_comparison.csv"
        if comp_csv.exists():
            st.markdown("**Classification Model Comparison (Test Set)**")
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
        else:
            st.info("Run `scripts/run_classification.py` to populate classification benchmarks.")

        yolo_json = reports_dir / "yolo_metrics.json"
        if yolo_json.exists():
            ym = json.loads(yolo_json.read_text(encoding="utf-8"))
            st.markdown("**YOLOv8 Object Detection Metrics (Test Set)**")
            t_metrics = ym.get("test", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("mAP@0.50", f"{t_metrics.get('mAP50', 0):.4f}")
            c2.metric("mAP@0.50:0.95", f"{t_metrics.get('mAP50_95', 0):.4f}")
            c3.metric("Precision", f"{t_metrics.get('precision', 0):.4f}")
            c4.metric("Recall", f"{t_metrics.get('recall', 0):.4f}")

        st.divider()
        st.subheader("Visualizations")
        fig_files = [
            ("Classification Model Comparison", figures_dir / "model_comparison.png"),
            ("ROC Curves Comparison", figures_dir / "roc_curves_comparison.png"),
            ("YOLOv8 Training Results", figures_dir / "yolo_training_results.png"),
            ("YOLOv8 Test Predictions", figures_dir / "yolo_test_predictions.png"),
            ("EDA: Class Distribution", figures_dir / "eda_class_distribution.png"),
            ("EDA: Image Properties", figures_dir / "eda_image_properties.png"),
            ("EDA: YOLOv8 Dataset", figures_dir / "eda_yolo_distribution.png"),
        ]
        cols = st.columns(2)
        idx = 0
        for title, path in fig_files:
            if path.exists():
                cols[idx % 2].image(str(path), caption=title, **_IMAGE_WIDTH_KW)
                idx += 1

    with tab_yolo:
        st.subheader("How YOLOv8 Works Under the Hood")
        st.markdown(
            """
1. **Backbone (Modified CSPDarknet53 with C2f)**:
   Extracts hierarchical spatial features across scales using `Conv + BatchNorm + SiLU` and **C2f** (Cross-Stage Partial bottleneck with 2 convolutions) blocks for richer gradient flow, ending in an **SPPF** (Spatial Pyramid Pooling Fast) block.
2. **Neck (PAN-FPN — Path Aggregation Network + Feature Pyramid Network)**:
   Fuses high-level semantic features (top-down) with fine-grained spatial localization features (bottom-up) at `P3` (stride 8, small aerial objects), `P4` (stride 16, medium objects), and `P5` (stride 32, large objects).
3. **Decoupled Anchor-Free Head**:
   Separates classification and bounding-box regression into independent branches and predicts bounding-box offsets directly from grid cell centers—eliminating manual anchor box tuning.
4. **Loss Functions & Label Assignment**:
   - **TaskAlignedAssigner** dynamically matches positive predictions using classification score × IoU alignment.
   - **CIoU Loss** + **Distribution Focal Loss (DFL)** for sharp bounding box regression.
   - **Binary Cross-Entropy (BCE)** for class probabilities.
            """
        )


if __name__ == "__main__":
    main()
