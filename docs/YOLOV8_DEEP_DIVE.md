# Deep Dive: YOLOv8 Object Detection Implementation for Aerial Surveillance

YOLOv8 (by Ultralytics) is a **single-stage, anchor-free object detector** that predicts both object classes (`Bird`, `Drone`) and tight bounding boxes in a single forward pass—making it ideal for real-time airspace monitoring and wildlife protection.

---

## 1. End-to-End Architecture

```text
Input Image (416 × 416 × 3)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  BACKBONE: Modified CSPDarknet with C2f + SPPF           │
│   • Stem: Conv(3×3, s=2) -> 208×208                      │
│   • Stage 1: Conv(s=2) + C2f  -> P2 (104×104)            │
│   • Stage 2: Conv(s=2) + C2f  -> P3 (52×52,  stride 8)   │
│   • Stage 3: Conv(s=2) + C2f  -> P4 (26×26,  stride 16)  │
│   • Stage 4: Conv(s=2) + C2f + SPPF -> P5 (13×13, s=32)  │
└──────────────────────────────────────────────────────────┘
        │  Multi-scale features: P3, P4, P5
        ▼
┌──────────────────────────────────────────────────────────┐
│  NECK: PAN-FPN (Top-Down + Bottom-Up Feature Fusion)     │
│   • Top-Down FPN: Upsample(P5) + Concat(P4) -> C2f       │
│                   Upsample(P4') + Concat(P3) -> C2f (N3) │
│   • Bottom-Up PAN: Downsample(N3) + Concat(P4') -> N4    │
│                    Downsample(N4) + Concat(P5)  -> N5    │
└──────────────────────────────────────────────────────────┘
        │  Fused feature maps: N3 (52×52), N4 (26×26), N5 (13×13)
        ▼
┌──────────────────────────────────────────────────────────┐
│  HEAD: Decoupled Anchor-Free Detection Heads (×3 scales) │
│   • Box Regression Branch: predicts 4×DFL bins (64 ch)   │
│   • Classification Branch: predicts C=2 logits (Bird/Drone)
└──────────────────────────────────────────────────────────┘
```

### Key Architectural Upgrades in YOLOv8 (vs YOLOv5)
1. **C2f Module (Cross-Stage Partial Bottleneck with 2 Convolutions)**:
   Replaces YOLOv5's `C3` block. `C2f` splits the feature tensor after the first `1×1` convolution and concatenates outputs from *all* intermediate `Bottleneck` residual blocks—increasing gradient flow paths and capturing fine edge textures needed to tell distant birds (curved wings) apart from drones (rotors/rigid frames).
2. **SPPF (Spatial Pyramid Pooling – Fast)**:
   Applies sequential `5×5` max-pooling layers (`k=5`, equivalent to `5×5`, `9×9`, and `13×13` receptive fields) and concatenates them to capture context at multiple spatial scales with minimal compute overhead.
3. **PAN-FPN Neck**:
   - **Top-down FPN** injects strong semantic context ("is it a bird or drone?") from coarse `P5` down to high-resolution `P3`.
   - **Bottom-up PAN** pushes crisp spatial localization ("exact pixel boundary") from `P3` up to `P4` and `P5`.
   - Crucially, `P3` (`52×52` grid at `416×416`) provides high spatial resolution for **small distant aerial objects** in the sky.
4. **Decoupled Head**:
   Classification (needs translation-invariant semantic features) and bounding-box regression (needs translation-sensitive edge/boundary features) use **separate `3×3` conv branches**, avoiding gradient interference.
5. **Anchor-Free Prediction**:
   Instead of regressing offsets relative to predefined anchor boxes, every spatial cell `(cx, cy)` on feature map `P3/P4/P5` directly predicts normalized distances `(l, t, r, b)` from the cell center to the 4 edges of the bounding box.

---

## 2. Label Assignment & Loss Functions

### TaskAlignedAssigner (Dynamic Positive/Negative Matching)
Rather than static IoU-threshold matching, YOLOv8 scores every candidate anchor point using an alignment metric:
$$t = s^{\alpha} \times u^{\beta}$$
where $s$ is the predicted classification score for the ground-truth class and $u = \text{IoU}(\hat{b}, b)$ is the overlap between predicted and true boxes. The top-$k$ highest-scoring candidates inside each ground-truth box become positive training targets.

### Multi-Task Training Loss
$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}}$$

1. **CIoU Loss (Complete IoU)**:
   Optimizes overlap, center-point Euclidean distance, and aspect-ratio consistency simultaneously—critical when separating elongated wingspans (birds) from compact square/wide multirotors (drones).
2. **DFL (Distribution Focal Loss)**:
   Models each box edge distance `(l, t, r, b)` as a discrete probability distribution over `reg_max = 16` bins rather than a brittle single scalar, allowing sharper localization around blurry or noisy sky edges.
3. **BCE (Binary Cross-Entropy)**:
   Supervises per-class presence logits (`Bird`, `Drone`) independently without forcing softmax competition across unrelated background regions.

---

## 3. Our Project Implementation (`src/models/yolo_detector.py`)

1. **Dataset Configuration (`configs/yolo_data.yaml`)**:
   Maps absolute paths to the 3,400 Roboflow-exported images (`2,728` train, `448` valid, `224` test) with YOLO normalized labels `<class_id> <x_center> <y_center> <width> <height>` for `nc: 2` (`0: Bird`, `1: Drone`).
2. **Model Variant (`yolov8n.pt`) & Resolution (`416×416`)**:
   We use the pretrained COCO `yolov8n` nano backbone (~3.2M parameters) at `imgsz=416` (matching the native `416×416` dataset resolution from `README.roboflow.txt`) so training and real-time inference remain fast on CPU while preserving high detection accuracy.
3. **Training & EarlyStopping (`train_yolo_detector`)**:
   - Trained with `epochs=20`, `patience=6`, `batch=16`, and Ultralytics built-in mosaic/scale/HSV augmentations.
   - Automatically saves the highest-fitness checkpoint to `models/yolov8_best.pt`.
4. **Validation & Held-Out Test Evaluation (`validate_and_test_yolo`)**:
   - Computes **Precision**, **Recall**, **mAP@0.50**, and **mAP@0.50:0.95** separately on `val` and `test` splits.
   - Exports Confusion Matrix, Precision-Recall (`PR_curve`), `F1_curve`, and `results.png` to `reports/figures/` and structured metrics to `reports/yolo_metrics.json`.
5. **Inference & Non-Maximum Suppression (NMS)**:
   During inference (`run_yolo_inference_on_image` & Streamlit `app.py`), raw multi-scale predictions are filtered by `conf` threshold (default `0.25`) and deduplicated with **NMS** (`iou=0.45`) so overlapping predictions collapse into one clean box per Bird or Drone.
