# Aerial Object Classification & YOLOv8 Detection (Bird vs. Drone)

**Live Deployed App:** https://aerial-object-classification-detection-bvnabkxafuvtzlkdiguo4k.streamlit.app/

An end-to-end Deep Learning & Computer Vision system for **aerial surveillance, wildlife protection, and airspace security** that classifies aerial imagery into **Bird** vs. **Drone** (Custom CNN + Transfer Learning) and performs real-time **YOLOv8 object detection** with bounding-box localization, deployed in an interactive **Streamlit** web app.

---

## Key Results Summary

### 1. Image Classification (Held-Out Test Set: 215 images)

| Model | Test Accuracy | Precision | Recall | F1-Score | Macro F1 | ROC-AUC | CPU Latency (ms/img) | Model Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (Best Overall)** | **0.9860** | **0.9892** | **0.9787** | **0.9840** | **0.9858** | **0.9995** | 31.99 | 91.55 |
| **MobileNetV2 (Best Edge)** | **0.9860** | **0.9892** | **0.9787** | **0.9840** | **0.9858** | 0.9981 | **6.84** | **23.72** |
| **EfficientNetB0** | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 0.9811 | 0.9983 | 9.90 | 38.30 |
| **Custom CNN (Trained Baseline)** | 0.8372 | 0.8471 | 0.7660 | 0.8045 | 0.8325 | 0.8716 | 5.26 | 1.42 |
| *Majority-Class Dummy Baseline (Bird)* | *0.5628* | *0.0000* | *0.0000* | *0.0000* | *0.3601* | *0.5000* | — | — |

- **McNemar's Significance Test (`Custom CNN` vs. `ResNet50`):** `p = 6.68e-08` (`n01 = 3`, `n10 = 35`), confirming Transfer Learning's **+14.88%** accuracy gain over the custom baseline (and **+42.32%** over majority baseline) is highly statistically significant.

### 2. Object Detection with YOLOv8n (`416×416`, `freeze=10` backbone)

| Split | Images | Instances | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | CPU Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | 448 | 663 | 0.8479 | 0.7481 | 0.7918 | 0.4994 | 23.20 ms/img |
| **Held-Out Test** | 224 | 273 | **0.8836** | **0.7797** | **0.8198** | **0.5246** | **20.23 ms/img** |

Per-class test breakdown:
- **Drone:** Precision `0.8869` | Recall `0.8985` | **AP@0.50 `0.8767`** | AP@0.50:0.95 `0.5929`
- **Bird:** Precision `0.8803` | Recall `0.6610` | **AP@0.50 `0.7628`** | AP@0.50:0.95 `0.4563`

---

## Dataset Overview

1. **Classification Dataset (`3,319` RGB `.jpg` images, `416×416`, `0` corrupt)**
   - **Train:** `1,414` Bird / `1,248` Drone (`2,662` total; Chi-Square `p = 0.00129` -> balanced class weights applied)
   - **Valid:** `217` Bird / `225` Drone (`442` total)
   - **Test:** `121` Bird / `94` Drone (`215` total)
2. **Object Detection Dataset (`3,400` images, `4,859` YOLO bounding boxes, `0` label errors)**
   - **Train:** `2,728` images (`3,923` boxes: `2,566` Bird, `1,357` Drone; `66` background images)
   - **Valid:** `448` images (`663` boxes: `414` Bird, `249` Drone; `6` background images)
   - **Test:** `224` images (`273` boxes: `177` Bird, `96` Drone; `9` background images)

---

## Project Architecture

```text
├── configs/
│   ├── config.yaml                  # Central hyperparameters, seeds & dataset paths
│   └── yolo_data.yaml               # YOLOv8 dataset configuration
├── src/
│   ├── config.py                    # YAML loader & path resolver
│   ├── data/
│   │   ├── audit.py                 # Integrity, corrupt image & YOLO label checks
│   │   ├── eda.py                   # Univariate/bivariate/multivariate EDA & stats
│   │   └── preprocessing.py         # [0,1] normalization, 224x224 resize, augmentation
│   ├── models/
│   │   ├── custom_cnn.py            # 4-block Custom CNN (Conv, BN, Pool, Dropout)
│   │   ├── transfer_learning.py     # MobileNetV2, EfficientNetB0, ResNet50 builders
│   │   └── yolo_detector.py         # YOLOv8 train, val/test evaluation & inference
│   ├── training/
│   │   └── train_classifiers.py     # EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
│   └── evaluation/
│       ├── evaluate_classifiers.py  # Confusion matrices, ROC, classification reports
│       └── compare_models.py        # Benchmark table, McNemar test & winner selection
├── scripts/
│   ├── run_eda.py                   # Step 1: Audit & EDA
│   ├── run_classification.py        # Steps 2-7: Train, evaluate & compare classifiers
│   ├── run_yolo.py                  # YOLOv8 training, validation & test evaluation
│   └── generate_notebook.py         # Builds notebooks/Aerial_Object_Classification_and_YOLOv8.ipynb
├── notebooks/
│   └── Aerial_Object_Classification_and_YOLOv8.ipynb
├── docs/
│   ├── YOLOV8_DEEP_DIVE.md          # Detailed architecture, C2f, PAN-FPN, DFL & CIoU math
│   └── CAPSTONE_EXPLANATION.md      # 13-point capstone summary & mock interview Q&A
├── reports/
│   ├── eda_summary.json
│   ├── model_comparison.csv
│   ├── model_comparison_report.md
│   ├── yolo_metrics.json
│   └── figures/                     # All EDA, ROC, training curves & YOLO plots
├── tests/
│   └── test_pipeline.py             # Smoke tests for preprocessing, models & YAML
└── app.py                           # Interactive Streamlit deployment app
```

---

## Setup & Usage

### 1. Environment Installation
```bash
conda activate tf2.15
pip install -r requirements.txt
```

### 2. Run the Modular Pipeline
```bash
# Run smoke tests
python tests/test_pipeline.py

# Step 1: Dataset Audit, Statistical EDA & Plots
python scripts/run_eda.py

# Steps 2-7: Train, Evaluate & Compare Custom CNN + Transfer Learning Models
python scripts/run_classification.py

# Step 8: Train, Validate & Test YOLOv8 Object Detector
python scripts/run_yolo.py
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```

---

## Visual Highlights

| Classification Comparison | ROC Curves |
| :---: | :---: |
| ![Classification Model Comparison](reports/figures/model_comparison.png) | ![ROC Comparison](reports/figures/roc_curves_comparison.png) |

| YOLOv8 Training Curves | YOLOv8 Test Detections |
| :---: | :---: |
| ![YOLOv8 Training Results](reports/figures/yolo_training_results.png) | ![YOLOv8 Test Predictions](reports/figures/yolo_test_predictions.png) |

For full written EDA insights, see [reports/EDA_INSIGHTS.md](reports/EDA_INSIGHTS.md). For a deep architectural walkthrough of YOLOv8, see [docs/YOLOV8_DEEP_DIVE.md](docs/YOLOV8_DEEP_DIVE.md). For the 13-point capstone explanation and mock evaluation Q&A, see [docs/CAPSTONE_EXPLANATION.md](docs/CAPSTONE_EXPLANATION.md).

---

## Limitations & Future Improvements

- **CPU-Only Training Constraints:** All models were trained on an Intel i5-13420H CPU (`ResNet50` wall-clock time `43,583.86s` includes system sleep during Epoch 2 of fine-tuning). `YOLOv8n` used `416×416` resolution and `freeze=10` backbone freezing (`11` completed epochs) for CPU feasibility.
- **Small-Object Bird Recall (`0.6610` vs. Drone `0.8985`):** EDA confirmed Birds occupy `5.6×` smaller median bounding-box area (`0.05349` vs. `0.30071`) and appear in flocks of up to `27` objects/image. Training `YOLOv8s` at `640×640` with an unfrozen backbone on GPU is expected to improve distant-bird recall.
- **Model Compression for Deployment:** Saved `.keras` classifiers omit Adam optimizer states (`ResNet50` reduced from `216.19 MB` to `91.55 MB` with `0.0` prediction diff) so all trained artifacts live directly in GitHub under `100 MB` while remaining immediately runnable for inference.
