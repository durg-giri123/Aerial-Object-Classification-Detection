# Capstone Explanation & Live Evaluation Guide

Structured according to **Capstone Explanation Guideline.pdf (Model Building Projects)** and **Project Live Evaluation.pdf**.

---

## Part 1: 13-Point Project Explanation

1. **Domain Introduction (3 lines)**
   Aerial surveillance and airspace monitoring sit at the intersection of Computer Vision, aviation safety, and wildlife conservation. Differentiating small flying birds from unauthorized drones in real time prevents airport bird-strikes, wind-turbine collisions, and security breaches in restricted airspace. Deep learning classification and anchor-free object detection (YOLOv8) automate this visual discrimination at high speed and scale.

2. **Problem Statement (1 line)**
   Build and deploy an end-to-end deep learning system that classifies aerial images as **Bird** or **Drone** and localizes multiple objects with bounding boxes using **YOLOv8** in an interactive **Streamlit** web application.

3. **Data Cleaning & Preprocessing**
   We audited all **3,319** classification images and **3,400** YOLOv8 detection images + `.txt` labels using `PIL.Image.verify()` and coordinate bounds validation (`0` corrupt images, `0` missing/orphan labels, `0` malformed coordinates). Classification images were resized to `224×224` and pixel values normalized to `[0, 1]`, with in-memory `uint8` dataset caching for fast CPU epochs.

4. **Exploratory Data Analysis (Univariate, Bivariate, Multivariate)**
   Univariate analysis confirmed all classification images are `416×416` RGB with mild train class imbalance (`1,414` bird vs `1,248` drone; ratio `1.133`), while YOLOv8 labels contain `4,859` bounding boxes (up to `27` objects/image, plus `81` negative background images). Bivariate/multivariate analysis revealed drone images have higher median brightness (`0.6253` vs `0.4655`) and blue-channel intensity (`0.6635` vs `0.4429`) due to open-sky backgrounds, whereas birds occupy much smaller bounding boxes (`0.0535` vs `0.3007` median normalized area).

5. **Feature Engineering (Data Augmentation & Multi-Scale Pyramids)**
   To prevent models from overfitting to sky brightness or object pose, we engineered a 6-step training augmentation pipeline: horizontal flip, random rotation (`±10%`), random zoom (`±15%`), brightness (`±15%`), contrast (`±10%`), and random cropping (`264×264 -> 224×224`). For YOLOv8, multi-scale `PAN-FPN` feature pyramids (`P3/P4/P5`) preserve small-object details for distant birds alongside large-drone silhouettes.

6. **Statistical Significance Tests**
   - **Chi-Square Goodness-of-Fit** on train class counts (`χ² = 10.3516, p = 0.00129`) confirmed statistically significant class imbalance, justifying balanced class weighting.
   - **Mann-Whitney U Tests** confirmed significant Bird vs. Drone differences in brightness (`p = 1.20e-116`), blue-channel mean (`p = 2.46e-106`), and YOLO box area (`p = 2.67e-177`).
   - **Exact McNemar's Test** comparing `CustomCNN` vs. `ResNet50` on the `215` test images (`n01=3, n10=35, p = 6.68e-08`) proved Transfer Learning's accuracy gain is statistically significant.

7. **Class Imbalance Technique**
   We computed inverse-frequency balanced class weights via `sklearn.utils.class_weight.compute_class_weight('balanced')` (`bird: 0.9413`, `drone: 1.0665`) and evaluated models using Macro F1, Recall, Precision, and ROC-AUC rather than accuracy alone.

8. **Base Model — Custom CNN (Why Chosen)**
   We built a 4-block `CustomCNN` (`Conv2D [16, 32, 64, 128] → BatchNorm → ReLU → MaxPool → Dropout → GlobalAveragePooling2D → Dense(128) → Sigmoid`) from scratch as an interpretable baseline (`1.42 MB`, `5.26 ms/img` CPU latency) to quantify how much ImageNet transfer learning improves aerial generalization.

9. **Models Used & Hyperparameter Tuning**
   We trained and compared **Custom CNN** (`83.72%` test accuracy), **MobileNetV2** (`98.60%`), **EfficientNetB0** (`98.14%`), and **ResNet50** (`98.60%`) using two-stage transfer learning (frozen head at `lr=5e-4`, followed by top-25% backbone fine-tuning with frozen BatchNorm at `lr=5e-5`), plus `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`. For object detection, we trained **YOLOv8n** (`416×416`, `freeze=10` backbone, `AdamW`, `patience=4`) and tuned confidence (`0.25`) and IoU NMS (`0.45`) thresholds.

10. **Model Evaluation Metrics (Why Chosen)**
    Classification was evaluated with **Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix** because airspace security requires minimizing missed drones (high Recall) without false bird alarms (high Precision). Object detection was evaluated with **mAP@0.50 (`0.8198`)** and **mAP@0.50:0.95 (`0.5246`)** to measure both class correctness and bounding-box localization tightness across IoU thresholds.

11. **Final Model Selection**
    - **Best Accuracy Classifier:** `ResNet50` (`98.60%` test accuracy, `0.9858` Macro F1, `0.9995` ROC-AUC) was saved as `models/best_classifier.keras` (`91.55 MB`), while **MobileNetV2** matched `98.60%` accuracy at **4.7× lower CPU latency** (`6.84 ms/img` vs `31.99 ms/img`) and **3.9× smaller size** (`23.72 MB` vs `91.55 MB`)—ideal for edge deployment.
    - **Object Detector:** `YOLOv8n` achieved **0.8198 mAP@0.50** (`0.8767` Drone AP@50, `0.7628` Bird AP@50) at **20.23 ms/img** (~49 FPS on CPU).

12. **Conclusion & Key Findings**
    Transfer learning improved classification test accuracy by **+14.88 percentage points** over the custom CNN (`98.60%` vs `83.72%`) with only `3/215` errors. YOLOv8n successfully localized multi-object scenes (`20.23 ms/img`), with Drone recall (`89.85%`) exceeding Bird recall (`66.10%`) primarily because birds frequently appear as tiny, distant flock instances.

13. **Business Suggestions / Solutions**
    - **Airport Bird-Strike & Defense Perimeters:** Deploy `YOLOv8n` (`20.2 ms/img`) on runway/perimeter cameras for multi-target tracking and `MobileNetV2` (`6.84 ms/img`) on cropped ROIs as a high-precision secondary verifier (`98.6%` accuracy).
    - **Wind Farms:** Trigger automated turbine curtailment when Bird detections cluster near rotor zones, while logging Drone intrusions for security alerts.
    - **Continuous Improvement:** Use active learning on low-confidence Bird detections (`conf 0.25–0.45`) and optionally run higher-resolution `640×640` YOLOv8s training on GPU to boost small-bird recall.

---

## Part 2: Mock Interview Questions & Answers (Evaluation Prep)

### Q1. Why did Transfer Learning (ResNet50 / MobileNetV2 at 98.60%) outperform your Custom CNN (83.72%) by ~15%?
**Answer:** With 2,662 training images, a CNN trained from scratch must learn low-level edge, texture, and shape filters from limited aerial backgrounds, making it sensitive to sky brightness variations (which we observed statistically in EDA). Pretrained ImageNet backbones already encode rich hierarchical edge/wing/mechanical-frame representations; freezing the base (`lr=5e-4`) and fine-tuning only the top 25% layers with frozen BatchNorm (`lr=5e-5`) adapts those representations cleanly without catastrophic forgetting.

### Q2. Why did you keep BatchNormalization layers frozen when fine-tuning MobileNetV2, EfficientNetB0, and ResNet50?
**Answer:** During fine-tuning on a relatively small dataset (`batch_size=32`), unfreezing `BatchNormalization` updates its ImageNet running mean/variance statistics and introduces noisy batch-level shifts that destabilize pretrained convolutional weights. Keeping `BatchNormalization.trainable = False` while unfreezing top `Conv2D` layers preserves feature stability.

### Q3. How does YOLOv8 differ from older anchor-based YOLO versions, and why is it effective for Bird vs. Drone detection?
**Answer:** YOLOv8 replaces YOLOv5's `C3` block with `C2f` (richer gradient flow), uses a **PAN-FPN** neck (`P3/P4/P5`) for multi-scale fusion, and introduces a **decoupled anchor-free head** that predicts box edge distances `(l, t, r, b)` directly using **Distribution Focal Loss (DFL)** + **CIoU Loss** + **BCE** with **TaskAlignedAssigner**. Anchor-free prediction removes manual anchor-box tuning across extreme aspect ratios (wide wingspans vs. compact quadcopters), while `P3` (`stride 8`) helps detect small aerial targets.

### Q4. Why is YOLOv8 Drone AP@50 (`0.8767`) higher than Bird AP@50 (`0.7628`) on your test set?
**Answer:** Our EDA Mann-Whitney U test showed that Drones have a much larger median normalized bounding-box area (`0.3007`) than Birds (`0.0535`, `p = 2.67e-177`). Birds often appear as tiny, distant targets in flocks (up to 27 boxes per image), where `416×416` resolution limits pixel detail—raising Bird precision (`0.8803`) while lowering recall (`0.6610`). Increasing `imgsz` to `640` or using `YOLOv8s` on GPU would improve small-bird recall.

### Q5. ResNet50 and MobileNetV2 both scored 98.60% test accuracy—which one would you deploy on an edge drone-detection camera, and why?
**Answer:** While `ResNet50` won the overall benchmark by `0.0014` ROC-AUC (`0.9995` vs `0.9981`), **`MobileNetV2` is superior for edge/CPU deployment** because it delivers the exact same `98.60%` accuracy and `0.9858` Macro F1 while being **4.7× faster on CPU** (`6.84 ms` vs `31.99 ms` per image) and **3.9× smaller** (`23.72 MB` vs `91.55 MB`) thanks to depthwise-separable convolutions and inverted residuals.

### Q6. Why did you use `[0, 1]` normalization in preprocessing while still using ResNet50, MobileNetV2, and EfficientNetB0 which expect different input scales?
**Answer:** Standardizing the preprocessing pipeline to `[0, 1]` float32 `(224, 224, 3)` tensors keeps dataset loading, data augmentation (`RandomBrightness(value_range=(0, 1))`), and Streamlit inference uniform across all models. Inside each model's input stem, we embedded serializable scaling layers (`Rescaling(2.0, offset=-1.0)` for MobileNetV2, `Rescaling(255.0)` for EfficientNetB0, and `ResNet50Preprocess` for ResNet50) so every backbone receives its exact pretrained numerical distribution.
