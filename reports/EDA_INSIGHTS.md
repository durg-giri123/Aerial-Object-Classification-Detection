# Exploratory Data Analysis (EDA) & Statistical Insights

Detailed findings from [scripts/run_eda.py](file:///C:/Users/DURGESH/OneDrive%20-%20galgotiasuniversity.edu.in/Desktop/Aerial%20Object%20Classification%20-%20Detection/scripts/run_eda.py) and [reports/eda_summary.json](file:///C:/Users/DURGESH/OneDrive%20-%20galgotiasuniversity.edu.in/Desktop/Aerial%20Object%20Classification%20-%20Detection/reports/eda_summary.json).

---

## 1. Dataset Integrity & Quality Audit

| Dataset | Split | Images | Labels / Classes | Corrupt / Missing | Notes |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Classification** | Train | 2,662 | Bird: 1,414 \| Drone: 1,248 | 0 | Imbalance ratio `1.133` |
| **Classification** | Valid | 442 | Bird: 217 \| Drone: 225 | 0 | Imbalance ratio `1.037` |
| **Classification** | Test | 215 | Bird: 121 \| Drone: 94 | 0 | Majority baseline = `56.28%` |
| **YOLOv8 Detection** | Train | 2,728 | 3,923 boxes (2,566 Bird, 1,357 Drone) | 0 | 66 negative background images |
| **YOLOv8 Detection** | Valid | 448 | 663 boxes (414 Bird, 249 Drone) | 0 | 6 negative background images |
| **YOLOv8 Detection** | Test | 224 | 273 boxes (177 Bird, 96 Drone) | 0 | 9 negative background images |

- **Zero corrupt images or malformed annotations:** Every `.jpg` passed `PIL.Image.verify()`, every detection image had a matching `.txt` label file, and all `4,859` bounding boxes fell strictly within normalized `[0, 1]` bounds.
- **Background-only negative frames (`81` total):** Retaining empty-label images (`66` train, `6` valid, `9` test) teaches YOLOv8 to suppress false-positive detections on empty sky, water, and tree backgrounds.

---

## 2. Univariate Analysis

1. **Uniform Image Geometry (`416×416` RGB):** All `3,319` classification images are standardized at `416×416` pixels (`median_width = 416`, `median_height = 416`), meaning resizing to `224×224` introduces zero aspect-ratio distortion.
2. **Class Balance:** In the classification train split (`1,414` Bird vs. `1,248` Drone), a Chi-Square goodness-of-fit test ($\chi^2 = 10.3516, p = 0.00129$) confirmed mild but statistically significant imbalance—addressed via balanced class weights (`bird: 0.9413`, `drone: 1.0665`).
3. **Objects per Detection Image:** While most detection frames contain `1` target, bird flocks produce up to `22` objects/image in train (`avg = 1.438`) and `27` objects/image in validation (`avg = 1.480`), requiring multi-object NMS (`iou=0.45`) and high-resolution feature maps (`P3` stride 8).

---

## 3. Bivariate & Multivariate Analysis

1. **Brightness & Sky-Background Bias:**
   - **Mann-Whitney U (Brightness):** Drone images are significantly brighter (median `0.6253` vs. `0.4655` for Birds, $U = 739945.5, p = 1.20 \times 10^{-116}$).
   - **Mann-Whitney U (Blue Channel Mean):** Drone images show higher blue intensity (median `0.6635` vs. `0.4429`, $U = 769059.0, p = 2.46 \times 10^{-106}$), reflecting open-sky drone flights versus birds photographed against foliage, water, and ground clutter.
   - **Modeling Implication:** Without brightness/contrast/crop augmentation, a naive CNN can shortcut on sky brightness rather than object shape. This directly motivated adding `RandomBrightness(±0.15)`, `RandomContrast(±0.10)`, and `RandomCrop` to `src/data/preprocessing.py`.
2. **Bounding-Box Scale Asymmetry (`Bird` vs. `Drone`):**
   - **Mann-Whitney U (Normalized Box Area):** Drones occupy nearly **5.6× larger median image area** (`0.30071`) than Birds (`0.05349`, $U = 1362226.5, p = 2.67 \times 10^{-177}$).
   - **Modeling Implication:** Explains why `YOLOv8n` achieved higher test recall on Drones (`0.8985`) than Birds (`0.6610`)—distant birds in multi-object flocks fall near the resolution limit of `416×416` input grids.
3. **Spatial Center Density:** Object center KDE (`eda_yolo_distribution.png`) shows strong central clustering around `(0.5, 0.5)` with spread across `(0.15–0.85)`, validating random horizontal flipping and mosaic/translation augmentations.
