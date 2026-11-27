"""Generate a clean, text-only formal PDF project report with the Labmentix logo."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config


def _find_headless_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Neither msedge.exe nor chrome.exe found for PDF rendering.")


def _encode_logo_data_uri(logo_path: Path) -> str:
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_report_html(cfg: Dict, logo_uri: str) -> str:
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])

    eda = json.loads((reports_dir / "eda_summary.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(reports_dir / "model_comparison.csv")
    best_info = json.loads((models_dir / "best_classifier_info.json").read_text(encoding="utf-8"))
    yolo = json.loads((reports_dir / "yolo_metrics.json").read_text(encoding="utf-8"))

    cls_splits = eda["classification_audit"]["splits"]
    det_splits = eda["detection_audit"]["splits"]
    stats_info = eda["statistical_tests"]
    mcnemar = best_info["mcnemar_vs_custom_cnn"]
    y_val = yolo["val"]
    y_test = yolo["test"]

    cls_rows_html = "\n".join(
        f"""
        <tr>
          <td><strong>{row['model_key']}</strong></td>
          <td>{row['test_accuracy']:.4f}</td>
          <td>{row['test_precision']:.4f}</td>
          <td>{row['test_recall']:.4f}</td>
          <td>{row['test_f1']:.4f}</td>
          <td>{row['test_macro_f1']:.4f}</td>
          <td>{row['test_roc_auc']:.4f}</td>
          <td>{row['inference_ms_per_image']:.2f} ms</td>
          <td>{row['model_size_mb']:.2f} MB</td>
        </tr>
        """
        for _, row in comp_df.iterrows()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Aerial Object Classification &amp; Detection — Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 16mm 15mm 16mm;
  }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    color: #1f2937;
    font-size: 9.6pt;
    line-height: 1.45;
    margin: 0;
  }}
  .header-banner {{
    background: #0b092e;
    color: #ffffff;
    padding: 16px 20px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }}
  .header-text h1 {{
    margin: 0 0 4px 0;
    font-size: 16pt;
    font-weight: 700;
    color: #ffffff;
  }}
  .header-text p {{
    margin: 0;
    font-size: 9.2pt;
    color: #cbd5e1;
  }}
  .header-logo img {{
    height: 46px;
    width: auto;
    display: block;
  }}
  .meta-bar {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0b0b2e;
    padding: 8px 12px;
    font-size: 8.8pt;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  h2 {{
    font-size: 11.5pt;
    color: #0b0b2e;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 14px 0 7px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #1e3a8a;
    margin: 9px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 4px 0 7px 0;
    text-align: justify;
  }}
  ul {{
    margin: 4px 0 8px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 8.6pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 5px 7px;
    text-align: left;
  }}
  th {{
    background: #eef2ff;
    color: #0b0b2e;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.4pt;
  }}
  .callout {{
    background: #f8fafc;
    border-left: 3px solid #0284c7;
    padding: 7px 10px;
    margin: 6px 0 10px 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }}
  .page-break {{
    page-break-before: always;
  }}
</style>
</head>
<body>

  <div class="header-banner">
    <div class="header-text">
      <h1>Aerial Object Classification &amp; YOLOv8 Detection</h1>
      <p>Technical Project Report — Bird vs. Drone Deep Learning &amp; Computer Vision Pipeline</p>
    </div>
    <div class="header-logo">
      <img src="{logo_uri}" alt="Labmentix Logo" />
    </div>
  </div>

  <div class="meta-bar">
    <div><strong>Author:</strong> Durgesh</div>
    <div><strong>Domain:</strong> Aerial Surveillance, Wildlife Protection &amp; Airspace Security</div>
    <div><strong>Date:</strong> November 2026</div>
    <div><strong>GitHub:</strong> https://github.com/durg-giri123/Aerial-Object-Classification-Detection</div>
  </div>

  <h2>1. Executive Summary &amp; Problem Statement</h2>
  <p>
    Accurate differentiation between flying birds and unmanned aerial vehicles (drones) is critical for airport
    bird-strike prevention, wind-farm wildlife protection, environmental monitoring, and restricted-airspace defense.
    This project delivers a complete, modular end-to-end solution combining <strong>binary image classification</strong>
    (Custom CNN and fine-tuned Transfer Learning models) with <strong>real-time object detection using YOLOv8</strong>,
    deployed through an interactive <strong>Streamlit</strong> web application.
  </p>
  <div class="callout">
    <strong>Key Outcomes:</strong> Transfer learning achieved <strong>98.60% test accuracy</strong> and
    <strong>0.9995 ROC-AUC</strong> (<code>ResNet50</code>) alongside <strong>98.60% accuracy at 6.84 ms/image</strong>
    (<code>MobileNetV2</code>), beating the <code>CustomCNN</code> baseline (83.72%) by +14.88 percentage points
    (McNemar <em>p</em> = 6.68&times;10<sup>&minus;8</sup>). The <code>YOLOv8n</code> object detector achieved
    <strong>0.8198 mAP@0.50</strong> and <strong>0.5246 mAP@0.50:0.95</strong> on the held-out test set at
    <strong>20.23 ms/image</strong> on CPU (~49 FPS).
  </div>

  <h2>2. Dataset Audit, Cleaning &amp; Statistical Exploratory Data Analysis (EDA)</h2>
  <p>
    An automated audit (<code>src/data/audit.py</code>, <code>src/data/eda.py</code>) verified image readability using
    <code>PIL.Image.verify()</code>, inspected resolution consistency, and validated every YOLO bounding-box label
    across both provided datasets. Zero corrupt images, zero missing labels, and zero out-of-range coordinates were found.
  </p>

  <table>
    <thead>
      <tr>
        <th>Dataset</th>
        <th>Split</th>
        <th>Images</th>
        <th>Class / Box Breakdown</th>
        <th>Audit Status</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Classification (RGB .jpg, 416&times;416)</td>
        <td>Train / Valid / Test</td>
        <td>{cls_splits['train']['total']} / {cls_splits['valid']['total']} / {cls_splits['test']['total']} (3,319 total)</td>
        <td>Train: 1,414 Bird, 1,248 Drone | Valid: 217 Bird, 225 Drone | Test: 121 Bird, 94 Drone</td>
        <td>0 corrupt files</td>
      </tr>
      <tr>
        <td>Object Detection (YOLOv8 .txt)</td>
        <td>Train / Valid / Test</td>
        <td>{det_splits['train']['num_images']} / {det_splits['valid']['num_images']} / {det_splits['test']['num_images']} (3,400 total)</td>
        <td>4,859 boxes total (Train: 2,566 Bird, 1,357 Drone; Valid: 414 Bird, 249 Drone; Test: 177 Bird, 96 Drone)</td>
        <td>0 label errors; 81 background frames</td>
      </tr>
    </tbody>
  </table>

  <h3>Statistical &amp; Exploratory Findings</h3>
  <ul>
    <li><strong>Class Imbalance (Chi-Square Goodness-of-Fit):</strong> Train class counts (1,414 Bird vs. 1,248 Drone, ratio 1.133) showed statistically significant mild imbalance (&chi;&sup2; = {stats_info['train_class_balance_chisquare']['statistic']:.4f}, <em>p</em> = {stats_info['train_class_balance_chisquare']['p_value']:.5f}), addressed using balanced class weights (<code>bird: 0.9413</code>, <code>drone: 1.0665</code>).</li>
    <li><strong>Sky Brightness &amp; Color Bias (Mann-Whitney U):</strong> Drone images exhibit significantly higher median brightness ({stats_info['brightness_mannwhitney_u']['drone_median']} vs. {stats_info['brightness_mannwhitney_u']['bird_median']}, <em>p</em> = 1.20&times;10<sup>&minus;116</sup>) and blue-channel mean ({stats_info['blue_channel_mannwhitney_u']['drone_median']} vs. {stats_info['blue_channel_mannwhitney_u']['bird_median']}, <em>p</em> = 2.46&times;10<sup>&minus;106</sup>), demonstrating why brightness/contrast augmentation is essential to prevent background shortcut learning.</li>
    <li><strong>Object Scale Asymmetry (Mann-Whitney U):</strong> In YOLOv8 labels, Drones occupy 5.6&times; larger median normalized box area ({stats_info['yolo_bbox_area_mannwhitney_u']['drone_median_area']} vs. {stats_info['yolo_bbox_area_mannwhitney_u']['bird_median_area']}, <em>p</em> = 2.67&times;10<sup>&minus;177</sup>), while Bird scenes include distant flocks of up to 27 objects per image.</li>
  </ul>

  <h2>3. Data Preprocessing &amp; Augmentation Pipeline</h2>
  <p>
    Implemented in <code>src/data/preprocessing.py</code>, all classification inputs are resized to <strong>224&times;224</strong>
    and pixel intensities normalized to <strong>[0, 1]</strong>. Training images are cached as <code>uint8</code> tensors
    in memory to eliminate repeated disk decoding overhead, then passed through a 6-transform augmentation pipeline:
    horizontal flipping, random rotation (&plusmn;10%), random zoom (&plusmn;15%), brightness jitter (&plusmn;15%),
    contrast jitter (&plusmn;10%), and random cropping (<code>264&times;264 &rarr; 224&times;224</code>).
  </p>

  <h2>4. Classification Modeling, Evaluation &amp; Model Comparison</h2>
  <ul>
    <li><strong>Custom CNN Baseline:</strong> 4 convolutional blocks (<code>16, 32, 64, 128</code> filters with <code>Conv2D</code>, <code>BatchNormalization</code>, <code>ReLU</code>, <code>MaxPooling2D</code>, and <code>Dropout</code>), followed by <code>GlobalAveragePooling2D</code>, <code>Dense(128)</code>, and a <code>sigmoid</code> output layer.</li>
    <li><strong>Transfer Learning (MobileNetV2, EfficientNetB0, ResNet50):</strong> Two-stage training—Stage 1 trains the classification head with frozen ImageNet backbone (<code>lr = 5e-4</code>, 5 epochs); Stage 2 unfreezes the top 25% of backbone layers while keeping <code>BatchNormalization</code> frozen (<code>lr = 5e-5</code>, 5 epochs). All runs used <code>EarlyStopping</code>, <code>ModelCheckpoint</code>, and <code>ReduceLROnPlateau</code>.</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Accuracy</th>
        <th>Precision</th>
        <th>Recall</th>
        <th>F1-Score</th>
        <th>Macro F1</th>
        <th>ROC-AUC</th>
        <th>CPU Latency</th>
        <th>Artifact Size</th>
      </tr>
    </thead>
    <tbody>
      {cls_rows_html}
      <tr>
        <td><em>Majority Dummy Baseline</em></td>
        <td><em>0.5628</em></td>
        <td><em>0.0000</em></td>
        <td><em>0.0000</em></td>
        <td><em>0.0000</em></td>
        <td><em>0.3601</em></td>
        <td><em>0.5000</em></td>
        <td>&mdash;</td>
        <td>&mdash;</td>
      </tr>
    </tbody>
  </table>

  <p>
    <strong>Selection &amp; Optimization:</strong> <code>ResNet50</code> was selected as <code>models/best_classifier.keras</code>
    (highest ROC-AUC of 0.9995; only 3 errors on 215 test images), while <code>MobileNetV2</code> matched 98.60% accuracy
    at 4.7&times; lower CPU latency (6.84 ms/image) and 23.72 MB size. Stripping Adam optimizer state reduced
    <code>ResNet50</code> from 216.19 MB to <strong>91.55 MB</strong> with <code>0.0</code> prediction difference so all
    models fit cleanly under GitHub's 100 MB per-file limit. McNemar's test comparing <code>custom_cnn</code> vs.
    <code>resnet50</code> yielded <code>n01={mcnemar['n01']}</code>, <code>n10={mcnemar['n10']}</code>,
    <em>p</em> = {mcnemar['p_value']:.2e}.
  </p>

  <h2>5. Object Detection Implementation with YOLOv8</h2>
  <p>
    To localize multiple birds and drones within full aerial scenes, we implemented single-stage anchor-free detection
    using <strong>Ultralytics YOLOv8n</strong> (<code>129</code> layers, <code>3,011,238</code> parameters, <code>8.2 GFLOPs</code>
    at <code>416&times;416</code>) configured via <code>configs/yolo_data.yaml</code> and wrapped in <code>src/models/yolo_detector.py</code>.
  </p>

  <h3>Architectural &amp; Training Design</h3>
  <ul>
    <li><strong>Backbone (CSPDarknet with C2f &amp; SPPF, Layers 0&ndash;9):</strong> Uses <code>C2f</code> cross-stage partial blocks for denser gradient flow and <code>SPPF</code> (5&times;5 sequential max pooling) for multi-scale context. Frozen via <code>freeze=10</code> for CPU-efficient transfer learning.</li>
    <li><strong>Neck (PAN-FPN, Layers 10&ndash;21):</strong> Combines top-down semantic fusion with bottom-up spatial localization across feature maps <code>P3</code> (52&times;52, stride 8 for small targets), <code>P4</code> (26&times;26, stride 16), and <code>P5</code> (13&times;13, stride 32).</li>
    <li><strong>Decoupled Anchor-Free Head (Layer 22):</strong> Separates classification and regression branches and predicts box edge offsets <code>(l, t, r, b)</code> directly from grid centers, optimized with <code>TaskAlignedAssigner</code>, <strong>CIoU Loss</strong>, <strong>Distribution Focal Loss (DFL)</strong>, and <strong>BCE</strong> using <code>AdamW</code> (<code>cache="ram"</code>, 11 completed epochs).</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th>Evaluation Split</th>
        <th>Class Scope</th>
        <th>Precision</th>
        <th>Recall</th>
        <th>mAP@0.50 / AP50</th>
        <th>mAP@0.50:0.95</th>
        <th>CPU Inference</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Validation (448 images, 663 boxes)</td>
        <td>All Classes</td>
        <td>{y_val['precision']:.4f}</td>
        <td>{y_val['recall']:.4f}</td>
        <td>{y_val['mAP50']:.4f}</td>
        <td>{y_val['mAP50_95']:.4f}</td>
        <td>{y_val['speed_ms_per_image']['inference']:.2f} ms/img</td>
      </tr>
      <tr>
        <td>Held-Out Test (224 images, 273 boxes)</td>
        <td>All Classes</td>
        <td><strong>{y_test['precision']:.4f}</strong></td>
        <td><strong>{y_test['recall']:.4f}</strong></td>
        <td><strong>{y_test['mAP50']:.4f}</strong></td>
        <td><strong>{y_test['mAP50_95']:.4f}</strong></td>
        <td><strong>{y_test['speed_ms_per_image']['inference']:.2f} ms/img</strong></td>
      </tr>
      <tr>
        <td>Held-Out Test (Per-Class)</td>
        <td>Drone (96 boxes)</td>
        <td>{y_test['per_class']['Drone']['precision']:.4f}</td>
        <td>{y_test['per_class']['Drone']['recall']:.4f}</td>
        <td>{y_test['per_class']['Drone']['ap50']:.4f}</td>
        <td>{y_test['per_class']['Drone']['ap50_95']:.4f}</td>
        <td>&mdash;</td>
      </tr>
      <tr>
        <td>Held-Out Test (Per-Class)</td>
        <td>Bird (177 boxes)</td>
        <td>{y_test['per_class']['Bird']['precision']:.4f}</td>
        <td>{y_test['per_class']['Bird']['recall']:.4f}</td>
        <td>{y_test['per_class']['Bird']['ap50']:.4f}</td>
        <td>{y_test['per_class']['Bird']['ap50_95']:.4f}</td>
        <td>&mdash;</td>
      </tr>
    </tbody>
  </table>

  <h2>6. Deployment, Reproducibility &amp; Engineering Deliverables</h2>
  <ul>
    <li><strong>Interactive Streamlit Application (<code>app.py</code>):</strong> Supports image upload and bundled demo samples (<code>assets/samples/</code>), live Bird/Drone classification with model switching and confidence breakdown, YOLOv8 bounding-box visualization with adjustable confidence/IoU sliders, and benchmark reporting tabs. Verified live with HTTP <code>200</code>.</li>
    <li><strong>Modular Codebase &amp; Tests:</strong> Organized into <code>configs/</code>, <code>src/data/</code>, <code>src/models/</code>, <code>src/training/</code>, <code>src/evaluation/</code>, and CLI entrypoints in <code>scripts/</code>. Verified via <code>tests/test_pipeline.py</code> (all smoke tests passed) and an executed Jupyter notebook (<code>notebooks/Aerial_Object_Classification_and_YOLOv8.ipynb</code>).</li>
    <li><strong>Documentation &amp; GitHub Release:</strong> Complete repository pushed to GitHub (<code>main</code> branch, 121 tracked files) with <code>README.md</code>, <code>reports/EDA_INSIGHTS.md</code>, <code>docs/YOLOV8_DEEP_DIVE.md</code>, <code>docs/CAPSTONE_EXPLANATION.md</code>, <code>packages.txt</code>, <code>run_app.sh</code>, and <code>run_app.bat</code> ready for Streamlit Community Cloud.</li>
  </ul>

  <h2>7. Limitations, Business Recommendations &amp; Conclusion</h2>
  <ul>
    <li><strong>Limitations:</strong> All training ran on CPU (Intel Core i5-13420H), limiting YOLOv8n to <code>416&times;416</code> with <code>freeze=10</code>. Consequently, tiny distant bird flocks yield lower recall (<code>0.6610</code>) than larger drones (<code>0.8985</code>). Higher-resolution GPU training (<code>YOLOv8s</code> at <code>640&times;640</code>) is recommended as a next step.</li>
    <li><strong>Business Deployment Strategy:</strong> Run <code>YOLOv8n</code> (20.23 ms/image) on perimeter/runway feeds for multi-target localization and pair it with <code>MobileNetV2</code> (6.84 ms/image, 98.60% accuracy) on cropped detections as a low-latency secondary verifier for automated wildlife protection and drone intrusion alerts.</li>
  </ul>

</body>
</html>
"""


def main() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    logo_path = PROJECT_ROOT / "assets" / "labmentix_logo.png"
    if not logo_path.exists():
        raise FileNotFoundError(f"Logo not found: {logo_path}")

    html = build_report_html(cfg, _encode_logo_data_uri(logo_path))
    html_path = reports_dir / "_report_tmp.html"
    pdf_path = reports_dir / "Aerial_Object_Classification_Detection_Report.pdf"
    html_path.write_text(html, encoding="utf-8")

    browser = _find_headless_browser()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    html_path.unlink(missing_ok=True)
    print(f"Generated PDF report: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
