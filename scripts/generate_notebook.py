"""Generate a structured, executable Jupyter notebook covering the complete workflow."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Aerial Object Classification & YOLOv8 Detection (Bird vs. Drone)\n\n"
            "Complete reproducible workflow covering:\n"
            "1. Dataset Integrity Audit & Statistical Exploratory Data Analysis (EDA)\n"
            "2. Preprocessing (`224x224`, `[0, 1]` normalization) & Data Augmentation\n"
            "3. Classification Models: Custom CNN + Transfer Learning (`MobileNetV2`, `EfficientNetB0`, `ResNet50`)\n"
            "4. Evaluation, Baselines, McNemar Statistical Test & Model Comparison\n"
            "5. Object Detection with YOLOv8n (`416x416`, `freeze=10` backbone) — Validation, Test & Predictions"
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "import pandas as pd\n"
            "from IPython.display import Image as IPyImage, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import load_config\n"
            "cfg = load_config()\n"
            "reports_dir = Path(cfg['paths']['outputs']['reports_dir'])\n"
            "figures_dir = Path(cfg['paths']['outputs']['figures_dir'])\n"
            "print('Project:', cfg['project']['name'])\n"
            "print('Reports dir:', reports_dir)"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Dataset Audit & Statistical EDA\n"
            "Audits `3,319` classification images and `3,400` YOLOv8 detection images + `4,859` bounding boxes, "
            "and runs Chi-Square & Mann-Whitney U hypothesis tests (`scripts/run_eda.py`)."
        ),
        nbf.v4.new_code_cell(
            "eda_summary = json.loads((reports_dir / 'eda_summary.json').read_text(encoding='utf-8'))\n"
            "print('Classification Audit:', json.dumps(eda_summary['classification_audit'], indent=2))\n"
            "print('Detection Audit:', json.dumps(eda_summary['detection_audit'], indent=2))\n"
            "print('Statistical Tests:', json.dumps(eda_summary['statistical_tests'], indent=2))"
        ),
        nbf.v4.new_code_cell(
            "for fname in [\n"
            "    'eda_class_distribution.png',\n"
            "    'eda_sample_images.png',\n"
            "    'eda_image_properties.png',\n"
            "    'eda_yolo_distribution.png',\n"
            "    'eda_yolo_samples.png',\n"
            "]:\n"
            "    print(f'=== {fname} ===')\n"
            "    display(IPyImage(filename=str(figures_dir / fname), width=850))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Preprocessing & Data Augmentation Pipeline\n"
            "Images are resized to `224x224`, normalized to `[0, 1]`, balanced with class weights, and augmented "
            "with horizontal flip, rotation, zoom, brightness, contrast, and random cropping (`src/data/preprocessing.py`)."
        ),
        nbf.v4.new_code_cell(
            "display(IPyImage(filename=str(figures_dir / 'augmentation_preview.png'), width=850))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Classification Models, Evaluation & Comparison\n"
            "Compares `CustomCNN` (baseline) against fine-tuned `MobileNetV2`, `EfficientNetB0`, and `ResNet50` "
            "on the held-out `215`-image test set (`scripts/run_classification.py`)."
        ),
        nbf.v4.new_code_cell(
            "comp_df = pd.read_csv(reports_dir / 'model_comparison.csv')\n"
            "display(comp_df)\n\n"
            "best_info = json.loads((Path(cfg['paths']['outputs']['models_dir']) / 'best_classifier_info.json').read_text(encoding='utf-8'))\n"
            "print('Best Model & McNemar Test vs Custom CNN:')\n"
            "print(json.dumps(best_info, indent=2))"
        ),
        nbf.v4.new_code_cell(
            "for fname in [\n"
            "    'model_comparison.png',\n"
            "    'roc_curves_comparison.png',\n"
            "    'resnet50_confusion_matrix.png',\n"
            "    'mobilenetv2_training_curves.png',\n"
            "]:\n"
            "    print(f'=== {fname} ===')\n"
            "    display(IPyImage(filename=str(figures_dir / fname), width=820))"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Object Detection with YOLOv8n (`416x416`)\n"
            "Evaluates `models/yolov8_best.pt` on Validation (`448` images) and Held-Out Test (`224` images) splits (`scripts/run_yolo.py`)."
        ),
        nbf.v4.new_code_cell(
            "yolo_metrics = json.loads((reports_dir / 'yolo_metrics.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps(yolo_metrics, indent=2))"
        ),
        nbf.v4.new_code_cell(
            "for fname in [\n"
            "    'yolo_training_results.png',\n"
            "    'yolo_test_confusion_matrix_norm.png',\n"
            "    'yolo_test_predictions.png',\n"
            "]:\n"
            "    print(f'=== {fname} ===')\n"
            "    display(IPyImage(filename=str(figures_dir / fname), width=820))"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Re-Running Training From Scratch\n"
            "To re-train all models from raw datasets:\n"
            "```bash\n"
            "python scripts/run_eda.py\n"
            "python scripts/run_classification.py\n"
            "python scripts/run_yolo.py\n"
            "streamlit run app.py\n"
            "```"
        ),
    ]
    nb["cells"] = cells
    return nb


def main() -> None:
    out_dir = PROJECT_ROOT / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "Aerial_Object_Classification_and_YOLOv8.ipynb"
    nb = build_notebook()
    with out_path.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    print(f"Generated notebook: {out_path}")


if __name__ == "__main__":
    main()
