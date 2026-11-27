"""Exploratory Data Analysis (EDA), statistical tests, and visualization."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw
from scipy import stats

from src.data.audit import audit_classification_dataset, audit_detection_dataset

sns.set_theme(style="whitegrid", context="notebook")


def _plot_classification_distribution(cls_df: pd.DataFrame, out_path: Path) -> None:
    counts = (
        cls_df.groupby(["split", "class"]).size().reset_index(name="count")
    )
    split_order = ["train", "valid", "test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.barplot(
        data=counts,
        x="split",
        y="count",
        hue="class",
        order=split_order,
        palette=["#2E86AB", "#F18F01"],
        ax=axes[0],
    )
    axes[0].set_title("Classification Dataset: Images per Split & Class")
    axes[0].set_xlabel("Dataset Split")
    axes[0].set_ylabel("Image Count")
    for container in axes[0].containers:
        axes[0].bar_label(container, padding=2, fontsize=9)

    totals = cls_df["class"].value_counts().reset_index()
    totals.columns = ["class", "count"]
    axes[1].pie(
        totals["count"],
        labels=[f"{c.title()} ({n})" for c, n in zip(totals["class"], totals["count"])],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#2E86AB", "#F18F01"],
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    axes[1].set_title("Overall Classification Class Share (3,319 Images)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_classification_samples(
    cls_df: pd.DataFrame, out_path: Path, seed: int = 42
) -> None:
    rng = random.Random(seed)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2))
    train_df = cls_df[cls_df["split"] == "train"]

    for row_idx, cls_name in enumerate(["bird", "drone"]):
        candidates = train_df[train_df["class"] == cls_name]["path"].tolist()
        chosen = rng.sample(candidates, min(5, len(candidates)))
        for col_idx, img_path in enumerate(chosen):
            ax = axes[row_idx, col_idx]
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB"))
                ax.set_title(f"{cls_name.title()} ({im.size[0]}x{im.size[1]})", fontsize=9)
            ax.axis("off")

    fig.suptitle("Sample Training Images: Bird vs Drone", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_image_properties(cls_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.histplot(
        data=cls_df,
        x="brightness",
        hue="class",
        kde=True,
        stat="density",
        common_norm=False,
        palette=["#2E86AB", "#F18F01"],
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Univariate: Image Brightness Distribution")

    sns.histplot(
        data=cls_df,
        x="contrast",
        hue="class",
        kde=True,
        stat="density",
        common_norm=False,
        palette=["#2E86AB", "#F18F01"],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Univariate: Image Contrast (Pixel Std) Distribution")

    sns.scatterplot(
        data=cls_df.sample(min(1200, len(cls_df)), random_state=42),
        x="width",
        y="height",
        hue="class",
        alpha=0.55,
        palette=["#2E86AB", "#F18F01"],
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Bivariate: Raw Image Width vs Height")

    rgb_melt = cls_df.melt(
        id_vars=["class"],
        value_vars=["r_mean", "g_mean", "b_mean"],
        var_name="channel",
        value_name="intensity",
    )
    rgb_melt["channel"] = rgb_melt["channel"].map(
        {"r_mean": "Red", "g_mean": "Green", "b_mean": "Blue"}
    )
    sns.boxplot(
        data=rgb_melt,
        x="channel",
        y="intensity",
        hue="class",
        palette=["#2E86AB", "#F18F01"],
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Multivariate: RGB Channel Mean Intensity by Class")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_detection_eda(box_df: pd.DataFrame, out_path: Path) -> None:
    id_to_name = {0: "Bird", 1: "Drone"}
    df = box_df.copy()
    df["class_name"] = df["class_id"].map(lambda x: id_to_name.get(x, f"cls_{x}"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    box_counts = df.groupby(["split", "class_name"]).size().reset_index(name="boxes")
    sns.barplot(
        data=box_counts,
        x="split",
        y="boxes",
        hue="class_name",
        order=["train", "valid", "test"],
        palette=["#2E86AB", "#F18F01"],
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("YOLOv8 Dataset: Bounding Boxes per Split & Class")
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, padding=2, fontsize=8)

    sns.histplot(
        data=df,
        x="area",
        hue="class_name",
        bins=40,
        log_scale=(True, False),
        palette=["#2E86AB", "#F18F01"],
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Bounding Box Normalized Area Distribution (Log-X)")

    sns.kdeplot(
        data=df.sample(min(2000, len(df)), random_state=42),
        x="x_center",
        y="y_center",
        fill=True,
        cmap="mako",
        ax=axes[1, 0],
    )
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(1, 0)
    axes[1, 0].set_title("Spatial Distribution of Object Centers (Normalized)")

    per_img = df.groupby(["split", "stem"]).size().reset_index(name="obj_count")
    sns.countplot(
        data=per_img,
        x="obj_count",
        color="#2E86AB",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Objects per Image Distribution")
    axes[1, 1].set_xlabel("Annotated Bounding Boxes in Image")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_detection_samples(
    box_df: pd.DataFrame, out_path: Path, seed: int = 42
) -> None:
    rng = random.Random(seed)
    train_df = box_df[box_df["split"] == "train"]
    stems = train_df["stem"].unique().tolist()
    chosen_stems = rng.sample(stems, min(8, len(stems)))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    colors = {0: "#00B4D8", 1: "#FF6B35"}
    names = {0: "Bird", 1: "Drone"}

    for ax, stem in zip(axes.flat, chosen_stems):
        sub = train_df[train_df["stem"] == stem]
        img_path = sub["image_path"].iloc[0]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            draw = ImageDraw.Draw(rgb)
            w, h = rgb.size
            for _, row in sub.iterrows():
                xc, yc, bw, bh = row["x_center"], row["y_center"], row["width"], row["height"]
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                cid = int(row["class_id"])
                color = colors.get(cid, "#FFFFFF")
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw.text((max(2, x1 + 2), max(2, y1 + 2)), names.get(cid, str(cid)), fill=color)
            ax.imshow(rgb)
        ax.set_title(f"{len(sub)} obj(s)", fontsize=9)
        ax.axis("off")

    fig.suptitle("YOLOv8 Ground-Truth Bounding Box Samples (Train)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _compute_statistical_tests(
    cls_df: pd.DataFrame, box_df: pd.DataFrame
) -> Dict[str, Any]:
    """Run hypothesis tests for class balance and Bird vs Drone visual properties."""
    train_counts = cls_df[cls_df["split"] == "train"]["class"].value_counts()
    chi2_stat, chi2_p = stats.chisquare(
        [int(train_counts.get("bird", 0)), int(train_counts.get("drone", 0))]
    )

    birds = cls_df[cls_df["class"] == "bird"]
    drones = cls_df[cls_df["class"] == "drone"]

    bright_u, bright_p = stats.mannwhitneyu(
        birds["brightness"], drones["brightness"], alternative="two-sided"
    )
    blue_u, blue_p = stats.mannwhitneyu(
        birds["b_mean"], drones["b_mean"], alternative="two-sided"
    )

    bird_boxes = box_df[box_df["class_id"] == 0]["area"]
    drone_boxes = box_df[box_df["class_id"] == 1]["area"]
    area_u, area_p = stats.mannwhitneyu(
        bird_boxes, drone_boxes, alternative="two-sided"
    )

    return {
        "train_class_balance_chisquare": {
            "statistic": round(float(chi2_stat), 4),
            "p_value": float(chi2_p),
            "interpretation": (
                "Significant class imbalance in train split (use class weights)."
                if chi2_p < 0.05
                else "No statistically significant class imbalance."
            ),
        },
        "brightness_mannwhitney_u": {
            "statistic": round(float(bright_u), 2),
            "p_value": float(bright_p),
            "bird_median": round(float(birds["brightness"].median()), 4),
            "drone_median": round(float(drones["brightness"].median()), 4),
        },
        "blue_channel_mannwhitney_u": {
            "statistic": round(float(blue_u), 2),
            "p_value": float(blue_p),
            "bird_median": round(float(birds["b_mean"].median()), 4),
            "drone_median": round(float(drones["b_mean"].median()), 4),
        },
        "yolo_bbox_area_mannwhitney_u": {
            "statistic": round(float(area_u), 2),
            "p_value": float(area_p),
            "bird_median_area": round(float(bird_boxes.median()), 5),
            "drone_median_area": round(float(drone_boxes.median()), 5),
        },
    }


def run_eda(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run full audit, statistical EDA, and save visualizations + JSON summary."""
    figures_dir = Path(cfg["paths"]["outputs"]["figures_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cls_audit = audit_classification_dataset(cfg)
    det_audit = audit_detection_dataset(cfg)

    cls_df = pd.DataFrame(cls_audit["records"])
    box_df = pd.DataFrame(det_audit["box_records"])
    seed = int(cfg["project"]["seed"])

    _plot_classification_distribution(cls_df, figures_dir / "eda_class_distribution.png")
    _plot_classification_samples(cls_df, figures_dir / "eda_sample_images.png", seed=seed)
    _plot_image_properties(cls_df, figures_dir / "eda_image_properties.png")
    _plot_detection_eda(box_df, figures_dir / "eda_yolo_distribution.png")
    _plot_detection_samples(box_df, figures_dir / "eda_yolo_samples.png", seed=seed)

    stat_tests = _compute_statistical_tests(cls_df, box_df)

    summary = {
        "classification_audit": {
            "splits": cls_audit["splits"],
            "total_images": cls_audit["total_images"],
            "corrupt_files": cls_audit["corrupt_files"],
            "resolution_summary": {
                "min_width": int(cls_df["width"].min()),
                "max_width": int(cls_df["width"].max()),
                "median_width": int(cls_df["width"].median()),
                "min_height": int(cls_df["height"].min()),
                "max_height": int(cls_df["height"].max()),
                "median_height": int(cls_df["height"].median()),
            },
        },
        "detection_audit": {
            "splits": det_audit["splits"],
            "total_images": det_audit["total_images"],
            "total_boxes": det_audit["total_boxes"],
            "corrupt_images": det_audit["corrupt_images"],
            "label_issues_count": len(det_audit["label_issues"]),
            "label_issues_sample": det_audit["label_issues"][:10],
        },
        "statistical_tests": stat_tests,
    }

    summary_path = reports_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
