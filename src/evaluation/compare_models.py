"""Compare trained classification models, run McNemar test, and select winner."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest

sns.set_theme(style="whitegrid", context="notebook")


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact two-sided McNemar binomial test comparing two classifiers on test predictions."""
    a_right_b_wrong = int(np.sum((pred_a == y_true) & (pred_b != y_true)))
    a_wrong_b_right = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    discordant = a_right_b_wrong + a_wrong_b_right
    if discordant == 0:
        return {"n01": a_right_b_wrong, "n10": a_wrong_b_right, "p_value": 1.0}
    res = binomtest(min(a_right_b_wrong, a_wrong_b_right), discordant, p=0.5, alternative="two-sided")
    return {
        "n01": a_right_b_wrong,
        "n10": a_wrong_b_right,
        "p_value": float(res.pvalue),
    }


def _plot_roc_comparison(eval_results: List[Dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for res in eval_results:
        fpr = res["roc_curve"]["fpr"]
        tpr = res["roc_curve"]["tpr"]
        ax.plot(
            fpr,
            tpr,
            linewidth=2.0,
            label=f"{res['model_key']} (AUC = {res['test_roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Random (AUC = 0.50)")
    ax.set_title("ROC Curve Comparison on Held-Out Test Set")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_comparison(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    melted = df.melt(
        id_vars=["model_key"],
        value_vars=["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"],
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].map(
        {
            "test_accuracy": "Accuracy",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1-Score",
            "test_roc_auc": "ROC-AUC",
        }
    )
    sns.barplot(data=melted, x="metric", y="score", hue="model_key", ax=axes[0])
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_title("Classification Performance Comparison (Test Set)")
    axes[0].set_ylabel("Score")
    axes[0].set_xlabel("")
    axes[0].legend(title="Model", loc="lower right")

    sns.barplot(data=df, x="model_key", y="training_time_sec", color="#2E86AB", ax=axes[1])
    axes[1].set_title("Training Time Comparison (CPU Seconds)")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xlabel("Model")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1fs", padding=2, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without extra deps."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_and_select_best(
    eval_results: List[Dict[str, Any]], cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Compare all evaluated classifiers, save report, and copy winner to best_classifier.keras."""
    models_dir = Path(cfg["paths"]["outputs"]["models_dir"])
    reports_dir = Path(cfg["paths"]["outputs"]["reports_dir"])
    figures_dir = Path(cfg["paths"]["outputs"]["figures_dir"])

    rows = [
        {
            "model_key": r["model_key"],
            "test_accuracy": r["test_accuracy"],
            "test_precision": r["test_precision"],
            "test_recall": r["test_recall"],
            "test_f1": r["test_f1"],
            "test_macro_f1": r["test_macro_f1"],
            "test_roc_auc": r["test_roc_auc"],
            "training_time_sec": r["training_time_sec"],
            "epochs_completed": r["epochs_completed"],
            "inference_ms_per_image": r["inference_ms_per_image"],
            "model_size_mb": r["model_size_mb"],
        }
        for r in eval_results
    ]
    df = pd.DataFrame(rows).sort_values(
        by=["test_macro_f1", "test_accuracy", "test_roc_auc"], ascending=False
    )
    df.to_csv(reports_dir / "model_comparison.csv", index=False)

    _plot_roc_comparison(eval_results, figures_dir / "roc_curves_comparison.png")
    _plot_metric_comparison(df, figures_dir / "model_comparison.png")

    best_row = df.iloc[0].to_dict()
    best_key = best_row["model_key"]
    best_src = models_dir / f"{best_key}.keras"
    best_dst = models_dir / "best_classifier.keras"
    shutil.copy2(best_src, best_dst)

    # Statistical comparison between custom_cnn and best model (if distinct)
    mcnemar_info = None
    by_key = {r["model_key"]: r for r in eval_results}
    if "custom_cnn" in by_key and best_key != "custom_cnn":
        y_true = np.array(by_key[best_key]["y_true"])
        mcnemar_info = {
            "model_a": "custom_cnn",
            "model_b": best_key,
            **_mcnemar_test(
                y_true,
                np.array(by_key["custom_cnn"]["y_pred"]),
                np.array(by_key[best_key]["y_pred"]),
            ),
        }

    best_info = {
        "best_model_key": best_key,
        "best_model_path": "models/best_classifier.keras",
        "classes": cfg["project"]["classes"],
        "metrics": best_row,
        "mcnemar_vs_custom_cnn": mcnemar_info,
    }
    (models_dir / "best_classifier_info.json").write_text(
        json.dumps(best_info, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Classification Model Comparison Report",
        "",
        "## Test Set Performance Summary",
        "",
        _df_to_markdown(df),
        "",
        f"## Selected Best Model: `{best_key}`",
        f"- **Test Accuracy:** {best_row['test_accuracy']:.4f}",
        f"- **Test Macro F1:** {best_row['test_macro_f1']:.4f}",
        f"- **Test ROC-AUC:** {best_row['test_roc_auc']:.4f}",
        f"- **Training Time:** {best_row['training_time_sec']:.2f}s",
        f"- **CPU Inference Latency:** {best_row['inference_ms_per_image']:.2f} ms/image",
        f"- **Saved Artifact:** `{best_dst}`",
    ]
    if mcnemar_info is not None:
        md_lines.extend(
            [
                "",
                "## McNemar's Statistical Significance Test (Custom CNN vs Best Transfer Model)",
                f"- `custom_cnn` right & `{best_key}` wrong: {mcnemar_info['n01']}",
                f"- `custom_cnn` wrong & `{best_key}` right: {mcnemar_info['n10']}",
                f"- Two-sided exact p-value: `{mcnemar_info['p_value']:.6f}`",
            ]
        )

    (reports_dir / "model_comparison_report.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    return best_info
