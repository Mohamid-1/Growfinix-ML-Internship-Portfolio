"""Plot generation (matplotlib, Agg backend) for evaluation artifacts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAVY = "#0F2740"
TEAL = "#0E7C86"
SLATE = "#64748B"
CORAL = "#C2410C"
GRID = "#E2E8F0"


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, labelsize=9)


def roc_plot(curves: dict[str, dict], path: Path, title: str = "ROC curve — test set") -> Path:
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
    colors = [TEAL, CORAL, NAVY]
    for i, (name, c) in enumerate(curves.items()):
        ax.plot(c["fpr"], c["tpr"], color=colors[i % 3], linewidth=2, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1)
    ax.set_xlabel("False positive rate", color=NAVY)
    ax.set_ylabel("True positive rate", color=NAVY)
    ax.set_title(title, color=NAVY, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def pr_plot(curves: dict[str, dict], path: Path, title: str = "Precision–recall — test set") -> Path:
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
    colors = [TEAL, CORAL, NAVY]
    for i, (name, c) in enumerate(curves.items()):
        ax.plot(c["recall"], c["precision"], color=colors[i % 3], linewidth=2, label=name)
    ax.set_xlabel("Recall (default class)", color=NAVY)
    ax.set_ylabel("Precision (default class)", color=NAVY)
    ax.set_title(title, color=NAVY, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_plot(cm: dict, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3.8), dpi=140)
    data = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    im = ax.imshow(data, cmap="BuGn")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{data[i, j]:,}", ha="center", va="center",
                    color="white" if data[i, j] > data.max() * 0.6 else NAVY, fontsize=12)
    ax.set_xticks([0, 1], ["Pred. no default", "Pred. default"])
    ax.set_yticks([0, 1], ["Actual no default", "Actual default"])
    ax.set_title(title, color=NAVY, fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def comparison_plot(model_metrics: dict[str, dict], path: Path) -> Path:
    models = list(model_metrics.keys())
    metric_names = ["pr_auc", "roc_auc", "recall", "precision", "f1"]
    labels = ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=140)
    colors = [TEAL, CORAL, NAVY]
    for i, m in enumerate(models):
        vals = [model_metrics[m].get(k) or 0 for k in metric_names]
        ax.bar(x + i * width, vals, width, label=m, color=colors[i % 3])
    ax.set_xticks(x + width * (len(models) - 1) / 2, labels)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison — test set", color=NAVY, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=len(models))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def calibration_plot(bins: dict, path: Path, title: str = "Calibration (reliability)") -> Path:
    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=140)
    xs = [b["mean_predicted"] for b in bins["bins"]]
    ys = [b["observed_rate"] for b in bins["bins"]]
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1, label="Perfect calibration")
    ax.plot(xs, ys, marker="o", color=TEAL, linewidth=2, label="Model")
    ax.set_xlabel("Mean predicted probability", color=NAVY)
    ax.set_ylabel("Observed default rate", color=NAVY)
    ax.set_title(title, color=NAVY, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def shap_summary_plot(shap_values: np.ndarray, features: np.ndarray, names: list[str], path: Path) -> Path:
    import shap
    plt.figure(figsize=(7.5, 5.5), dpi=140)
    shap.summary_plot(shap_values, features, feature_names=names,
                      show=False, max_display=15, plot_size=None)
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def shap_bar_plot(means: list[float], names: list[str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=140)
    order = np.argsort(means)[::-1][:15][::-1]
    ax.barh([names[i] for i in order], [means[i] for i in order], color=TEAL)
    ax.set_xlabel("Mean |SHAP value| (impact on model output)", color=NAVY)
    ax.set_title("Global feature importance — mean |SHAP|", color=NAVY, fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
