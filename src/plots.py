"""Figures for the experiment report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_class_balance(v1_rate: float, v2_rate: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    rates = [v1_rate, v2_rate]
    bars = ax.bar(["V1 normal", "V2 surge"], rates, color=["#2f6f8f", "#c46b3a"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Deadline-miss rate")
    ax.set_title("Label rate by data version")
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.03, f"{rate:.1%}", ha="center")
    _save(fig, path)


def plot_feature_comparison(table, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = table["feature_set"].tolist()
    means = table["cv_f1_macro_mean"].tolist()
    errors = table["cv_f1_macro_std"].tolist()
    ax.bar(names, means, yerr=errors, color="#2f6f8f", capsize=4)
    ax.set_ylabel("Training CV macro F1")
    ax.set_title("Feature-set comparison (logistic regression)")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_model_comparison(table, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = table["model"].tolist()
    x = np.arange(len(names))
    width = 0.2
    series = [
        ("val_f1_macro", "Macro F1"),
        ("val_precision_macro", "Macro precision"),
        ("val_recall_macro", "Macro recall"),
        ("val_accuracy", "Accuracy"),
    ]
    for offset, (column, label) in enumerate(series):
        ax.bar(x + (offset - 1.5) * width, table[column], width, label=label)
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pooled validation score")
    ax.set_title("Model comparison on validation data")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, path)


def plot_drift(table, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered = table.sort_values("mean_shift")
    colors = ["#c46b3a" if value > 0 else "#2f6f8f" for value in ordered["mean_shift"]]
    ax.barh(ordered["feature"], ordered["mean_shift"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("V2 train mean minus V1 train mean")
    ax.set_title("Training-set shift from normal operation to the surge")
    _save(fig, path)


def plot_confusion_grid(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for row, model_name in enumerate(("final", "baseline")):
        for col, split in enumerate(("v1", "v2", "pooled")):
            matrix = np.asarray(results[model_name][split]["confusion_matrix"], dtype=int)
            ax = axes[row, col]
            ax.imshow(matrix, cmap="Blues")
            ax.set_title(f"{model_name} / {split}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1], ["0", "1"])
            ax.set_yticks([0, 1], ["0", "1"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    _save(fig, path)


def plot_roc(y_true, final_scores, baseline_scores, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, scores in (("Final model", final_scores), ("Logistic baseline", baseline_scores)):
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Locked pooled test ROC")
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("Laboratory turnaround MLOps architecture", loc="left", fontsize=13)
    boxes = [
        (0.3, 4.6, 2.5, 1.3, "Generate V1 and V2\nseeds 42 and 43"),
        (3.2, 4.6, 2.5, 1.3, "Raw CSV\n60/20/20 split\nseed 21"),
        (6.1, 4.6, 2.6, 1.3, "Feature store\ntrain-only scaler"),
        (9.1, 4.6, 2.6, 1.3, "MLflow\nLR, RF, HGB"),
        (9.1, 2.2, 2.6, 1.3, "Frozen pipeline\nmodel registry"),
        (6.1, 2.2, 2.6, 1.3, "FastAPI\n/predict /health"),
        (3.2, 2.2, 2.5, 1.3, "predict.py\nbatch CSV"),
        (0.3, 2.2, 2.5, 1.3, "Prefect flow\nGitHub Actions"),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor="#e7f0f5", edgecolor="#1f4e68", linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
    for x1, x2 in ((2.8, 3.2), (5.7, 6.1), (8.7, 9.1)):
        ax.annotate("", xy=(x2, 5.25), xytext=(x1, 5.25), arrowprops={"arrowstyle": "->"})
    ax.annotate("", xy=(10.4, 3.5), xytext=(10.4, 4.6), arrowprops={"arrowstyle": "->"})
    ax.annotate("", xy=(8.7, 2.85), xytext=(9.1, 2.85), arrowprops={"arrowstyle": "->"})
    ax.annotate("", xy=(5.7, 2.85), xytext=(6.1, 2.85), arrowprops={"arrowstyle": "->"})
    ax.text(
        0.3,
        0.6,
        "Selection uses pooled validation macro F1 only. The locked test files are scored after the model is frozen.",
        fontsize=8,
    )
    _save(fig, path)
