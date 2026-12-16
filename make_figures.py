"""Figures 2 to 4 for Experiment 1.

Reads the pooled out-of-fold predictions written by run_benchmark.py and draws:

    results/figures/roc_curves.png         Figure 2, pooled ROC per feature set
    results/figures/confusion_matrices.png Figure 3, counts pooled over folds
    results/figures/perfold_metrics.png    Figure 4, AUC, F1 and accuracy by fold

Pooling the out-of-fold predictions means every curve is computed on all 216
recordings exactly once, which is also what the DeLong tests in Table 1 use.

Run run_benchmark.py first.

Usage::

    python make_figures.py
"""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from voicehf import crossval  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
PREDICTIONS = os.path.join(RESULTS_DIR, "oof_predictions.npz")

FEATURE_SETS = ["ComParE_2016", "eGeMAPSv02"]

# Display name, key in the npz, and whether it is a classical baseline. Classical
# models are drawn dashed so they are distinguishable in print without colour.
MODELS = [
    ("Random forest", "RandomForest", True),
    ("SVM-RBF", "SVM-RBF", True),
    ("LSTM-Transformer", "Hybrid", False),
    ("Transformer", "Transformer", False),
    ("BiLSTM", "BiLSTM", False),
]

# Okabe-Ito, which stays legible in greyscale and to colour-blind readers.
COLOURS = {
    "Random forest": "#009E73",
    "SVM-RBF": "#56B4E9",
    "LSTM-Transformer": "#D55E00",
    "Transformer": "#E69F00",
    "BiLSTM": "#CC79A7",
}

STYLE = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "axes.titlelocation": "left",
}


def panel_label(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10)


def plot_roc(predictions, y, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.9), sharey=True)
    for ax, feature_set in zip(axes, FEATURE_SETS):
        ax.plot([0, 1], [0, 1], color="0.75", lw=0.8, zorder=0)
        for display, key, is_classical in MODELS:
            scores = predictions[f"{feature_set}__{key}"]
            fpr, tpr, _ = roc_curve(y, scores)
            ax.plot(fpr, tpr, color=COLOURS[display],
                    ls="--" if is_classical else "-", lw=1.4,
                    label=f"{display} ({roc_auc_score(y, scores):.3f})")
        ax.set_title(feature_set)
        ax.set_xlabel("False positive rate")
        ax.set_aspect("equal")
        ax.margins(0.02)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  title="Pooled AUC", title_fontsize=7)
    axes[0].set_ylabel("True positive rate")
    for ax, letter in zip(axes, "ab"):
        panel_label(ax, letter)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrices(predictions, y, path):
    n_per_class = int((y == 1).sum())
    fig, axes = plt.subplots(len(FEATURE_SETS), len(MODELS), figsize=(7.2, 3.4))
    for row, feature_set in enumerate(FEATURE_SETS):
        for col, (display, key, _) in enumerate(MODELS):
            ax = axes[row, col]
            predicted = (predictions[f"{feature_set}__{key}"] >= 0.5).astype(int)
            cm = confusion_matrix(y, predicted, labels=[1, 0])
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=n_per_class)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=8,
                            color="white" if cm[i, j] > 0.6 * n_per_class else "black")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Adm.", "Dis."] if row == 1 else [])
            ax.set_yticklabels(["Adm.", "Dis."] if col == 0 else [])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(display, fontsize=8)
        axes[row, 0].set_ylabel(f"{feature_set}\nTrue", fontsize=8)
    for col in range(len(MODELS)):
        axes[-1, col].set_xlabel("Predicted", fontsize=8)
    fig.subplots_adjust(wspace=0.15, hspace=0.12)
    fig.savefig(path)
    plt.close(fig)


def per_fold_table(predictions, y, folds):
    rows = []
    for feature_set in FEATURE_SETS:
        for display, key, _ in MODELS:
            scores = predictions[f"{feature_set}__{key}"]
            for fold in range(crossval.N_FOLDS):
                mask = folds == fold
                predicted = (scores[mask] >= 0.5).astype(int)
                rows.append(dict(
                    model=display, feature_set=feature_set, fold=fold + 1,
                    AUC=roc_auc_score(y[mask], scores[mask]),
                    F1=f1_score(y[mask], predicted, zero_division=0),
                    Accuracy=accuracy_score(y[mask], predicted),
                ))
    return pd.DataFrame(rows)


def plot_per_fold(table, path):
    order = [(display, fs) for fs in FEATURE_SETS for display, _, _ in MODELS]
    positions = np.arange(len(order))
    # Fixed jitter so the figure is identical on every run.
    rng = np.random.RandomState(0)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
    for ax, metric in zip(axes, ["AUC", "F1", "Accuracy"]):
        for x, (display, feature_set) in zip(positions, order):
            values = table[(table.model == display)
                           & (table.feature_set == feature_set)][metric].values
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values,
                       s=14, color=COLOURS[display], alpha=0.8, lw=0)
            ax.plot([x - 0.25, x + 0.25], [np.median(values)] * 2,
                    color="0.15", lw=1.6)
        ax.axhline(0.5, color="0.75", lw=0.8, zorder=0)
        ax.axvline(len(MODELS) - 0.5, color="0.85", lw=0.8)
        ax.set_ylabel(metric)
        ax.margins(x=0.03, y=0.08)

    for centre, feature_set in zip(
        [(len(MODELS) - 1) / 2, len(MODELS) + (len(MODELS) - 1) / 2], FEATURE_SETS
    ):
        axes[0].text(centre, 1.0, feature_set, ha="center", va="bottom", fontsize=8,
                     transform=axes[0].get_xaxis_transform())

    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels([display for display, _ in order], rotation=35,
                             ha="right")
    for ax, letter in zip(axes, "abc"):
        panel_label(ax, letter)
    fig.subplots_adjust(hspace=0.12)
    fig.savefig(path)
    plt.close(fig)


def main():
    if not os.path.exists(PREDICTIONS):
        raise FileNotFoundError(
            f"{PREDICTIONS} not found. Run run_benchmark.py first."
        )
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.rcParams.update(STYLE)

    predictions = np.load(PREDICTIONS, allow_pickle=True)
    y = predictions["y_true"].astype(int)
    folds = crossval.make_folds(predictions["patient_ids"])

    plot_roc(predictions, y, os.path.join(FIGURES_DIR, "roc_curves.png"))
    plot_confusion_matrices(
        predictions, y, os.path.join(FIGURES_DIR, "confusion_matrices.png")
    )
    table = per_fold_table(predictions, y, folds)
    table.to_csv(os.path.join(RESULTS_DIR, "perfold_figure_metrics.csv"), index=False)
    plot_per_fold(table, os.path.join(FIGURES_DIR, "perfold_metrics.png"))

    print(f"Wrote three figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
