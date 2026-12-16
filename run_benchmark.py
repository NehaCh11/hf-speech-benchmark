"""Experiment 1: heart failure classification on Voice_HF.

Trains the six deep architectures and the two classical baselines on both
feature sets under the grouped protocol, then writes:

    results/oof_predictions.npz       pooled out-of-fold scores and labels
    results/perfold_metrics.csv       per-fold metrics for every configuration
    results/table1_classification.csv Table 1, with DeLong tests and BH q-values
    results/tableA1_feature_sets.csv  Table A.1, feature sets across six
                                      architectures

ComParE_2016 is reduced to 128 principal components fit inside each fold.
eGeMAPSv02 has 88 features and is used raw.

Usage::

    python run_benchmark.py
    python run_benchmark.py --smoke          # 12 epochs, for a quick check
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.base import clone

from voicehf import classical, crossval, data, stats
from voicehf.models import SIX_ARCHITECTURES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

FEATURE_SETS = ["ComParE_2016", "eGeMAPSv02"]
DEEP_ARCHITECTURES = SIX_ARCHITECTURES
CLASSICAL_MODELS = ["RandomForest", "SVM-RBF"]

# Display names, in the order Table 1 presents them.
TABLE1_MODELS = [
    ("RandomForest", "Random forest"),
    ("SVM-RBF", "SVM-RBF"),
    ("Hybrid", "LSTM-Transformer"),
    ("Transformer", "Transformer"),
    ("BiLSTM", "BiLSTM"),
]

# Table A.1 names the architectures as the paper does.
TABLEA1_NAMES = {
    "ResNetMLP": "Residual MLP",
    "MLP": "MLP",
    "CNN1D": "CNN",
    "Hybrid": "LSTM-Transformer",
    "BiLSTM": "BiLSTM",
    "Transformer": "Transformer",
}


def pca_components(feature_set):
    """PCA inside the fold for the high-dimensional set only."""
    return crossval.N_PCA if feature_set == "ComParE_2016" else None


def run_feature_set(feature_set, task, epochs):
    """Score every model on one feature set. Returns rows, per-fold rows, scores."""
    X, y, patient_ids, _ = data.load_classification(feature_set, task)
    crossval.assert_speaker_independent(patient_ids)

    print("=" * 74)
    print(data.describe(feature_set, task))
    print(f"  pca={pca_components(feature_set)}  epochs={epochs}  "
          f"folds={crossval.N_FOLDS}  device={crossval.DEVICE}")
    print("=" * 74, flush=True)

    summary, perfold, scores = [], [], {}

    print("  classical baselines")
    zoo = classical.model_zoo()
    for name in CLASSICAL_MODELS:
        start = time.time()
        prototype = zoo[name]
        oof, folds = classical.cross_validate_classical(
            lambda p=prototype: clone(p), X, y, patient_ids, reduction="none"
        )
        fold_metrics = [
            crossval.compute_metrics(y[folds == k], oof[folds == k])
            for k in range(crossval.N_FOLDS)
        ]
        agg = crossval.aggregate(fold_metrics)
        summary.append(dict(model=name, feature_set=feature_set, arm="classical",
                            **agg))
        perfold += [dict(model=name, feature_set=feature_set, fold=k + 1, **m)
                    for k, m in enumerate(fold_metrics)]
        scores[name] = oof
        print(f"    {name:14s} auc={agg['auc_mean']:.3f} "
              f"({time.time() - start:.0f}s)", flush=True)

    print("  deep architectures")
    for arch in DEEP_ARCHITECTURES:
        start = time.time()
        print(f"    [{arch}]", flush=True)
        result = crossval.cross_validate_deep(
            arch, X, y, patient_ids,
            n_pca=pca_components(feature_set),
            seed=crossval.SEED,
            epochs=epochs,
        )
        agg = result["agg"]
        summary.append(dict(model=arch, feature_set=feature_set, arm="deep", **agg))
        perfold += [dict(model=arch, feature_set=feature_set, fold=k + 1, **m)
                    for k, m in enumerate(result["fold_metrics"])]
        scores[arch] = result["oof_probs"]
        print(f"      auc {crossval.format_metric(agg, 'auc')}  "
              f"({time.time() - start:.0f}s)", flush=True)

    return summary, perfold, scores, y


def build_table1(scores_by_fs, y, summary):
    """Table 1: fold means, pooled DeLong AUC with CI, and BH-corrected tests."""
    labels, score_rows = [], []
    for feature_set in FEATURE_SETS:
        for key, display in TABLE1_MODELS:
            labels.append((display, feature_set, key))
            score_rows.append(scores_by_fs[feature_set][key])

    aucs, cov = stats.delong(np.vstack(score_rows), y)
    se = np.sqrt(np.diag(cov))
    best = int(np.argmax(aucs))

    pvalues = np.full(len(aucs), np.nan)
    for i in range(len(aucs)):
        if i != best:
            pvalues[i] = stats.delong_test(aucs[best], aucs[i], cov, best, i)

    qvalues = np.full(len(pvalues), np.nan)
    comparisons = ~np.isnan(pvalues)
    qvalues[comparisons] = stats.benjamini_hochberg(pvalues[comparisons])

    lookup = {(r["model"], r["feature_set"]): r for r in summary}
    rows = []
    for i, (display, feature_set, key) in enumerate(labels):
        agg = lookup[(key, feature_set)]
        rows.append({
            "Model": display,
            "Features": feature_set,
            "AUC": crossval.format_metric(agg, "auc"),
            "F1": crossval.format_metric(agg, "f1"),
            "Accuracy": crossval.format_metric(agg, "accuracy"),
            "Precision": crossval.format_metric(agg, "precision"),
            "Recall": crossval.format_metric(agg, "recall"),
            "Pooled AUC [95% CI]": (
                f"{aucs[i]:.3f} [{aucs[i] - 1.96 * se[i]:.3f}, "
                f"{aucs[i] + 1.96 * se[i]:.3f}]"
            ),
            "DeLong p": "reference" if i == best else f"{pvalues[i]:.3f}",
            "q (BH)": "-" if i == best else f"{qvalues[i]:.3f}",
        })

    table = pd.DataFrame(rows)
    order = table["AUC"].str.split(" ").str[0].astype(float)
    return table.iloc[np.argsort(-order.values)].reset_index(drop=True)


def build_tableA1(summary):
    """Table A.1: mean AUC per feature set for the six deep architectures."""
    lookup = {(r["model"], r["feature_set"]): r["auc_mean"] for r in summary}
    rows = []
    for arch, display in TABLEA1_NAMES.items():
        # The difference is taken at full precision and rounded afterwards, so
        # it can be off by 0.001 from subtracting the two rounded columns.
        compare = lookup[(arch, "ComParE_2016")]
        egemaps = lookup[(arch, "eGeMAPSv02")]
        rows.append({
            "Architecture": display,
            "ComParE_2016": round(compare, 3),
            "eGeMAPSv02": round(egemaps, 3),
            "Difference": f"{compare - egemaps:+.3f}",
        })
    table = pd.DataFrame(rows).sort_values("Difference", ascending=False)

    wins = sum(1 for r in rows if float(r["Difference"]) > 0)
    p = stats.exact_sign_test(wins, len(rows))
    print(f"\n  ComParE_2016 higher in {wins} of {len(rows)} architectures, "
          f"two-sided exact sign test p = {p:.3f}")
    print("  Differences are computed before rounding, so a row can read "
          "0.001 away\n  from the subtraction of the two columns as printed.")
    return table.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="12 epochs instead of 150, for a quick check")
    parser.add_argument("--task", default="1", choices=list(data.TASKS))
    args = parser.parse_args()

    epochs = 12 if args.smoke else crossval.EPOCHS
    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary, perfold, scores_by_fs, labels = [], [], {}, None
    for feature_set in FEATURE_SETS:
        fs_summary, fs_perfold, fs_scores, y = run_feature_set(
            feature_set, args.task, epochs
        )
        summary += fs_summary
        perfold += fs_perfold
        scores_by_fs[feature_set] = fs_scores
        labels = y

    stored = {"y_true": np.asarray(labels, dtype=int)}
    for feature_set, model_scores in scores_by_fs.items():
        for model, oof in model_scores.items():
            stored[f"{feature_set}__{model}"] = oof
    stored["patient_ids"] = data.load_classification(
        FEATURE_SETS[0], args.task
    )[2].astype(str)
    np.savez(os.path.join(RESULTS_DIR, "oof_predictions.npz"), **stored)

    pd.DataFrame(perfold).to_csv(
        os.path.join(RESULTS_DIR, "perfold_metrics.csv"), index=False
    )

    table1 = build_table1(scores_by_fs, labels, summary)
    table1.to_csv(os.path.join(RESULTS_DIR, "table1_classification.csv"), index=False)

    tableA1 = build_tableA1(summary)
    tableA1.to_csv(os.path.join(RESULTS_DIR, "tableA1_feature_sets.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 74)
    print("Table 1: heart failure classification")
    print("=" * 74)
    print(table1.to_string(index=False))
    print("\n" + "=" * 74)
    print("Table A.1: feature sets across six architectures")
    print("=" * 74)
    print(tableA1.to_string(index=False))
    print(f"\nWrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
