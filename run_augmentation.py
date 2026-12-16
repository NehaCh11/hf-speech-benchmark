"""Experiment 1: feature-level augmentation (Table 3).

Scores eight settings, no augmentation plus seven methods, on every
architecture and both feature sets, with the augmenter fitted inside the
training fold. Writes:

    results/augmentation_all.csv     one row per architecture, feature set and
                                     method
    results/table3_augmentation.csv  Table 3, averaged over both feature sets

The paper's final row averages eleven architectures, so that is the default
here. Augmentation is applied to the inner training split only, after that
fold's scaler and PCA, and never sees the held-out rows.

This is the expensive script: eleven architectures times eight methods times
two feature sets times five folds. The diffusion model is the slow part, and it
is fitted once per fold and reused across architectures rather than refitted
for each one. Use --architectures to score a subset.

Usage::

    python run_augmentation.py
    python run_augmentation.py --architectures BiLSTM Transformer Hybrid
    python run_augmentation.py --smoke
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from voicehf import crossval, data
from voicehf.augmentation import ALL_AUGS
from voicehf.models import ELEVEN_ARCHITECTURES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
STORE = os.path.join(RESULTS_DIR, "augmentation_all.csv")

FEATURE_SETS = ["ComParE_2016", "eGeMAPSv02"]

# Expanding beyond balance is what is actually being tested. The paired design
# is balanced by construction, so an augmenter asked only to balance the classes
# would add nothing at all and the comparison would be vacuous.
EXPAND_FACTOR = 2.0

TABLE3_ROWS = [("BiLSTM", "BiLSTM"),
               ("Transformer", "Transformer"),
               ("Hybrid", "LSTM-Transformer")]

DISPLAY_AUG = {"none": "None", "smote": "SMOTE", "ddpm": "DDPM",
               "scaling": "Scaling", "mask": "Mask", "swap": "Swap",
               "jitter": "Jitter", "mixup": "Mixup"}


def already_done():
    """Cells present in the store, so an interrupted sweep can be resumed."""
    if not os.path.exists(STORE):
        return set()
    done = pd.read_csv(STORE)
    return set(zip(done.model, done.feature_set, done.aug))


def append(rows):
    if rows:
        pd.DataFrame(rows).to_csv(
            STORE, mode="a", header=not os.path.exists(STORE), index=False
        )


def build_table3(architectures):
    """Table 3: mean AUC per method, averaged over both feature sets."""
    store = pd.read_csv(STORE)
    pivot = store.pivot_table(index="model", columns="aug", values="auc_mean",
                             aggfunc="mean")

    rows = []
    for key, display in TABLE3_ROWS:
        if key not in pivot.index:
            continue
        rows.append({"Model": display,
                     **{DISPLAY_AUG[a]: round(pivot.loc[key, a], 3)
                        for a in ALL_AUGS if a in pivot.columns}})

    present = [a for a in architectures if a in pivot.index]
    if len(present) > 1:
        rows.append({"Model": f"Mean of {len(present)} architectures",
                     **{DISPLAY_AUG[a]: round(pivot.loc[present, a].mean(), 3)
                        for a in ALL_AUGS if a in pivot.columns}})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", nargs="+", default=ELEVEN_ARCHITECTURES)
    parser.add_argument("--augmenters", nargs="+", default=ALL_AUGS)
    parser.add_argument("--task", default="1", choices=list(data.TASKS))
    parser.add_argument("--smoke", action="store_true",
                        help="12 epochs instead of 150, for a quick check")
    args = parser.parse_args()

    epochs = 12 if args.smoke else crossval.EPOCHS
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = already_done()

    print("=" * 74)
    print(f"Feature-level augmentation | {len(args.architectures)} architectures "
          f"x {len(args.augmenters)} methods x {len(FEATURE_SETS)} feature sets")
    print(f"expand_factor={EXPAND_FACTOR}, since the design is already balanced")
    print("augmenter fitted inside the training fold only")
    print("=" * 74, flush=True)

    for feature_set in FEATURE_SETS:
        X, y, patient_ids, _ = data.load_classification(feature_set, args.task)
        crossval.assert_speaker_independent(patient_ids)
        n_pca = crossval.N_PCA if feature_set == "ComParE_2016" else None
        print(f"\n{data.describe(feature_set, args.task)}  pca={n_pca}", flush=True)

        for arch in args.architectures:
            rows = []
            for aug in args.augmenters:
                if (arch, feature_set, aug) in done:
                    continue
                start = time.time()
                result = crossval.cross_validate_deep(
                    arch, X, y, patient_ids,
                    n_pca=n_pca,
                    seed=crossval.SEED,
                    epochs=epochs,
                    aug=aug,
                    aug_expand=EXPAND_FACTOR,
                    verbose=False,
                )
                agg = result["agg"]
                rows.append(dict(model=arch, feature_set=feature_set, aug=aug,
                                 expand_factor=EXPAND_FACTOR,
                                 auc_mean=round(agg["auc_mean"], 4),
                                 auc_std=round(agg["auc_std"], 4),
                                 f1_mean=round(agg["f1_mean"], 4),
                                 accuracy_mean=round(agg["accuracy_mean"], 4),
                                 seconds=round(time.time() - start, 1)))
                print(f"    {arch:14s} {aug:8s} auc={agg['auc_mean']:.3f} "
                      f"({time.time() - start:.0f}s)", flush=True)
            append(rows)

    table3 = build_table3(args.architectures)
    table3.to_csv(os.path.join(RESULTS_DIR, "table3_augmentation.csv"), index=False)

    store = pd.read_csv(STORE)
    baseline = store[store.aug == "none"].auc_mean.mean()
    pd.set_option("display.width", 200)
    print("\n" + "=" * 74)
    print("Table 3: mean AUC by augmentation method")
    print("=" * 74)
    print(table3.to_string(index=False))

    print("\n  change against no augmentation, averaged over all architectures:")
    for aug in ALL_AUGS:
        if aug == "none":
            continue
        subset = store[store.aug == aug]
        if len(subset):
            print(f"    {DISPLAY_AUG[aug]:9s} {subset.auc_mean.mean() - baseline:+.3f}")
    print(f"\nWrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
