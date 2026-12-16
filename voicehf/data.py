"""Loading the Voice_HF openSMILE feature tables.

Voice_HF is a Mandarin heart failure speech corpus with paired recordings per
patient: one at hospital admission, while the patient is congested, and one at
discharge, after decongestion. The classification target is which of the two a
recording is.

Two decisions here matter for the reported numbers:

1. The columns ``id``, ``sex`` and ``age`` are dropped from the design matrix.
   Leaving them in puts the patient identifier itself among the predictors.
2. ``patient_ids`` is returned alongside X and y, because each patient
   contributes two rows. Every split downstream is grouped on it. Without
   grouping, a patient's admission recording can land in training while their
   discharge recording is in test.

Expected files, one pickled DataFrame each::

    opensmile_{feature_set}_{task}_{in|out}.pkl

with ``in`` = admission and ``out`` = discharge. See README.md for where to put
them.
"""

import os
import pickle

import numpy as np
import pandas as pd

META_COLS = ("id", "sex", "age")
FEATURE_SETS = ("eGeMAPSv02", "ComParE_2016")
TASKS = ("1", "pg", "mm", "mlh")

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(_PACKAGE_DIR), "data")


def data_dir():
    """Directory holding the feature pickles.

    Defaults to ``data/`` beside this package. Set the ``VOICEHF_DATA``
    environment variable to read them from somewhere else.
    """
    return os.environ.get("VOICEHF_DATA", _DEFAULT_DATA_DIR)


def load_side(feature_set="eGeMAPSv02", task="1", side="in"):
    """Load one side of one elicitation task as a DataFrame, ``id`` as str."""
    path = os.path.join(data_dir(), f"opensmile_{feature_set}_{task}_{side}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download Voice_HF and point VOICEHF_DATA at the "
            f"directory holding the opensmile_*.pkl files (see README.md)."
        )
    with open(path, "rb") as fh:
        df = pickle.load(fh)
    df = df.copy()
    df["id"] = df["id"].astype(str)
    return df


def feature_columns(df):
    """Everything except the id/sex/age meta columns."""
    return [c for c in df.columns if c not in META_COLS]


def load_classification(feature_set="eGeMAPSv02", task="1"):
    """Build the stacked admission-versus-discharge design matrix.

    Only patients present on both sides are kept, so the design is exactly
    balanced: every patient contributes one positive and one negative row.
    Admission rows come first.

    Non-finite values are replaced by the column mean over all rows. This uses
    no label information, so it is safe to do once rather than per fold, and it
    keeps the imputation identical across every model compared here.

    Returns
    -------
    X : ndarray, float32, shape (2n, d)
    y : ndarray, float32, shape (2n,), 1 = admission, 0 = discharge
    patient_ids : ndarray of str, shape (2n,), the grouping key for GroupKFold
    feature_names : list of str, length d
    """
    admission = load_side(feature_set, task, "in")
    discharge = load_side(feature_set, task, "out")
    feature_names = feature_columns(admission)

    paired = sorted(set(admission["id"]) & set(discharge["id"]))
    admission = admission.set_index("id").loc[paired]
    discharge = discharge.set_index("id").loc[paired]

    def numeric(df):
        values = df[feature_names].apply(pd.to_numeric, errors="coerce")
        return values.to_numpy(np.float64)

    X = np.concatenate([numeric(admission), numeric(discharge)], axis=0)
    y = np.concatenate([np.ones(len(paired)), np.zeros(len(paired))]).astype(np.float32)
    patient_ids = np.array(paired + paired, dtype=object)

    X = np.where(np.isinf(X), np.nan, X)
    col_means = np.nan_to_num(np.nanmean(X, axis=0))
    missing = np.isnan(X)
    if missing.any():
        X[missing] = np.take(col_means, np.where(missing)[1])

    return X.astype(np.float32), y, patient_ids, feature_names


def describe(feature_set="eGeMAPSv02", task="1"):
    """One-line summary for the drivers' banner output."""
    X, y, ids, names = load_classification(feature_set, task)
    return (
        f"{feature_set}/task={task}: X={X.shape} "
        f"patients={len(np.unique(ids))} "
        f"admission={int(y.sum())} discharge={int((1 - y).sum())}"
    )


if __name__ == "__main__":
    for fs in FEATURE_SETS:
        print(describe(fs, "1"))
