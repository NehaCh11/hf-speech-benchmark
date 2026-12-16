"""Classical baselines, scored on the same folds as the deep models.

The random forest and the RBF-kernel SVM reported in the paper run through the
fold machinery in ``crossval``, so they see identical partitions to the deep
architectures and the two can be compared with paired tests.

Every transform (scaler, and the optional reducer) is fit inside the fold.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .crossval import SEED, iter_splits


def model_zoo(seed=SEED):
    """The classical families reported in the paper.

    ``probability=False`` on the SVMs is deliberate. Platt scaling runs its own
    internal 5-fold cross-validation on roughly 130 training rows, which is
    unstable enough here to push the calibrated model below chance. The decision
    function is monotone in the score, so AUC is unaffected and considerably
    steadier. ``_predict_scores`` maps it through a logistic for the sake of the
    0.5 threshold.
    """
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "SVM-RBF": SVC(
            kernel="rbf", probability=False, class_weight="balanced", random_state=seed
        ),
    }


def _make_reducer(kind, n_features, seed):
    if kind == "pca":
        return PCA(n_components=0.95, random_state=seed)
    if kind == "selectkbest":
        return SelectKBest(f_classif, k=min(100, n_features))
    return None


def fit_transform_fold(X_train, y_train, X_test, reduction, seed, use_smote=False):
    """Scale, optionally reduce, optionally resample. Fit on training rows only."""
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    reducer = _make_reducer(reduction, Z_train.shape[1], seed)
    if reducer is not None:
        if isinstance(reducer, SelectKBest):
            reducer.fit(Z_train, y_train)
        else:
            reducer.fit(Z_train)
        Z_train, Z_test = reducer.transform(Z_train), reducer.transform(Z_test)

    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE

            counts = np.unique(y_train, return_counts=True)[1]
            if counts.min() > 5:
                Z_train, y_train = SMOTE(
                    random_state=seed, k_neighbors=int(min(5, counts.min() - 1))
                ).fit_resample(Z_train, y_train)
        except ImportError:
            pass

    return Z_train, y_train, Z_test


def _predict_scores(clf, Z):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(Z)[:, 1]
    return 1.0 / (1.0 + np.exp(-clf.decision_function(Z)))


def cross_validate_classical(clf_factory, X, y, groups, reduction="none",
                             seed=SEED, n_folds=5, use_smote=False):
    """Grouped cross-validation for one classical model.

    Returns the pooled out-of-fold scores and the fold assignment per row.
    """
    groups = np.asarray(groups)
    oof_scores = np.full(len(y), np.nan)
    folds = np.full(len(y), -1, dtype=int)

    for k, (train, test) in enumerate(iter_splits(groups, n_folds)):
        Z_train, y_train, Z_test = fit_transform_fold(
            X[train], y[train], X[test], reduction, seed, use_smote
        )
        clf = clf_factory()
        clf.fit(Z_train, y_train)
        oof_scores[test] = _predict_scores(clf, Z_test)
        folds[test] = k

    return oof_scores, folds
