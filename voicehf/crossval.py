"""The shared training and evaluation protocol.

Both the deep architectures and the classical baselines are scored through the
fold machinery here, so they are compared on identical partitions.

Protocol
--------
Outer CV
    ``GroupKFold(n_splits=5)`` grouped by patient id. Each patient contributes
    an admission and a discharge row, so grouping is the only thing that makes
    the evaluation speaker-independent.

Inner split
    The training fold is split again by patient group, holding out 20% of the
    training patients, to give the early-stopping signal.

    This is deliberate. Early stopping on the outer fold selects the checkpoint
    using the data the result is then reported on, which inflates the reported
    AUC. The outer fold is never touched during training here.

Preprocessing
    ``StandardScaler``, and PCA where requested, are fit on the inner training
    patients only, then applied to the inner validation and outer test rows.
    Augmentation, when enabled, is applied to the inner training split alone.

Optimisation
    Adam with weight decay 1e-4, ``BCELoss``, gradient-norm clipping at 1.0,
    ``ReduceLROnPlateau(patience=7, factor=0.5)``, early stopping on inner
    validation loss with patience 15, and the best state restored before the
    outer fold is scored.

Reporting
    Per-fold accuracy, F1, precision, recall, AUC, balanced accuracy and
    specificity, plus the pooled out-of-fold probabilities, so that DeLong
    tests can be run on a common set of predictions.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from . import augmentation, models

SEED = 42
N_FOLDS = 5
N_SEGMENTS = 8
N_PCA = 128
EPOCHS = 150
BATCH_SIZE = 16
PATIENCE = 15
INNER_VAL_FRAC = 0.20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

METRIC_KEYS = ["accuracy", "f1", "precision", "recall", "auc",
               "balanced_accuracy", "specificity"]


def make_folds(groups, n_folds=N_FOLDS):
    """Assign each patient to a fold; returns one fold id per row."""
    groups = np.asarray(groups)
    folds = np.full(len(groups), -1, dtype=int)
    splitter = GroupKFold(n_splits=n_folds)
    for k, (_, test) in enumerate(
        splitter.split(np.zeros((len(groups), 1)), np.zeros(len(groups)), groups=groups)
    ):
        folds[test] = k
    return folds


def iter_splits(groups, n_folds=N_FOLDS):
    """Yield (train_idx, test_idx) for each fold."""
    folds = make_folds(groups, n_folds)
    index = np.arange(len(folds))
    for k in range(n_folds):
        test = index[folds == k]
        train = index[folds != k]
        if len(test) and len(np.unique(np.asarray(groups)[train])) >= 2:
            yield train, test


def assert_speaker_independent(groups, n_folds=N_FOLDS):
    """Raise if any patient appears in both train and test of any fold."""
    groups = np.asarray(groups)
    for fold, (train, test) in enumerate(iter_splits(groups, n_folds)):
        shared = set(groups[train]) & set(groups[test])
        if shared:
            raise AssertionError(
                f"fold {fold + 1}: {len(shared)} patients in both train and test"
            )
    return True


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reshape_to_sequence(X, n_segments=N_SEGMENTS):
    """(B, d) to (B, n_segments, ceil(d / n_segments)), zero-padded on the right."""
    n_rows, n_features = X.shape
    seg = int(np.ceil(n_features / n_segments))
    pad = seg * n_segments - n_features
    if pad:
        X = np.pad(X, ((0, 0), (0, pad)), mode="constant")
    return X.reshape(n_rows, n_segments, seg).astype(np.float32)


def to_view(X, view, n_segments=N_SEGMENTS):
    if view == "seq":
        return reshape_to_sequence(X, n_segments)
    return X.astype(np.float32)


def fit_preprocessor(X_fit, n_pca, seed=SEED):
    scaler = StandardScaler().fit(X_fit)
    Z = scaler.transform(X_fit)
    pca = None
    if n_pca is not None:
        n_components = int(min(n_pca, Z.shape[0] - 1, Z.shape[1]))
        pca = PCA(n_components=n_components, random_state=seed).fit(Z)
    return scaler, pca


def apply_preprocessor(X, scaler, pca):
    Z = scaler.transform(X)
    if pca is not None:
        Z = pca.transform(Z)
    return Z.astype(np.float32)


def balance_with_smote(X, y, seed):
    """Balance the classes with SMOTE, or return the input unchanged if the
    minority class is too small for the neighbour graph."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        return X, y
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or counts.min() <= 5:
        return X, y
    k = int(min(5, counts.min() - 1))
    if k < 1:
        return X, y
    X_res, y_res = SMOTE(random_state=seed, k_neighbors=k).fit_resample(X, y)
    return X_res.astype(np.float32), y_res.astype(np.float32)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    y_true = np.asarray(y_true).astype(int)
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }


def aggregate(fold_metrics):
    """list of per-fold dicts to {'<metric>_mean': ..., '<metric>_std': ...}."""
    out = {}
    for key in METRIC_KEYS:
        values = np.array([m[key] for m in fold_metrics], dtype=float)
        out[f"{key}_mean"] = float(np.nanmean(values))
        out[f"{key}_std"] = float(np.nanstd(values))
    return out


def format_metric(agg, key):
    return f"{agg[f'{key}_mean']:.3f} +/- {agg[f'{key}_std']:.3f}"


def _loader(X, y, batch_size, shuffle, generator=None):
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X), torch.from_numpy(np.asarray(y, dtype=np.float32))
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        drop_last=False,
    )


def _train_epoch(model, loader, optimizer, criterion):
    model.train()
    total, seen = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if xb.size(0) == 1:
            continue          # BatchNorm needs more than one row
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item() * xb.size(0)
        seen += xb.size(0)
    return total / max(seen, 1)


@torch.no_grad()
def _validation_loss(model, loader, criterion):
    model.eval()
    total, seen = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        total += criterion(model(xb), yb).item() * xb.size(0)
        seen += xb.size(0)
    return total / max(seen, 1)


def train_one_model(arch_name, X_train, y_train, X_val, y_val, X_test, seed,
                    epochs=EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE,
                    verbose=False):
    """Fit one model, early-stopping on the inner validation split.

    All three matrices must already be preprocessed and in the model's view.
    Returns the test-fold probabilities and the loss history.
    """
    cls, kwargs, lr = models.ARCHITECTURES[arch_name]

    # Re-seeding here, immediately before the model is built, is what makes a
    # run reproducible regardless of what was trained before it in the same
    # process. Seeding once at import leaves weight initialisation dependent on
    # how many random draws earlier models happened to consume.
    set_seed(seed)

    model = cls(input_dim=X_train.shape[-1], **kwargs).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=7, factor=0.5, min_lr=1e-6
    )
    criterion = nn.BCELoss()

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = _loader(X_train, y_train, batch_size, True, generator)
    val_loader = _loader(X_val, y_val, batch_size, False)

    best_loss, best_state, epochs_without_gain = np.inf, None, 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion)
        val_loss = _validation_loss(model, val_loader, criterion)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss - 1e-5:
            best_loss, epochs_without_gain = val_loss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                if verbose:
                    print(f"      early stop at epoch {epoch + 1}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = model(torch.from_numpy(X_test).to(DEVICE)).cpu().numpy()

    return test_probs, history


def cross_validate_deep(arch_name, X, y, groups, n_pca=None, seed=SEED,
                        n_folds=N_FOLDS, epochs=EPOCHS, aug="smote",
                        aug_expand=1.0, n_segments=N_SEGMENTS, verbose=True):
    """Speaker-independent cross-validation for one architecture.

    Parameters
    ----------
    n_pca : int or None
        PCA components fit inside each fold. None keeps the raw features.
    aug : str
        Augmentation applied to the inner training split only. 'none',
        'smote', 'ddpm', or one of the feature-space methods in
        ``augmentation.AUGMENTERS``.
    aug_expand : float
        1.0 balances the classes only. Above 1.0 also grows an already
        balanced training split, which is the relevant case here because the
        paired design is balanced by construction.

    Returns a dict with per-fold metrics, their aggregate, and the pooled
    out-of-fold probabilities.
    """
    view = models.ARCHITECTURES[arch_name][0].INPUT_VIEW
    oof_probs = np.full(len(y), np.nan)
    fold_metrics, histories = [], []
    groups = np.asarray(groups)

    for fold, (train_idx, test_idx) in enumerate(iter_splits(groups, n_folds)):
        inner = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_FRAC,
                                  random_state=seed + fold)
        fit_rel, val_rel = next(
            inner.split(X[train_idx], y[train_idx], groups=groups[train_idx])
        )
        fit_idx, val_idx = train_idx[fit_rel], train_idx[val_rel]

        scaler, pca = fit_preprocessor(X[fit_idx], n_pca, seed=seed)
        Z_fit = apply_preprocessor(X[fit_idx], scaler, pca)
        Z_val = apply_preprocessor(X[val_idx], scaler, pca)
        Z_test = apply_preprocessor(X[test_idx], scaler, pca)
        y_fit, y_val, y_test = y[fit_idx], y[val_idx], y[test_idx]

        if aug == "smote" and aug_expand <= 1.0:
            Z_fit, y_fit = balance_with_smote(Z_fit, y_fit, seed)
        elif aug not in (None, "none"):
            Z_fit, y_fit = augmentation.apply_augmentation(
                Z_fit, y_fit, seed + fold, aug, expand_factor=aug_expand
            )

        probs, history = train_one_model(
            arch_name,
            to_view(Z_fit, view, n_segments),
            y_fit,
            to_view(Z_val, view, n_segments),
            y_val,
            to_view(Z_test, view, n_segments),
            seed=seed,
            epochs=epochs,
        )
        oof_probs[test_idx] = probs
        fold_metrics.append(compute_metrics(y_test, probs))
        histories.append(history)

        if verbose:
            m = fold_metrics[-1]
            print(f"    fold {fold + 1}/{n_folds}  n_fit={len(fit_idx)} "
                  f"n_val={len(val_idx)} n_test={len(test_idx)}  "
                  f"acc={m['accuracy']:.3f} f1={m['f1']:.3f} auc={m['auc']:.3f}",
                  flush=True)

    return {
        "model": arch_name,
        "fold_metrics": fold_metrics,
        "agg": aggregate(fold_metrics),
        "oof_probs": oof_probs,
        "oof_true": np.asarray(y, dtype=int),
        "histories": histories,
    }
