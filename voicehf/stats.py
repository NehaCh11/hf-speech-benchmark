"""Statistical tests used in the paper.

DeLong's test compares AUCs computed on the same cases, which is the situation
here: every configuration is scored on the same 216 recordings under the same
folds, so the AUCs are correlated and an unpaired comparison would overstate
the uncertainty. The implementation is the fast midrank form of Sun and Xu
(2014).

Benjamini-Hochberg controls the false discovery rate over the family of
comparisons against the best configuration.

The exact sign test is used for the feature-set comparison, where the question
is whether one feature set wins in every architecture rather than by how much.
"""

import numpy as np
from scipy import stats


def _midrank(x):
    """Ranks with ties averaged."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(scores, y):
    """AUCs and their covariance matrix for several score vectors on one sample.

    Parameters
    ----------
    scores : ndarray, shape (n_models, n_samples)
    y : ndarray, shape (n_samples,), binary

    Returns
    -------
    aucs : ndarray, shape (n_models,)
    cov : ndarray, shape (n_models, n_models)
    """
    y = np.asarray(y).astype(int)
    positives = np.where(y == 1)[0]
    negatives = np.where(y == 0)[0]
    m, n = len(positives), len(negatives)

    ordered = scores[:, np.r_[positives, negatives]]
    tx = np.array([_midrank(row[:m]) for row in ordered])
    ty = np.array([_midrank(row[m:]) for row in ordered])
    tz = np.array([_midrank(row) for row in ordered])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(auc_a, auc_b, cov, i, j):
    """Two-sided p-value for AUC_i == AUC_j given the DeLong covariance."""
    variance = cov[i, i] + cov[j, j] - 2 * cov[i, j]
    if variance <= 0:
        return np.nan
    z = (auc_a - auc_b) / np.sqrt(variance)
    return float(2 * stats.norm.sf(abs(z)))


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    running_min = 1.0
    for rank, idx in enumerate(order[::-1]):
        running_min = min(running_min, p[idx] * n / (n - rank))
        q[idx] = running_min
    return q


def exact_sign_test(n_wins, n_trials):
    """Two-sided exact sign test under p = 0.5.

    Used for the feature-set comparison: with six architectures and six wins
    for ComParE_2016, this returns 0.031.
    """
    if n_trials == 0:
        return np.nan
    k = min(n_wins, n_trials - n_wins)
    tail = stats.binom.cdf(k, n_trials, 0.5)
    return float(min(1.0, 2 * tail))
