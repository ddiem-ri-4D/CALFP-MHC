"""
calfp_stats.py
--------------
Statistics for peptide-MHC benchmarking: ROC-AUC, PR-AUC, confidence intervals
and DeLong tests for correlated ROC curves.

Requires: numpy, scipy, pandas, scikit-learn.

Usage:
    from calfp_stats import compare_predictors
    res = compare_predictors(y_true, {"CALFP-MHC": s1, "NetMHCpan": s2})
    print(res["per_model"]); print(res["pairwise"])
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score


# ---------------------------------------------------------------------------
# Fast DeLong (Sun and Xu, IEEE Signal Processing Letters, 2014): covariance of
# several ROC curves evaluated on the same samples.
# ---------------------------------------------------------------------------

def _midrank(x: np.ndarray) -> np.ndarray:
    """Midranks, which handle ties. Required for correctness when scores
    contain repeated values, as rounded percentile ranks often do."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_cov(y_true: np.ndarray, scores: np.ndarray):
    """
    Args:
        y_true: (N,) array of 0/1 labels.
        scores: (K, N) scores for K models on the same N samples. Higher must
                mean more positive; reorient percentile ranks beforehand.
    Returns:
        aucs: (K,) AUC per model.
        cov:  (K, K) covariance matrix of those AUCs.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))

    order = np.argsort(-y_true, kind="mergesort")
    y, s = y_true[order], scores[:, order]
    m = int(y.sum())
    n = len(y) - m
    if m == 0 or n == 0:
        raise ValueError("Both positive and negative samples are required.")

    pos, neg = s[:, :m], s[:, m:]
    k = s.shape[0]

    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(s[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def delong_test(y_true, score_a, score_b):
    """DeLong test for two models on the same samples.
    Returns (auc_a, auc_b, z, two-sided p)."""
    aucs, cov = delong_cov(y_true, np.vstack([score_a, score_b]))
    L = np.array([1.0, -1.0])
    var = float(L @ cov @ L)
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    return float(aucs[0]), float(aucs[1]), z, 2.0 * stats.norm.sf(abs(z))


def delong_ci(y_true, score, alpha: float = 0.05):
    """Analytic DeLong confidence interval for a single AUC."""
    aucs, cov = delong_cov(y_true, np.atleast_2d(score))
    se = float(np.sqrt(cov[0, 0]))
    zc = stats.norm.ppf(1 - alpha / 2)
    lo, hi = aucs[0] - zc * se, aucs[0] + zc * se
    return float(aucs[0]), float(np.clip(lo, 0, 1)), float(np.clip(hi, 0, 1))


def bootstrap_ci(y_true, score, metric="pr_auc", n_boot=2000, alpha=0.05, seed=0):
    """Stratified bootstrap interval, resampling positives and negatives
    separately so the class ratio is preserved."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    fn = average_precision_score if metric == "pr_auc" else roc_auc_score

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)

    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        try:
            vals.append(fn(y_true[idx], score[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals)
    point = fn(y_true, score)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def _bh(pvals):
    """Benjamini-Hochberg false discovery rate adjustment."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        r = n - rank
        prev = min(prev, p[i] * n / r)
        adj[i] = prev
    return np.clip(adj, 0, 1)


def compare_predictors(y_true, score_dict, reference=None,
                       n_boot=2000, seed=0, baseline_prevalence=True):
    """
    Compare several predictors evaluated on the same samples.

    Args:
        y_true:     (N,) array of 0/1 labels.
        score_dict: mapping of model name to score array, oriented so that
                    higher means more positive.
        reference:  model used as the DeLong reference; defaults to the first.
    Returns:
        dict with "per_model" and "pairwise" DataFrames.
    """
    y_true = np.asarray(y_true).astype(int)
    names = list(score_dict)
    reference = reference or names[0]
    prev = y_true.mean()

    rows = []
    for nm in names:
        s = np.asarray(score_dict[nm], dtype=float)
        auc, auc_lo, auc_hi = delong_ci(y_true, s)
        pr, pr_lo, pr_hi = bootstrap_ci(y_true, s, "pr_auc", n_boot, seed=seed)
        rows.append(dict(
            model=nm, n=len(y_true), n_pos=int(y_true.sum()),
            roc_auc=auc, roc_auc_lo=auc_lo, roc_auc_hi=auc_hi,
            pr_auc=pr, pr_auc_lo=pr_lo, pr_auc_hi=pr_hi,
            # A random predictor attains PR-AUC equal to the prevalence, so it
            # is reported alongside for interpretation.
            pr_auc_baseline=prev if baseline_prevalence else np.nan,
            pr_auc_gain=pr - prev,
        ))
    per_model = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)

    pw = []
    for nm in names:
        if nm == reference:
            continue
        a, b, z, p = delong_test(y_true, score_dict[reference], score_dict[nm])
        pw.append(dict(model_a=reference, model_b=nm, auc_a=a, auc_b=b,
                       delta_auc=a - b, z=z, p_delong=p))
    pairwise = pd.DataFrame(pw)
    if len(pairwise):
        pairwise["p_delong_BH"] = _bh(pairwise["p_delong"].values)
        pairwise["signif"] = pd.cut(
            pairwise["p_delong_BH"],
            bins=[-1, 1e-3, 1e-2, 5e-2, 2.0],
            labels=["***", "**", "*", "ns"],
        )
    return {"per_model": per_model, "pairwise": pairwise}


def imbalance_sweep(y_true, score_dict, ratios=(1, 5, 10, 50, 100, 200),
                    n_rep=20, seed=0):
    """
    Measure how ROC-AUC and PR-AUC respond to the negative-to-positive ratio.

    All positives are retained and negatives are subsampled at each ratio,
    repeated n_rep times. Under random subsampling from the same distribution
    ROC-AUC is prevalence-invariant, so a ROC-AUC that varies with the ratio
    indicates a scoring problem rather than an effect of imbalance.
    """
    y_true = np.asarray(y_true).astype(int)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)

    out = []
    for r in ratios:
        n_neg = min(len(neg), int(r * len(pos)))
        for rep in range(n_rep):
            sel = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
            yy = y_true[sel]
            for nm, s in score_dict.items():
                ss = np.asarray(s, dtype=float)[sel]
                out.append(dict(ratio=r, rep=rep, model=nm,
                                roc_auc=roc_auc_score(yy, ss),
                                pr_auc=average_precision_score(yy, ss)))
    df = pd.DataFrame(out)
    return (df.groupby(["model", "ratio"])[["roc_auc", "pr_auc"]]
              .agg(["mean", "std"]).round(4).reset_index())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n_pos, n_neg = 300, 3000
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)].astype(int)
    latent = np.r_[rng.normal(1.3, 1, n_pos), rng.normal(0, 1, n_neg)]
    good = latent + rng.normal(0, 0.3, len(y))
    weak = latent * 0.45 + rng.normal(0, 1.0, len(y))
    noise = rng.normal(0, 1, len(y))

    res = compare_predictors(y, {"good": good, "weak": weak, "noise": noise},
                             n_boot=500)
    print(res["per_model"].to_string(index=False), "\n")
    print(res["pairwise"].to_string(index=False), "\n")
    print("Imbalance sweep:")
    print(imbalance_sweep(y, {"good": good, "weak": weak},
                          ratios=(1, 5, 10), n_rep=5).to_string(index=False))
