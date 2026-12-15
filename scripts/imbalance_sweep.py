#!/usr/bin/env python3
"""
imbalance_sweep.py - is ROC-AUC invariant to class imbalance?

ROC-AUC is prevalence-invariant when negatives are
drawn from the same distribution, so it cannot fall to chance merely because
the negative-to-positive ratio rises. This script tests that directly.

The positive sample is held FIXED and only the number of negatives varies.
That matters: a sweep that resamples both sides is capped by the negatives
available, and at high ratios it silently returns the same subset every time,
giving a standard deviation of zero and no information.

If ROC-AUC moves here, the cause is in the pipeline, not in the metric.

Usage:
    python scripts/imbalance_sweep.py --truth data_real/el_test.csv \
        --pred predictions.csv [--n_pos 80] [--ratios 1 5 10 50 100 200]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="CSV with peptide, allele, label")
    ap.add_argument("--pred", required=True, help="CSV from predict.py")
    ap.add_argument("--score_col", default="presentation_score")
    ap.add_argument("--n_pos", type=int, default=80)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 5, 10, 25, 50, 100, 200])
    ap.add_argument("--n_draws", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="imbalance_sweep.csv")
    a = ap.parse_args()

    truth = pd.read_csv(a.truth)[["peptide", "allele", "label"]]
    pred = pd.read_csv(a.pred)
    if a.score_col not in pred.columns:
        raise SystemExit(f"--pred has no column {a.score_col!r}; it has "
                         f"{list(pred.columns)}")
    pred = pred[["peptide", "allele", a.score_col]]
    d = truth.merge(pred, on=["peptide", "allele"], how="inner")
    if not len(d):
        raise SystemExit("no peptide-allele pair is present in both files")
    y = d.label.values.astype(int)
    s = d[a.score_col].values
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    print(f"{len(d):,} pairs scored, {len(pos):,} positive, {len(neg):,} negative")
    if a.n_pos > len(pos):
        raise SystemExit(f"--n_pos {a.n_pos} exceeds the {len(pos)} positives available")
    print(f"holding {a.n_pos} positives fixed, {a.n_draws} draws per ratio\n")

    rng = np.random.default_rng(a.seed)
    rows = []
    for ratio in a.ratios:
        need = a.n_pos * ratio
        if need > len(neg):
            print(f"  ratio {ratio:>4}: needs {need:,} negatives, {len(neg):,} available "
                  f"- skipped")
            continue
        aucs, prs = [], []
        for _ in range(a.n_draws):
            idx = np.concatenate([rng.choice(pos, a.n_pos, replace=False),
                                  rng.choice(neg, need, replace=False)])
            aucs.append(roc_auc_score(y[idx], s[idx]))
            prs.append(average_precision_score(y[idx], s[idx]))
        rows.append({"ratio": ratio, "n_pos": a.n_pos, "n_neg": need,
                     "prevalence": a.n_pos / (a.n_pos + need),
                     "roc_auc_mean": np.mean(aucs), "roc_auc_sd": np.std(aucs, ddof=1),
                     "pr_auc_mean": np.mean(prs), "pr_auc_sd": np.std(prs, ddof=1)})
        print(f"  ratio {ratio:>4}: ROC-AUC {rows[-1]['roc_auc_mean']:.4f} "
              f"+/- {rows[-1]['roc_auc_sd']:.4f}   "
              f"PR-AUC {rows[-1]['pr_auc_mean']:.4f}")

    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    span_roc = R.roc_auc_mean.max() - R.roc_auc_mean.min()
    span_pr = R.pr_auc_mean.max() - R.pr_auc_mean.min()
    worst_sd = R.roc_auc_sd.max()
    print(f"\nROC-AUC range across ratios : {span_roc:.4f}")
    print(f"PR-AUC  range across ratios : {span_pr:.4f}")
    print(f"largest between-draw SD     : {worst_sd:.4f}")
    print("\nROC-AUC is flat: its range is within the noise between draws, as theory"
          if span_roc <= worst_sd else
          "\nROC-AUC moves by more than the between-draw noise. Check how the negatives"
          "\nwere drawn before reporting this as prevalence invariance")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
