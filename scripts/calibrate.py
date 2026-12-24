#!/usr/bin/env python3
"""
calibrate.py - calibration metrics and reliability table.

Under heavy class imbalance a model can rank well while its probabilities are
wrong, so calibration belongs beside ROC-AUC and PR-AUC rather than in place
of either. This reports expected and maximum calibration error, the Brier
score and its skill against the base rate, and the binned reliability table
that shows where in the range the model is off.

Quantile binning is reported alongside equal-width binning because predictions
here occupy a narrow range, which leaves most equal-width bins empty.

Usage:
    python scripts/calibrate.py --truth data_real/el_test.csv \
        --pred predictions.csv [--bins 10]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import pandas as pd
from calfp import stats as cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--score_col", default="presentation_score")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out_table", default="reliability_table.csv")
    ap.add_argument("--out_summary", default="calibration_summary.csv")
    a = ap.parse_args()

    truth = pd.read_csv(a.truth)[["peptide", "allele", "label"]]
    pred = pd.read_csv(a.pred)
    if a.score_col not in pred.columns:
        raise SystemExit(f"--pred has no column {a.score_col!r}; it has "
                         f"{list(pred.columns)}")
    d = truth.merge(pred[["peptide", "allele", a.score_col]],
                    on=["peptide", "allele"], how="inner")
    if not len(d):
        raise SystemExit("no peptide-allele pair is present in both files")
    y = d.label.values.astype(int)
    s = d[a.score_col].values
    print(f"{len(d):,} pairs, base rate {y.mean():.4f}\n")

    rep, tab = cs.calibration_report(y, s, n_bins=a.bins)
    for k, v in rep.items():
        print(f"  {k:16s} {v:.4f}")
    print()
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    tab.to_csv(a.out_table, index=False)
    pd.DataFrame([rep]).to_csv(a.out_summary, index=False)
    print(f"\nWrote {a.out_table} and {a.out_summary}")

    worst = tab.loc[tab.gap.abs().idxmax()]
    if abs(worst.gap) > 0.05:
        direction = "under-confident" if worst.gap < 0 else "over-confident"
        print(f"\nThe model is {direction} in the bin {worst.lo:.2f}-{worst.hi:.2f}: it "
              f"predicts {worst.mean_pred:.3f}\nwhere {worst.observed:.3f} is observed over "
              f"{int(worst.n):,} pairs. Report this rather than the\nsummary alone, and "
              "consider post-hoc recalibration before the scores are used as\n"
              "probabilities.")


if __name__ == "__main__":
    main()
