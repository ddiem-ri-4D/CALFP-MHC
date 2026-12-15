#!/usr/bin/env python3
"""
toplist_metrics.py - precision and enrichment at the top of the ranked list.

ROC-AUC does not move with prevalence, so it cannot say how a model behaves in
a screen where binders are rare. This reports what a user actually experiences:
how many of the top-ranked candidates are real, and how much better that is
than picking at random.

Precision at a fixed depth is NOT comparable across studies, because it rises
and falls with the positive-to-negative ratio of the evaluation set. A
precision of 0.99 on a balanced set and one of 0.02 on a 1-in-1000 screen can
come from the same model. Enrichment over random selection is the figure that
transfers, and it is what this script leads with.

The script therefore sweeps prevalence rather than reporting one number:
positives are subsampled against the full negative pool so that the ratio
varies while the model and its scores do not.

Usage:
    python scripts/toplist_metrics.py --truth data_calfp/mhci/test.csv \
        --pred predictions.csv [--prevalences 0.5 0.1 0.01 0.001] \
        [--depths 0.005 0.02] [--draws 20]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--score_col", default="presentation_score")
    ap.add_argument("--prevalences", type=float, nargs="+",
                    default=[0.5, 0.1, 0.01, 0.001])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.005, 0.02])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="", help="name for this split in the output")
    ap.add_argument("--out", default="toplist_metrics.csv")
    a = ap.parse_args()

    truth = pd.read_csv(a.truth)[["peptide", "allele", "label"]]
    pred = pd.read_csv(a.pred)
    if a.score_col not in pred.columns:
        raise SystemExit(f"--pred has no column {a.score_col!r}; it has {list(pred.columns)}")
    d = truth.merge(pred[["peptide", "allele", a.score_col]], on=["peptide", "allele"],
                    how="inner")
    if not len(d):
        raise SystemExit("no peptide-allele pair is present in both files")
    y = d.label.values.astype(int)
    s = d[a.score_col].values
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    print(f"{len(d):,} pairs scored, {len(pos):,} positive, {len(neg):,} negative")
    print(f"ROC-AUC on the set as given: {roc_auc_score(y, s):.4f}\n")

    rng = np.random.default_rng(a.seed)
    rows = []
    head = "  " + f"{'prevalence':>11s} {'n_pos':>7s}" + "".join(
        f" {'prec@'+format(dp,'.1%'):>11s} {'lift':>6s}" for dp in a.depths)
    print(head)
    for prev in a.prevalences:
        n_pos = int(round(prev * len(neg) / (1 - prev)))
        n_pos = max(10, min(n_pos, len(pos)))
        got = {dp: [] for dp in a.depths}
        for _ in range(a.draws):
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False), neg])
            ys = y[idx][np.argsort(-s[idx])]
            for dp in a.depths:
                got[dp].append(ys[:max(1, int(dp * len(ys)))].mean())
        base = n_pos / (n_pos + len(neg))
        row = {"split": a.label or "set", "prevalence": round(base, 6), "n_pos": n_pos,
               "n_neg": len(neg)}
        line = f"  {base:11.5f} {n_pos:7,}"
        for dp in a.depths:
            m = float(np.mean(got[dp]))
            row[f"prec_top{dp:g}"] = round(m, 4)
            row[f"lift_top{dp:g}"] = round(m / base, 2)
            line += f" {m:11.4f} {m/base:6.1f}"
        rows.append(row)
        print(line)

    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\nWrote {a.out}")
    print("Report the enrichment column, and give the prevalence beside any precision:\n"
          "a precision quoted without its prevalence cannot be interpreted.")


if __name__ == "__main__":
    main()
