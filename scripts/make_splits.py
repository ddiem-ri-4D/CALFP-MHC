#!/usr/bin/env python3
"""
make_splits.py - peptide-grouped folds plus a held-out set.

Every pair sharing a peptide goes to the same fold, so no peptide can appear
on both sides of any comparison. A fraction of peptides is held out first and
never used for training or validation; the rest are dealt round-robin into
five folds.

The fold files are regenerated from the source CSV rather than distributed,
because they are five near-copies of the same data. The assignment is a
function of the seed, so the same command reproduces the same split.

Usage:
    python scripts/make_splits.py --input data_calfp/mhci_all.csv \
        --outdir data_calfp/mhci [--folds 5] [--test_frac 0.15] [--seed 0]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, os
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = pd.read_csv(a.input)
    peps = np.array(sorted(d.peptide.unique()), dtype=object)
    n0 = len(peps)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(peps)
    assert len(peps) == n0 == len(set(peps)), "shuffle changed the peptide set"

    n_test = int(a.test_frac * n0)
    assign = {p: -1 for p in peps[:n_test]}
    assign.update({p: i % a.folds for i, p in enumerate(peps[n_test:])})
    d["split"] = d.peptide.map(assign)
    assert d.split.notna().all()

    os.makedirs(a.outdir, exist_ok=True)
    cols = ["peptide", "allele", "label"]
    d.loc[d.split == -1, cols].to_csv(f"{a.outdir}/test.csv", index=False)
    for k in range(a.folds):
        d.loc[(d.split != -1) & (d.split != k), cols].to_csv(
            f"{a.outdir}/train_fold{k}.csv", index=False)
        d.loc[d.split == k, cols].to_csv(f"{a.outdir}/val_fold{k}.csv", index=False)

    P = lambda f: set(pd.read_csv(f"{a.outdir}/{f}").peptide)
    test = P("test.csv")
    print(f"{len(d):,} pairs, {n0:,} peptides, {d.allele.nunique()} alleles, "
          f"positive rate {d.label.mean():.3f}")
    ok = True
    for k in range(a.folds):
        tr, va = P(f"train_fold{k}.csv"), P(f"val_fold{k}.csv")
        bad = (len(tr & va), len(tr & test), len(va & test))
        ok &= bad == (0, 0, 0)
        print(f"  fold {k}: train {len(tr):>7,} / val {len(va):>7,} peptides   "
              f"train∩val {bad[0]}  train∩test {bad[1]}  val∩test {bad[2]}")
    cover = set().union(*[P(f"val_fold{k}.csv") for k in range(a.folds)]) | test
    print(f"  held out: {int((d.split == -1).sum()):,} pairs")
    print(f"  validation folds and test cover {len(cover):,} of {n0:,} peptides")
    print("ALL CHECKS PASSED" if ok and cover == set(peps) else "CHECK FAILED")


if __name__ == "__main__":
    main()
