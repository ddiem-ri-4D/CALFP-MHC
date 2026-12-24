#!/usr/bin/env python3
"""
make_allele_split.py - held-out-allele split.

A peptide-level split still lets the model see every allele during training,
so it measures interpolation across peptides, not generalisation to an
unseen allele. A natural question is whether allele-level splits as well. This script
holds out whole alleles: no allele in the test file appears anywhere in
training.

Held-out alleles are drawn across the frequency range by default. Pair
counts are very skewed here (1 to 12,157 pairs per allele), so holding out
the rarest first would leave only a couple of dozen alleles in training;
pass --by_rarity if that is what you want.

Usage:
    python scripts/make_allele_split.py --input data_real/el_test.csv \
        --extra data_real/el_train_fold0.csv --outdir data_real/allele_split \
        --test_frac 0.15
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, os
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True,
                    help="one or more label CSVs; they are concatenated")
    ap.add_argument("--outdir", default="data_real/allele_split")
    ap.add_argument("--test_frac", type=float, default=0.15,
                    help="target share of PAIRS held out, not of alleles")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--by_rarity", action="store_true",
                    help="hold out the rarest alleles first. Pair counts are "
                         "very skewed, so this leaves few alleles in training; "
                         "the default spreads the holdout across the range.")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in a.input], ignore_index=True)
    df = df.drop_duplicates(["peptide", "allele"]).reset_index(drop=True)
    counts = df.allele.value_counts()
    print(f"{len(df):,} pairs, {len(counts)} alleles")
    print(f"pairs per allele: min {counts.min():,}, median {int(counts.median()):,}, "
          f"max {counts.max():,}")

    rng = np.random.default_rng(a.seed)
    order = (counts.sort_values().index.tolist() if a.by_rarity
             else counts.sample(frac=1.0, random_state=a.seed).index.tolist())

    def take(order, frac, used):
        want, got, picked = frac * len(df), 0, []
        for al in order:
            if al in used:
                continue
            picked.append(al); got += counts[al]
            if got >= want:
                break
        return picked

    test_al = take(order, a.test_frac, set())
    val_al = take(order, a.val_frac, set(test_al))
    train_al = [x for x in counts.index if x not in set(test_al) | set(val_al)]

    os.makedirs(a.outdir, exist_ok=True)
    parts = {}
    for name, alleles in (("train", train_al), ("val", val_al), ("test", test_al)):
        sub = df[df.allele.isin(alleles)]
        sub.to_csv(f"{a.outdir}/{name}.csv", index=False)
        parts[name] = (sub, alleles)
        lab = sub.label
        extra = f"positive rate {lab.mean():.1%}" if set(lab.unique()) <= {0, 1} \
                else f"mean target {lab.mean():.3f}"
        print(f"  {name:5s}: {len(sub):>7,} pairs  {len(alleles):>3d} alleles  {extra}")

    print("\nallele disjointness (must all be 0):")
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        n = len(set(parts[x][1]) & set(parts[y][1]))
        print(f"  {x} n {y}: {n}")
    print("\nNote: peptides may recur across these files by construction. Report "
          "this split\nalongside the peptide-grouped one; they answer different "
          "questions.")


if __name__ == "__main__":
    main()
