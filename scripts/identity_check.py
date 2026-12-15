#!/usr/bin/env python3
"""
identity_check.py - sequence identity between training and held-out peptides.

Splitting on exact peptide still allows near-duplicates across the boundary:
ACDEFGHIK and ACDEFGHIL are different strings that differ at one position.
This measures, for every held-out peptide, its highest identity to any
training peptide, and reports the distribution.

Identity is ungapped and length-matched: two peptides are compared only when
they have the same length, and identity is the fraction of agreeing
positions. For a gapped definition, write the FASTA with --fasta and cluster
with cd-hit or mmseqs.

Usage:
    python scripts/identity_check.py --train TRAIN.csv --test TEST.csv \
        [--threshold 0.9] [--fasta peptides.fa]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np, pandas as pd


def encode_by_length(peptides):
    """{length: (array of uint8 codes, list of peptides)}"""
    out = {}
    for p in peptides:
        out.setdefault(len(p), []).append(p)
    return {L: (np.frombuffer("".join(ps).encode(), dtype=np.uint8).reshape(len(ps), L), ps)
            for L, ps in out.items()}


def max_identity(test_pep, train_pep, threshold, chunk=512):
    """For each test peptide, its highest identity to any training peptide."""
    te, tr = encode_by_length(test_pep), encode_by_length(train_pep)
    best = {}
    for L, (A, pa) in te.items():
        if L not in tr:
            for p in pa:
                best[p] = 0.0
            continue
        B = tr[L][0]
        for i in range(0, len(A), chunk):
            blk = A[i:i+chunk]
            # matches[j, k] = positions where test j equals training k
            m = (blk[:, None, :] == B[None, :, :]).sum(axis=2) / L
            mx = m.max(axis=1)
            for j, p in enumerate(pa[i:i+chunk]):
                best[p] = float(mx[j])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--fasta", default=None,
                    help="also write every peptide as FASTA, for cd-hit or mmseqs")
    ap.add_argument("--out", default="identity_check.csv")
    a = ap.parse_args()

    tr = sorted(set(pd.read_csv(a.train).peptide.astype(str)))
    te = sorted(set(pd.read_csv(a.test).peptide.astype(str)))
    print(f"training peptides {len(tr):,}, held-out peptides {len(te):,}")
    print(f"exact overlap: {len(set(tr) & set(te)):,}\n")

    best = max_identity(te, tr, a.threshold)
    v = np.array([best[p] for p in te])
    over = int((v >= a.threshold).sum())
    print(f"held-out peptides with identity >= {a.threshold:.0%} to a training "
          f"peptide: {over:,} ({over/len(te):.2%})")
    for thr in (1.0, 0.95, 0.9, 0.8, 0.7):
        n = int((v >= thr).sum())
        print(f"  >= {thr:.0%}: {n:>6,} ({n/len(te):6.2%})")
    print(f"\nmean highest identity to training: {v.mean():.3f}")

    pd.DataFrame({"peptide": te, "max_identity_to_train": v}).to_csv(a.out, index=False)
    print(f"Wrote {a.out}")

    if a.fasta:
        with open(a.fasta, "w") as fh:
            for i, p in enumerate(tr):
                fh.write(f">train_{i}\n{p}\n")
            for i, p in enumerate(te):
                fh.write(f">test_{i}\n{p}\n")
        print(f"Wrote {a.fasta}; for a gapped check run:")
        print(f"  cd-hit -i {a.fasta} -o clusters -c {a.threshold} -n 2 -l 5 -d 0")

    if over:
        print("\nRemoving these peptides gives a stricter evaluation; keeping them "
              "is reasonable\nif stated, since near-duplicate peptides are intrinsic to "
              "the source databases\nand excluding them changes what the benchmark "
              "measures.")


if __name__ == "__main__":
    main()
