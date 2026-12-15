#!/usr/bin/env python3
"""
fingerprint_rank.py - rank and redundancy of the residue fingerprint table.

Each of the twenty canonical amino acids maps to one fixed vector, so the
lookup table is a 20 x FP_DIM matrix whose rank is bounded by 20. This
reports the numerical rank, the rank after centring, the singular spectrum,
how many bits are constant across the alphabet, and how many components are
needed to reach a given share of the variance.

The bound applies to the table itself, before positional encoding is added,
before the MHC-conditioned product is formed and before any fine-tuning.

Usage:  python scripts/fingerprint_rank.py [--tol 1e-10]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
from calfp.encoding.fingerprint_encoder import _FP_TABLE, FP_DIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-10)
    a = ap.parse_args()

    T = np.asarray(_FP_TABLE[:20], dtype=np.float64)     # 20 residues, pad row dropped
    print(f"fingerprint table: {T.shape[0]} residues x {T.shape[1]} bits "
          f"(FP_DIM = {FP_DIM})")

    r = np.linalg.matrix_rank(T, tol=a.tol)
    rc = np.linalg.matrix_rank(T - T.mean(0), tol=a.tol)
    print(f"\nnumerical rank                 : {r}   (upper bound {min(T.shape)})")
    print(f"rank after centring            : {rc}")
    print(f"full row rank                  : {r == T.shape[0]}")

    const = int((T.std(0) == 0).sum())
    print(f"\nbits constant across residues  : {const:,} ({const/T.shape[1]:.1%})")
    print(f"  always zero                  : {int((T.sum(0) == 0).sum()):,}")
    print(f"bits that vary                 : {T.shape[1]-const:,}")

    sv = np.linalg.svd(T - T.mean(0), compute_uv=False)
    var = sv**2 / (sv**2).sum()
    cum = np.cumsum(var)
    print(f"\nsingular values of the centred table (first 10):")
    print("  " + "  ".join(f"{s:.3f}" for s in sv[:10]))
    print(f"variance explained: PC1 {var[0]:.1%}, PC1-3 {cum[2]:.1%}, "
          f"PC1-5 {cum[4]:.1%}, PC1-10 {cum[9]:.1%}")
    for frac in (0.90, 0.95, 0.99):
        k = int(np.searchsorted(cum, frac) + 1)
        print(f"  {frac:.0%} of the variance needs {k} of {len(sv)} components")

    U = T / np.linalg.norm(T, axis=1, keepdims=True)
    off = ~np.eye(20, dtype=bool)
    print(f"\npairwise cosine between residues: mean {(U@U.T)[off].mean():.4f}, "
          f"min {(U@U.T)[off].min():.4f}, max {(U@U.T)[off].max():.4f}")
    print(f"\nThe table occupies {FP_DIM:,} dimensions but spans at most "
          f"{T.shape[0]}, and {const:,} of those\ncolumns are constant across the "
          "alphabet.")


if __name__ == "__main__":
    main()
