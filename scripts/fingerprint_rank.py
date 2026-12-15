#!/usr/bin/env python3
"""
fingerprint_rank.py - the rank of the residue fingerprint table.

A natural question is whether mapping twenty canonical amino acids to static
4,263-dimensional vectors gives a lookup table whose rank cannot exceed 20.
That is correct, and this script reports the exact figure rather than
arguing about it: the numerical rank, the singular spectrum, how many bits
are constant across the alphabet, and how many dimensions are needed to
reconstruct the table to a given tolerance.

The rank bound is a property of any fixed per-residue encoding, one-hot
included, and says nothing on its own about whether the representation is
useful; what it does bound is the number of linearly independent directions
available before positional encoding and the MHC-conditioned product.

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
    print("\nThe table is stored in 4,263 dimensions but spans at most 20, and "
          f"{const:,} of those\ncolumns carry no information at all. Reporting "
          "this directly is stronger than\nleaving the reader to compute it.")


if __name__ == "__main__":
    main()
