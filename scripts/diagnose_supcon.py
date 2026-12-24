#!/usr/bin/env python3
"""
diagnose_supcon.py - why supervised contrastive pre-training may not converge.

Run this whenever the SupCon loss refuses to fall. It reports four things:

  1. log(batch_size - 1), the loss of a batch whose embeddings are all
     equidistant. A SupCon loss sitting on this value means pre-training is
     doing nothing, however many epochs it runs.
  2. How much the fingerprint table varies across the twenty residues: the
     number of bits that are constant, and how much variance the leading
     principal components carry.
  3. Mean pairwise cosine between raw inputs and between encoder outputs on
     a real batch. Inputs that are nearly parallel leave contrastive
     learning very little gradient to work with.
  4. The same cosine after dropping constant bits and centring, which shows
     how much separation the representation could have.

Usage:
    python scripts/diagnose_supcon.py --val data_real/el_val_fold0.csv \
        [--checkpoint params_cv/paper_el_fold0__cv.params] [--batch 256]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, math
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from calfp.encoding.fingerprint_encoder import _FP_TABLE, FP_DIM
from calfp.data.train_data_utils import (LabeledPepMHCDataset, load_hla_library,
                                         read_labeled_file)


def offdiag(M):
    return M[~np.eye(len(M), dtype=bool)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train_batch", type=int, default=64,
                    help="the batch size used during pre-training")
    a = ap.parse_args()

    print("=" * 62)
    print("1. The floor of the SupCon loss")
    print("=" * 62)
    print(f"   log({a.train_batch - 1}) = {math.log(a.train_batch - 1):.5f}")
    print("   A SupCon loss resting here means every embedding is equidistant\n"
          "   from every other: pre-training is not separating the classes.\n")

    print("=" * 62)
    print("2. The fingerprint table")
    print("=" * 62)
    T = np.asarray(_FP_TABLE[:20], dtype=float)
    const = int((T.std(0) == 0).sum())
    print(f"   {T.shape[0]} residues x {FP_DIM} bits")
    print(f"   constant across all residues : {const:,} ({const/FP_DIM:.1%})")
    print(f"     always zero                : {int((T.sum(0) == 0).sum()):,}")
    print(f"   bits that vary               : {FP_DIM-const:,}")
    sv = np.linalg.svd(T - T.mean(0), compute_uv=False)
    var = sv**2 / (sv**2).sum()
    print(f"   variance explained: PC1 {var[0]:.1%}  PC1-3 {var[:3].sum():.1%}  "
          f"PC1-5 {var[:5].sum():.1%}")
    U = T / np.linalg.norm(T, axis=1, keepdims=True)
    print(f"   pairwise cosine between residues, raw: {offdiag(U @ U.T).mean():.4f}")
    Tv = T[:, T.std(0) > 0]
    C = Tv - Tv.mean(0)
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    print(f"   after dropping constant bits and centring: {offdiag(C @ C.T).mean():.4f}")
    print("   Note: on a linear model, dropping the constant bits does not change\n"
          "   accuracy. They cost memory, not signal.\n")

    print("=" * 62)
    print("3. A real batch")
    print("=" * 62)
    lib = load_hla_library(a.hla_lib)
    ds = LabeledPepMHCDataset(read_labeled_file(a.val).head(a.batch), lib)
    pep, mhc, lab = next(iter(DataLoader(ds, batch_size=a.batch, shuffle=False)))
    print(f"   batch {len(pep)}, positives {int(lab.sum())}")

    flat = F.normalize(pep.reshape(len(pep), -1).float(), dim=-1)
    cin = offdiag((flat @ flat.T).numpy())
    print(f"   raw input   pairwise cosine: mean {cin.mean():.4f}  min {cin.min():.4f}")

    if a.checkpoint:
        from calfp.models.paper_model import PaperCALFP
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        net = PaperCALFP(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        with torch.no_grad():
            g = net.encode(pep, mhc)
        gn = F.normalize(g, dim=-1)
        cg = offdiag((gn @ gn.T).numpy())
        print(f"   encoder out pairwise cosine: mean {cg.mean():.4f}  min {cg.min():.4f}")
        print(f"   per-feature std across the batch: mean {g.std(0).mean():.3e}")
        print("\n   If the encoder's cosine is close to the input's, the encoder is\n"
              "   not pulling the classes apart and more epochs will not help.")
    else:
        print("   (pass --checkpoint to compare the encoder output)")

    print("\n" + "=" * 62)
    print("Levers to try, in order of how cheap they are to test")
    print("=" * 62)
    print("   - raise --temperature above 0.07: inputs at cosine ~0.96 may need a")
    print("     softer temperature before the gradient is informative")
    print("   - raise --batch_size: SupCon needs negatives, and 64 is small")
    print("   - centre and scale the encoder input rather than min-max per column")
    print("   - check whether binary labels give SupCon enough to work with, since")
    print("     roughly half of each batch shares a label")


if __name__ == "__main__":
    main()
