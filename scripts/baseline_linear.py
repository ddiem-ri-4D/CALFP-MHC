#!/usr/bin/env python3
"""
baseline_linear.py - logistic regression on mean-pooled residue fingerprints.

The point of this script is to establish what the fingerprint representation
alone can do, with no positional encoding, no MHC-conditioned kernel, no
transformer and no contrastive pre-training. CALFP-MHC has to beat this
number for its architecture to be earning its complexity, and a reader can
reproduce it in under a minute.

Each peptide becomes the elementwise mean of its residue fingerprints; the
MHC does the same over its pseudo-sequence; the two are concatenated.

Usage:
    python scripts/baseline_linear.py \
        --train data_real/el_train_fold0.csv \
        --test  data_real/el_test.csv \
        [--sizes 7000 20000 50000 0]      # 0 means the whole training file
        [--informative_only] [--out baseline_scaling.csv]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

from calfp.encoding.fingerprint_encoder import _FP_TABLE
from calfp.data.train_data_utils import load_hla_library

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}


def build_table(informative_only):
    T = np.asarray(_FP_TABLE, dtype=np.float32)[:20]   # drop the pad row
    if informative_only:
        keep = T.std(0) > 0
        print(f"keeping {int(keep.sum())} of {T.shape[1]} bits that vary across residues")
        T = T[:, keep]
    return T


def featurise(df, T, lib):
    pep = np.stack([T[[IDX[c] for c in p if c in IDX]].mean(0) for p in df.peptide])
    mhc = np.stack([T[[IDX[c] for c in str(lib[a]) if c in IDX]].mean(0) for a in df.allele])
    return np.hstack([pep, mhc])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--sizes", type=int, nargs="+", default=[0])
    ap.add_argument("--informative_only", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="baseline_scaling.csv")
    a = ap.parse_args()

    lib = load_hla_library(a.hla_lib)
    T = build_table(a.informative_only)
    full = pd.read_csv(a.train)
    test = pd.read_csv(a.test)
    Xte, yte = featurise(test, T, lib), test.label.values.astype(int)
    print(f"train pool {len(full):,}   test {len(test):,}   prevalence {yte.mean():.4f}\n")
    print(f"{'n_train':>9s}  {'ROC-AUC':>8s}  {'PR-AUC':>8s}  {'secs':>5s}")

    rows = []
    for n in a.sizes:
        sub = full if (n == 0 or n >= len(full)) else full.sample(n, random_state=a.seed)
        t0 = time.time()
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, C=a.C))
        clf.fit(featurise(sub, T, lib), sub.label.values.astype(int))
        s = clf.predict_proba(Xte)[:, 1]
        roc, pr = roc_auc_score(yte, s), average_precision_score(yte, s)
        rows.append({"n_train": len(sub), "roc_auc": round(roc, 4), "pr_auc": round(pr, 4)})
        print(f"{len(sub):9,}  {roc:8.4f}  {pr:8.4f}  {time.time()-t0:5.0f}")

    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\nWrote {a.out}")
    print("Compare against the deep model scored on the same test file.")


if __name__ == "__main__":
    main()
