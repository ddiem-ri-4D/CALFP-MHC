"""
preflight.py
------------
Validates a dataset before a training job is submitted, so that a malformed
split is caught in minutes rather than after days of GPU time.

Checks performed:
  1. Required columns, missing values, invalid peptides.
  2. Whether every allele has a pseudo-sequence in HLA_library.csv.
  3. Peptide length distribution against the declared range.
  4. Label balance in each split.
  5. Exact peptide overlap between train and val/test.
  6. Exact peptide overlap between train and held-out experimental sets.
  7. Sequence-identity clusters at or above a threshold (default 90%) shared
     between train and the held-out sets.

Example:
    python scripts/preflight.py \
        --train data/el_train_fold0.csv \
        --val   data/el_val_fold0.csv \
        --holdout data/tesla.csv data/msms_class1.csv \
        --identity 0.9
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
from collections import Counter

import numpy as np
import pandas as pd

VALID = set('ACDEFGHIKLMNPQRSTVWY')
FAIL, WARN = [], []


def read(path):
    if path.endswith('.parquet'):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep=None, engine='python')


def check_basic(df, name, require_label=True):
    need = {'peptide', 'allele'} | ({'label'} if require_label else set())
    missing = need - set(df.columns)
    if missing:
        FAIL.append(f'[{name}] missing columns: {sorted(missing)}')
        return
    n_na = int(df[sorted(need)].isna().any(axis=1).sum())
    if n_na:
        FAIL.append(f'[{name}] {n_na} rows have missing values in required columns')
    bad = [p for p in df['peptide'].astype(str)
           if set(p.upper()) - VALID or not (7 <= len(p) <= 25)]
    if bad:
        FAIL.append(f'[{name}] {len(bad)} invalid peptides, for example {bad[:3]}')
    print(f'[{name}] {len(df):,} rows')


def check_alleles(df, name, hla_path):
    lib = pd.read_csv(hla_path)
    known = set(lib['Allele Name'])
    unknown = sorted(set(df['allele'].astype(str)) - known)
    if unknown:
        FAIL.append(f'[{name}] {len(unknown)} alleles absent from the HLA library, '
                    f'for example {unknown[:5]}')
    else:
        print(f'[{name}] all {df["allele"].nunique()} alleles have a pseudo-sequence')


def check_lengths(df, name, lo, hi):
    lens = df['peptide'].astype(str).str.len()
    out = int(((lens < lo) | (lens > hi)).sum())
    print(f'[{name}] peptide length: min={lens.min()} max={lens.max()} '
          f'median={int(lens.median())}')
    if out:
        WARN.append(f'[{name}] {out:,} peptides fall outside the declared range '
                    f'{lo}-{hi}')


def check_balance(df, name):
    if 'label' not in df.columns:
        return
    c = Counter(df['label'].astype(int))
    pos, neg = c.get(1, 0), c.get(0, 0)
    ratio = (neg / pos) if pos else float('inf')
    print(f'[{name}] positive={pos:,}  negative={neg:,}  neg:pos = {ratio:.1f}:1')
    if pos == 0 or neg == 0:
        FAIL.append(f'[{name}] only one class present; stage 1 would skip every batch')
    elif ratio > 3 and name.startswith('train'):
        WARN.append(f'[{name}] training set is imbalanced at {ratio:.1f}:1, which '
                    f'does not match a class-balanced training set')


def check_leakage(tr, other, name):
    a = set(tr['peptide'].astype(str))
    b = set(other['peptide'].astype(str))
    ov = a & b
    pct = 100 * len(ov) / max(len(b), 1)
    msg = (f'[leak] train and {name} share {len(ov):,} identical peptides '
           f'({pct:.2f}% of {name})')
    print(msg)
    if ov:
        (FAIL if pct > 1 else WARN).append(
            msg + '; remove them to keep the peptide-level split strict')


def _encode(peps):
    """Return an (n, L) uint8 array for peptides of equal length."""
    return np.frombuffer(''.join(peps).encode(), dtype=np.uint8).reshape(len(peps), -1)


def check_identity(tr, te, name, thr, max_pairs=4_000_000):
    """
    Report held-out peptides having a train peptide at or above the identity
    threshold. Comparison is alignment-free within equal-length groups.
    """
    tr_p = sorted(set(tr['peptide'].astype(str)))
    te_p = sorted(set(te['peptide'].astype(str)))
    by_len_tr, by_len_te = {}, {}
    for p in tr_p:
        by_len_tr.setdefault(len(p), []).append(p)
    for p in te_p:
        by_len_te.setdefault(len(p), []).append(p)

    budget = sum(len(by_len_tr.get(L, [])) * len(v) for L, v in by_len_te.items())
    if budget > max_pairs:
        fa = f'{name}_for_cdhit.fasta'
        with open(fa, 'w') as f:
            for i, p in enumerate(tr_p + te_p):
                f.write(f'>{i}\n{p}\n')
        WARN.append(
            f'[identity] {budget:,} pairs would have to be compared, which is too '
            f'many to do here. Wrote {fa}; run '
            f'cd-hit -i {fa} -o {name}_c{int(thr*100)} -c {thr} -n 2 -l 5, '
            f'or mmseqs easy-cluster --min-seq-id {thr}')
        return

    hits = 0
    for L, te_list in by_len_te.items():
        tr_list = by_len_tr.get(L, [])
        if not tr_list:
            continue
        A, B = _encode(tr_list), _encode(te_list)
        need = int(np.ceil(thr * L))
        for i in range(0, len(B), 512):
            blk = B[i:i + 512]
            same = (A[None, :, :] == blk[:, None, :]).sum(-1)
            hits += int((same >= need).any(axis=1).sum())
    pct = 100 * hits / max(len(te_p), 1)
    msg = (f'[identity] {hits:,} of {len(te_p):,} peptides in {name} have a train '
           f'peptide at >= {thr:.0%} identity ({pct:.2f}%)')
    print(msg)
    if pct > 5:
        WARN.append(msg + '; consider clustering the splits at this threshold')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--test', default=None)
    ap.add_argument('--holdout', nargs='*', default=[],
                    help='Held-out experimental sets to check for overlap.')
    ap.add_argument('--hla_lib', default='resources/HLA_library.csv')
    ap.add_argument('--len_min', type=int, default=8)
    ap.add_argument('--len_max', type=int, default=18)
    ap.add_argument('--identity', type=float, default=0.9)
    a = ap.parse_args()

    tr, va = read(a.train), read(a.val)
    sets = {'train': tr, 'val': va}
    if a.test:
        sets['test'] = read(a.test)

    print('=' * 72)
    for nm, df in sets.items():
        check_basic(df, nm)
        check_alleles(df, nm, a.hla_lib)
        check_lengths(df, nm, a.len_min, a.len_max)
        check_balance(df, nm)
        print('-' * 72)

    for nm, df in sets.items():
        if nm != 'train':
            check_leakage(tr, df, nm)
            check_identity(tr, df, nm, a.identity)

    for path in a.holdout:
        h = read(path)
        nm = os.path.splitext(os.path.basename(path))[0]
        check_basic(h, nm, require_label=False)
        check_leakage(tr, h, nm)
        check_identity(tr, h, nm, a.identity)

    print('=' * 72)
    for w in WARN:
        print('WARNING  ' + w)
    for f in FAIL:
        print('ERROR    ' + f)
    print('=' * 72)
    if FAIL:
        print(f'FAILED: {len(FAIL)} error(s) must be fixed before training.')
        sys.exit(1)
    print(f'PASSED with {len(WARN)} warning(s). Ready to submit a training job.')


if __name__ == '__main__':
    import os, sys
    main()
