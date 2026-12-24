#!/usr/bin/env python3
"""
make_ba_data.py - turn IC50 measurements into the affinity-head training files.

The eluted-ligand data carries binary labels. The affinity head regresses onto
a continuous target, so it needs the IC50 measurements transformed onto [0, 1]
by the usual convention:

    y = 1 - log10(clip(IC50, 1, 50000)) / log10(50000)

so that 1 nM maps to 1.0 and 50,000 nM to 0.0, and a lower IC50 means a
stronger binder. train_paper.py --head ba reads this as the 'label' column and
derives the binary label it needs for contrastive pre-training by splitting at
the median, so no separate binary column is required.

Splits are grouped by peptide: every pair sharing a peptide goes to the same
side, so no peptide appears in both training and evaluation.

Usage:
  python3 scripts/make_ba_data.py --input binding_data.txt --outdir data_real

Column names are detected and printed; check them before training. Inequality
measurements (">50000", "<10") are dropped by default because a censored value
is not a measurement of the affinity, only a bound on it.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
import pandas as pd

PEP = ("peptide", "sequence", "pep", "Peptide", "Sequence")
ALL = ("allele", "mhc", "hla", "Allele", "MHC", "HLA")
VAL = ("ic50", "measurement", "meas", "affinity", "value", "IC50",
       "measurement_value", "quantitative_measurement")


def pick(df, names, what):
    for n in names:
        if n in df.columns:
            return n
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise SystemExit(f"cannot find the {what} column; looked for {names}, "
                     f"found {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+",
                    help="one or more IC50 files (csv or tab separated)")
    ap.add_argument("--outdir", default="data_real")
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_censored", action="store_true",
                    help="keep '>' and '<' measurements, clipped to the bound")
    ap.add_argument("--prefix", default="ba")
    a = ap.parse_args()

    frames = []
    for path in a.input:
        if not _os.path.isfile(path):
            raise SystemExit(f"missing: {path}")
        first = open(path).readline()
        sep = "\t" if first.count("\t") > 0 else ","
        # A header row is text in every field. The IEDB exports come both ways:
        # binding_data.txt carries one, binding_data_train.txt does not, and
        # read_csv would silently turn that file's first measurement into a
        # column name and lose the row.
        fields = [f.strip() for f in first.rstrip("\n").split(sep)]
        def _numeric(s):
            try:
                float(s.lstrip("><"))
                return True
            except ValueError:
                return False
        has_header = not any(_numeric(f) for f in fields)
        if has_header:
            d = pd.read_csv(path, sep=sep)
        else:
            # the NetMHCpan/IEDB layout, in this order
            cols = ["species", "mhc", "peptide_length", "sequence",
                    "inequality", "meas"]
            d = pd.read_csv(path, sep=sep, header=None)
            if d.shape[1] < len(cols):
                raise SystemExit(
                    f"{path}: no header row and only {d.shape[1]} columns; "
                    f"expected at least {len(cols)} "
                    f"({', '.join(cols)}). Add a header row naming them.")
            d.columns = cols + [f"col{i}" for i in range(len(cols), d.shape[1])]
            print(f"  {path}: no header row; read as {', '.join(cols)}")
        print(f"{path}: {len(d):,} rows, separator {sep!r}"
              f"{'' if has_header else ' (no header)'}")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    cp, ca, cv = pick(df, PEP, "peptide"), pick(df, ALL, "allele"), pick(df, VAL, "IC50")
    print(f"\nusing columns: peptide={cp!r}  allele={ca!r}  IC50={cv!r}")

    raw = df[cv].astype(str).str.strip()
    # The bound can sit either on the value (">50000") or in a column of its
    # own, which is how the IEDB exports carry it. Missing the column would let
    # every bound through as if it were a measurement.
    ineq = None
    for n in ("inequality", "Inequality", "operator", "qualifier", "relation"):
        if n in df.columns:
            ineq = n
            break
    if ineq is not None:
        marks = df[ineq].astype(str).str.strip()
        print(f"  inequality column {ineq!r}: " +
              ", ".join(f"{k} {v:,}" for k, v in marks.value_counts().items()))
        censored = raw.str.startswith((">", "<")) | marks.isin([">", "<", ">=", "<="])
    else:
        censored = raw.str.startswith((">", "<"))
    if censored.any():
        if a.keep_censored:
            print(f"  {int(censored.sum()):,} censored measurements kept, "
                  f"clipped to their bound")
            raw = raw.str.lstrip("><")
        else:
            print(f"  {int(censored.sum()):,} censored measurements dropped "
                  f"(a bound is not a measurement; --keep_censored overrides)")
            df, raw = df[~censored], raw[~censored]
    ic50 = pd.to_numeric(raw, errors="coerce")
    bad = ic50.isna()
    if bad.any():
        print(f"  {int(bad.sum()):,} rows with an unparseable value dropped")
        df, ic50 = df[~bad], ic50[~bad]

    y = 1.0 - np.log10(np.clip(ic50.to_numpy(float), 1.0, 50000.0)) / np.log10(50000.0)
    out = pd.DataFrame({"peptide": df[cp].astype(str).str.strip().str.upper(),
                        "allele": df[ca].astype(str).str.strip(),
                        "label": np.clip(y, 0.0, 1.0)})

    lib = pd.read_csv(a.hla_lib)
    lib.columns = [c.strip() for c in lib.columns]
    known = set(lib["Allele Name"])
    def norm(s):
        return s if s in known else ("HLA-" + s if "HLA-" + s in known else s)
    out["allele"] = out.allele.map(norm)
    miss = ~out.allele.isin(known)
    if miss.any():
        print(f"  {int(miss.sum()):,} pairs dropped: allele not in {a.hla_lib} "
              f"({out.loc[miss, 'allele'].nunique()} distinct)")
        out = out[~miss]
    out = out.drop_duplicates(subset=["peptide", "allele"])
    if out.empty:
        raise SystemExit("nothing left after filtering")

    # group by peptide so no peptide crosses a split boundary
    rng = np.random.default_rng(a.seed)
    # to_numpy with a plain object dtype: shuffling a pandas Arrow-backed
    # array is not guaranteed to preserve its elements.
    peps = np.asarray(out.peptide.unique(), dtype=object)
    rng.shuffle(peps)
    assert len(set(peps)) == len(peps), 'shuffle lost or duplicated a peptide'
    n = len(peps)
    n_te = int(round(a.test_frac * n)); n_va = int(round(a.val_frac * n))
    parts = {"test": set(peps[:n_te]),
             "val": set(peps[n_te:n_te + n_va]),
             "train": set(peps[n_te + n_va:])}

    _os.makedirs(a.outdir, exist_ok=True)
    written = {}
    for name, keep in parts.items():
        sub = out[out.peptide.isin(keep)]
        fn = (f"{a.outdir}/{a.prefix}_test.csv" if name == "test"
              else f"{a.outdir}/{a.prefix}_{name}_fold0.csv")
        sub.to_csv(fn, index=False)
        written[name] = (fn, sub)
        print(f"  {name:5s}: {len(sub):>7,} pairs  {sub.peptide.nunique():>6,} peptides  "
              f"mean target {sub.label.mean():.3f}")

    print("\npeptide overlap between splits (must all be 0):")
    for x, yy in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = len(set(written[x][1].peptide) & set(written[yy][1].peptide))
        print(f"  {x} vs {yy}: {ov}")
        if ov:
            raise SystemExit("peptide overlap: the split is not leakage-free")

    print(f"\nTrain the affinity head with:")
    print(f"  BA_TRAIN={written['train'][0]} BA_VAL={written['val'][0]} \\")
    print(f"      sbatch --array=8 run_ablation.sh")
    print(f"  BA_TEST={written['test'][0]} sbatch pipelines/run_analyses.sh")


if __name__ == "__main__":
    main()
