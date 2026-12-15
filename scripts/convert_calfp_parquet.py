#!/usr/bin/env python3
"""
convert_calfp_parquet.py - parquet training files to peptide,allele,label CSV.

Class I needs the allele string canonicalised: the files write HLA-B27:02
where the pseudo-sequence library writes HLA-B*27:02. Class II needs the HLA-
prefix added.

Allele names that do not resolve against the library are reported and their
rows are left out rather than guessed, since a name that cannot be resolved
cannot be given a pseudo-sequence.

Usage:
    python scripts/convert_calfp_parquet.py --mhci MHCI.parquet \
        [--mhcii MHCII.parquet] --outdir data_calfp
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, os, re
import pandas as pd
from calfp.data.train_data_utils import load_hla_library

CLASS_I = re.compile(r"^(HLA-[A-C])(\d{2}):(\d{2,3})$")


def canon_class_i(a):
    m = CLASS_I.match(str(a))
    return f"{m.group(1)}*{m.group(2)}:{m.group(3)}" if m else str(a)


def canon_class_ii(a):
    """Add the HLA- prefix the library uses. Names that are already malformed
    are returned unchanged, so that they fail the library lookup loudly."""
    a = str(a).strip()
    return a if a.startswith("HLA-") else f"HLA-{a}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mhci", default=None)
    ap.add_argument("--mhcii", default=None)
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--outdir", default="data_calfp")
    a = ap.parse_args()
    if not (a.mhci or a.mhcii):
        raise SystemExit("give --mhci, --mhcii, or both")
    lib = load_hla_library(a.hla_lib)
    os.makedirs(a.outdir, exist_ok=True)

    if a.mhci:
        t = pd.read_parquet(a.mhci)
        out = pd.DataFrame({"peptide": t.Peptide.astype(str).str.strip().str.upper(),
                            "allele": t.Allele.map(canon_class_i),
                            "label": t.Label.astype(int)})
        unknown = sorted(set(out.allele) - set(lib))
        print(f"class I: {len(out):,} rows, {out.peptide.nunique():,} peptides, "
              f"{out.allele.nunique()} alleles, positive rate {out.label.mean():.3f}")
        if "MHC" in t.columns:
            chk = t.drop_duplicates("Allele")
            agree = sum(lib.get(canon_class_i(r.Allele)) == r.MHC for r in chk.itertuples())
            print(f"  the file's own MHC column agrees with the library for "
                  f"{agree}/{len(chk)} alleles")
        if unknown:
            print(f"  {len(unknown)} allele(s) do not resolve: {unknown[:6]}")
        else:
            p = f"{a.outdir}/mhci_all.csv"
            out.to_csv(p, index=False)
            print(f"  wrote {p}")

    if a.mhcii:
        t = pd.read_parquet(a.mhcii)
        lab = "Label" if "Label" in t.columns else "Value"
        out = pd.DataFrame({"peptide": t.Peptide.astype(str).str.strip().str.upper(),
                            "allele": t.Allele.map(canon_class_ii),
                            "label": t[lab]})
        ok = out.allele.isin(lib)
        print(f"\nclass II: {len(out):,} rows, {out.peptide.nunique():,} peptides, "
              f"{out.allele.nunique()} alleles, target '{lab}' in "
              f"[{out.label.min():.3f}, {out.label.max():.3f}]")
        if "src" in t.columns:
            print(f"  provenance recorded in the file: {t.src.value_counts().to_dict()}")
        if "MHC" in t.columns:
            chk = t.drop_duplicates("Allele")
            agree = sum(lib.get(canon_class_ii(r.Allele)) == r.MHC for r in chk.itertuples())
            print(f"  the file's own MHC column agrees with the library for "
                  f"{agree}/{len(chk)} alleles")
        print(f"  rows whose allele resolves: {int(ok.sum()):,} ({ok.mean():.1%})")
        bad = sorted(set(out.loc[~ok, "allele"]))
        if bad:
            print(f"  {len(bad)} allele(s) do not resolve, covering "
                  f"{int((~ok).sum()):,} rows ({(~ok).mean():.1%}):")
            for x in bad[:6]:
                print(f"    {x}")
            print("  These are the mis-parsed DQ/DP names described at the top of this\n"
                  "  file. Writing them out would train on the wrong pseudo-sequence, so\n"
                  "  only the rows that resolve are saved.")
        p = f"{a.outdir}/mhcii_all.csv" if ok.all() else f"{a.outdir}/mhcii_resolved.csv"
        out[ok].to_csv(p, index=False)
        print(f"  wrote {p} with {int(ok.sum()):,} rows")
        if lab == "Value":
            print("  note: this target is continuous, not a binary label. Train it with\n"
                  "  --head ba, or threshold it first and say in the paper where the\n"
                  "  threshold came from.")


if __name__ == "__main__":
    main()
