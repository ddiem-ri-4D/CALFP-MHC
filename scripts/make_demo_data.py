"""
make_demo_data.py

Generates synthetic peptide-MHC pairs so the pipeline can be exercised
end-to-end. Not suitable for training: it exists only to confirm that the code
runs in a given environment.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, argparse

AA = "ACDEFGHIKLMNPQRSTVWY"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n_alleles", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    lib = pd.read_csv(a.hla_lib)
    alleles = lib[lib["Allele Name"].str.startswith("HLA-A")]["Allele Name"] \
                .head(a.n_alleles).tolist()

    rows = []
    for _ in range(a.n):
        L = int(rng.integers(9, 12))
        pep = "".join(rng.choice(list(AA), L))
        # Synthetic rule standing in for an anchor motif: P2 = L or the
        # C-terminal residue in {V, L} marks a binder.
        lab = int(pep[1] == "L" or pep[-1] in "VL")
        if rng.random() < 0.15:
            lab = 1 - lab                      # label noise
        rows.append(dict(peptide=pep, allele=rng.choice(alleles), label=lab))

    df = pd.DataFrame(rows).drop_duplicates("peptide").reset_index(drop=True)
    n_tr = int(0.6 * len(df)); n_va = int(0.2 * len(df))
    df.iloc[:n_tr].to_csv("demo_train.csv", index=False)
    df.iloc[n_tr:n_tr + n_va].to_csv("demo_val.csv", index=False)
    test = df.iloc[n_tr + n_va:].reset_index(drop=True)
    test.to_csv("demo_test.csv", index=False)
    test[["peptide", "allele"]].to_csv("demo_predict_input.csv", index=False)
    print(f"train={n_tr} val={n_va} test={len(test)} | "
          f"positive rate={df.label.mean():.2f} | alleles={len(alleles)}")

if __name__ == "__main__":
    main()
