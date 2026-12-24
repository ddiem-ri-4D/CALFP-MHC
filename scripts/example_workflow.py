"""
example_workflow.py
-------------------
End-to-end benchmark workflow: harmonise baseline scores, then report
coverage, ROC-AUC, PR-AUC, pairwise DeLong tests and an imbalance sweep.

    python example_workflow.py          # synthetic demonstration data
    python example_workflow.py --real   # real files, paths set in load_real()
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
import pandas as pd

from calfp.stats import compare_predictors, imbalance_sweep
from calfp.rescore import rescore_table, to_wide, coverage_report


def load_real():
    """
    Edit these paths. One file per tool, keyed on (peptide, allele). The ground
    truth table must carry a 0/1 label column taken from experimental data.
    """
    truth = pd.read_csv("msms_class1_truth.csv")        # peptide, allele, label
    files = {
        "CALFP-MHC":          "pred/calfp_msms.csv",
        "NetMHCpan-4.1_EL":   "pred/netmhcpan_msms.tsv",
        "MHCflurry-2.0":      "pred/mhcflurry_msms.csv",
        "MixMHCpred":         "pred/mixmhcpred_msms.tsv",
        "BigMHC_EL":          "pred/bigmhc_msms.csv",
        "deepAntigen":        "pred/deepantigen_msms.csv",
    }
    longs = []
    for tool, path in files.items():
        df = pd.read_csv(path, sep=None, engine="python")
        df = truth.merge(df, on=["peptide", "allele"], how="left")
        longs.append(rescore_table(df, tool))
    return pd.concat(longs, ignore_index=True)


def make_fake():
    """Synthetic data in which three tools report percentile ranks and two
    report probabilities, so the reorientation step can be exercised."""
    rng = np.random.default_rng(0)
    n_pos, n_neg = 300, 3000
    n = n_pos + n_neg
    label = np.r_[np.ones(n_pos), np.zeros(n_neg)].astype(int)
    latent = np.r_[rng.normal(1.4, 1, n_pos), rng.normal(0, 1, n_neg)]
    base = pd.DataFrame({
        "peptide": [f"PEP{i:05d}" for i in range(n)],
        "allele": rng.choice(["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01"], n),
        "label": label,
    })

    def as_rank(sig):
        """Map the latent signal to a percentile rank: strong signal, low rank."""
        z = latent * sig + rng.normal(0, 1, n)
        return np.clip(100 * (1 - (z - z.min()) / (z.max() - z.min())), 0.01, 100)

    longs = []
    for tool, col, vals in [
        ("CALFP-MHC", "presentation_score",
         1 / (1 + np.exp(-(latent * 1.6 + rng.normal(0, .4, n))))),
        ("NetMHCpan-4.1_EL", "EL_Rank", as_rank(1.1)),
        ("MHCflurry-2.0", "mhcflurry_presentation_percentile", as_rank(0.95)),
        ("MixMHCpred", "%Rank_bestAllele", as_rank(0.8)),
        ("BigMHC_EL", "BigMHC_EL",
         1 / (1 + np.exp(-(latent * 0.9 + rng.normal(0, .8, n))))),
    ]:
        d = base.copy()
        d[col] = vals
        longs.append(rescore_table(d, tool))
    return pd.concat(longs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()

    long_df = load_real() if a.real else make_fake()

    print("=" * 78)
    print("1. Coverage per tool")
    print("=" * 78)
    print(coverage_report(long_df).to_string(index=False), "\n")

    y, scores, index = to_wide(long_df)

    print("=" * 78)
    print("2. ROC-AUC and PR-AUC with 95% confidence intervals")
    print("   pr_auc_baseline is the prevalence, the PR-AUC of a random model")
    print("=" * 78)
    res = compare_predictors(y, scores, reference="CALFP-MHC", n_boot=500)
    print(res["per_model"].round(4).to_string(index=False), "\n")

    print("=" * 78)
    print("3. Pairwise DeLong tests against CALFP-MHC, BH-adjusted")
    print("=" * 78)
    print(res["pairwise"].round(4).to_string(index=False), "\n")

    print("=" * 78)
    print("4. Imbalance sweep: ROC-AUC is prevalence-invariant, PR-AUC is not")
    print("=" * 78)
    sweep = imbalance_sweep(y, scores, ratios=(1, 5, 10, 50), n_rep=10)
    print(sweep.to_string(index=False), "\n")

    res["per_model"].to_csv("table_main_metrics.csv", index=False)
    res["pairwise"].to_csv("table_delong_pairwise.csv", index=False)
    sweep.to_csv("table_imbalance_sweep.csv", index=False)
    print("Wrote table_main_metrics.csv, table_delong_pairwise.csv and "
          "table_imbalance_sweep.csv")


if __name__ == "__main__":
    main()
