"""
calfp/rescore.py
----------------
Harmonises baseline predictor outputs to one convention before any metric is
computed.

Percentile ranks are low-for-binder while probabilities are high-for-binder.
Applying a single 0.5 cutoff to every tool therefore calls almost every peptide
a non-binder for the rank-reporting tools, driving sensitivity towards zero,
specificity towards one, and inverting the AUC.

Usage
-----
1. Inspect the real columns in each tool's output:
       python calfp/rescore.py --inspect netmhcpan_out.tsv
2. Edit TOOL_REGISTRY below to match those column names.
3. Merge and score, for example via example_workflow.py.

Produces a long-format table with columns
    peptide, allele, label, tool, score_raw, score_oriented, pred_label, task
where score_oriented is always high-for-binder and can be passed straight to
calfp.stats.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Registry of baseline outputs. Verify every entry against the actual output
# files: column names differ between tool versions.
#
#   score_col  : column name in that tool's output
#   direction  : "high_is_binder" or "low_is_binder"
#   cutoff     : the tool's own recommended binder threshold
#   task       : "BA" for binding affinity, "EL" for eluted ligand
#
# Use the same task for every tool in a given comparison; do not mix one tool's
# BA column with another's EL column.
# ─────────────────────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    # ---------------- MHC class I ----------------
    "NetMHCpan-4.1_EL": dict(
        score_col="EL_Rank", direction="low_is_binder", cutoff=2.0, task="EL",
        note="%Rank_EL; strong binder <0.5, weak <2.0. The EL-score column is "
             "high_is_binder instead.",
    ),
    "NetMHCpan-4.1_BA": dict(
        score_col="BA_Rank", direction="low_is_binder", cutoff=2.0, task="BA",
        note="%Rank_BA. The BA_affinity column is in nM, low_is_binder, cutoff 500.",
    ),
    "MHCflurry-2.0": dict(
        score_col="mhcflurry_presentation_percentile",
        direction="low_is_binder", cutoff=2.0, task="EL",
        note="mhcflurry_affinity is in nM (low_is_binder, cutoff 500); "
             "mhcflurry_presentation_score is high_is_binder.",
    ),
    "MixMHCpred": dict(
        score_col="%Rank_bestAllele", direction="low_is_binder", cutoff=2.0, task="EL",
        note="MixMHCpred reports %Rank; Score_bestAllele is high_is_binder.",
    ),
    "BigMHC_EL": dict(
        score_col="BigMHC_EL", direction="high_is_binder", cutoff=0.5, task="EL",
        note="BigMHC reports a probability, so no reorientation is needed.",
    ),
    "deepAntigen": dict(
        score_col="score", direction="high_is_binder", cutoff=0.5, task="EL",
    ),
    # ---------------- MHC class II ----------------
    "NetMHCIIpan-4.1_EL": dict(
        score_col="Rank", direction="low_is_binder", cutoff=5.0, task="EL",
        note="Class II uses wider thresholds: strong <2, weak <10. State which "
             "threshold was used.",
    ),
    "DeepMHCII": dict(
        score_col="score", direction="high_is_binder", cutoff=0.5, task="BA",
    ),
    "DeepSeqPanII": dict(
        score_col="ic50", direction="low_is_binder", cutoff=500.0, task="BA",
        note="IC50 in nM, low_is_binder.",
    ),
    "MixMHC2pred": dict(
        score_col="%Rank_best", direction="low_is_binder", cutoff=5.0, task="EL",
    ),
    "TLimmuno2": dict(
        score_col="prediction", direction="high_is_binder", cutoff=0.5, task="EL",
    ),
    # ---------------- this work ----------------
    "CALFP-MHC": dict(
        score_col="presentation_score", direction="high_is_binder",
        cutoff=0.5, task="EL",
    ),
}


def orient(score: np.ndarray, direction: str) -> np.ndarray:
    """
    Reorient any score to the high-for-binder convention.

    low_is_binder scores are negated rather than transformed by 1-score or
    1/score. Negation preserves rank order, so ROC-AUC and PR-AUC are exact,
    whereas 1/score distorts the scale and 1-score is wrong for scores outside
    [0, 1].
    """
    s = np.asarray(score, dtype=float)
    if direction == "high_is_binder":
        return s
    if direction == "low_is_binder":
        return -s
    raise ValueError(f"Invalid direction: {direction}")


def call_binder(score: np.ndarray, direction: str, cutoff: float) -> np.ndarray:
    """Call binders using the tool's own recommended threshold."""
    s = np.asarray(score, dtype=float)
    return (s <= cutoff).astype(int) if direction == "low_is_binder" \
        else (s >= cutoff).astype(int)


def rescore_table(df: pd.DataFrame, tool: str,
                  key_cols=("peptide", "allele"),
                  label_col="label") -> pd.DataFrame:
    """Convert one tool's output table to the long format."""
    if tool not in TOOL_REGISTRY:
        raise KeyError(f"'{tool}' is not declared in TOOL_REGISTRY.")
    cfg = TOOL_REGISTRY[tool]
    col = cfg["score_col"]
    if col not in df.columns:
        raise KeyError(
            f"[{tool}] column '{col}' not found. Available: {list(df.columns)}. "
            f"Run --inspect and update TOOL_REGISTRY."
        )
    raw = pd.to_numeric(df[col], errors="coerce").to_numpy()
    out = df[list(key_cols)].copy()
    if label_col in df.columns:
        out["label"] = df[label_col].astype(int)
    out["tool"] = tool
    out["task"] = cfg["task"]
    out["score_raw"] = raw
    out["score_oriented"] = orient(raw, cfg["direction"])
    out["pred_label"] = call_binder(raw, cfg["direction"], cfg["cutoff"])
    out["cutoff_used"] = cfg["cutoff"]
    out["direction"] = cfg["direction"]
    return out


def to_wide(long_df: pd.DataFrame, key_cols=("peptide", "allele")):
    """
    Pivot to the wide form expected by calfp.stats.compare_predictors.

    Only peptide-allele pairs scored by every tool are kept, because DeLong is
    a paired test and requires identical samples. The number of dropped pairs
    is reported so it can be footnoted.
    """
    wide = long_df.pivot_table(index=list(key_cols), columns="tool",
                               values="score_oriented", aggfunc="first")
    labels = (long_df.drop_duplicates(list(key_cols))
                     .set_index(list(key_cols))["label"])
    before = len(wide)
    wide = wide.dropna(axis=0, how="any")
    after = len(wide)
    if before != after:
        print(f"[to_wide] dropped {before - after}/{before} pairs that at least "
              f"one tool could not score, for example because of input length "
              f"limits or unsupported alleles.")
    y = labels.loc[wide.index].to_numpy().astype(int)
    return y, {c: wide[c].to_numpy() for c in wide.columns}, wide.index


def coverage_report(long_df: pd.DataFrame, key_cols=("peptide", "allele")):
    """Per-tool coverage of the evaluation set, for footnoting missing entries."""
    total = long_df.drop_duplicates(list(key_cols)).shape[0]
    rows = []
    for tool, g in long_df.groupby("tool"):
        scored = g["score_oriented"].notna().sum()
        rows.append(dict(tool=tool, n_scored=int(scored), n_total=int(total),
                         coverage=round(scored / total, 4),
                         n_missing=int(total - scored)))
    return pd.DataFrame(rows).sort_values("coverage")


def _inspect(path: str, n: int = 5):
    df = pd.read_csv(path, sep=None, engine="python") if not path.endswith(
        ".parquet") else pd.read_parquet(path)
    print(f"File: {path}\nShape: {df.shape}\n")
    print("Columns:")
    for c in df.columns:
        s = df[c]
        kind = "numeric" if pd.api.types.is_numeric_dtype(s) else "text"
        rng = f"  min={s.min():.4g} max={s.max():.4g}" if kind == "numeric" else ""
        print(f"  - {c:<40s} {kind}{rng}")
    print(f"\nFirst {n} rows:")
    print(df.head(n).to_string())
    print("\nGuide: columns named rank or percentile are low_is_binder; columns "
          "named score, prob or presentation are usually high_is_binder when "
          "their range is [0, 1]; columns named affinity or ic50 are in nM and "
          "are low_is_binder with a cutoff of 500.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", metavar="FILE",
                    help="Print the columns and value ranges of a tool output file.")
    a = ap.parse_args()
    if a.inspect:
        _inspect(a.inspect)
    else:
        ap.print_help()
