#!/usr/bin/env python3
"""
make_figures.py - regenerate every analysis figure from the result tables.

Produces, from CSVs written by the analysis scripts:

  ablation_figure.png     component ablation, calibration, inference cost
  imbalance_figure.png    ROC-AUC against class imbalance
  calibration_figure.png  reliability curve and score distribution

Inputs, each from the script named beside it:
  ablation_ci.csv, ablation_metrics.csv, ablation_delong.csv  evaluate.py
  cost_benchmark.csv                                          benchmark_cost.py
  imbalance_sweep.csv                                         imbalance_sweep.py
  reliability_table.csv, calibration_summary.csv              calibrate.py

Figures are skipped, with a message, when their inputs are absent.

Usage:  python scripts/make_figures.py [--indir .] [--outdir .]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREEN, GREY = "#3C5488", "#E64B35", "#00A087", "#9A9A9A"
NAME = {"onehot": "Learned embedding", "full": "Full model",
        "nosupcon": "No contrastive", "nobackbone": "No transformer",
        "nope": "No positional", "trainable": "Trainable fingerprint",
        # without these two the seven-arm figure prints the raw tags beside
        # prose labels, which reads as a mistake
        "e2e": "End-to-end stage 2", "frozenfp": "Frozen fingerprint"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, ch, dx=-0.20):
    ax.text(dx, 1.02, ch, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="bottom", ha="left")


def have(indir, *names):
    missing = [n for n in names if not os.path.exists(os.path.join(indir, n))]
    return (not missing), missing


def fig_ablation(indir, outdir):
    ok, missing = have(indir, "ablation_metrics.csv", "ablation_delong.csv",
                       "cost_benchmark.csv")
    if not ok:
        print(f"  skip ablation_figure.png - missing {', '.join(missing)}"); return
    met_raw = pd.read_csv(f"{indir}/ablation_metrics.csv")
    dl = pd.read_csv(f"{indir}/ablation_delong.csv")
    cost = pd.read_csv(f"{indir}/cost_benchmark.csv")

    # evaluate.py writes the intervals into ablation_metrics.csv under its own
    # column names. Build the frame the panels need from whichever file is
    # present, so the figure follows the pipeline rather than a stale layout.
    if os.path.exists(f"{indir}/ablation_ci.csv"):
        ci = pd.read_csv(f"{indir}/ablation_ci.csv")
    else:
        ci = met_raw.rename(columns={"model": "arm", "roc_auc": "auc",
                                     "roc_auc_lo": "lo", "roc_auc_hi": "hi"})[
            ["arm", "auc", "lo", "hi"]]
    met = met_raw.rename(columns={"model": "arm"})
    if "ece" not in met.columns:
        # expected calibration error is not in evaluate.py's table; compute it
        # per arm from the per-variant scores it writes alongside.
        spath = f"{indir}/ablation_scores.csv"
        if not os.path.exists(spath):
            print("  skip ablation_figure.png - need ablation_scores.csv to get "
                  "the calibration error per arm"); return
        sc = pd.read_csv(spath)
        from calfp import stats as _cs
        met = met.assign(ece=[
            _cs.expected_calibration_error(sc.label.values, sc[a].values)[0]
            if a in sc.columns else float("nan") for a in met.arm])

    # The reference arm is whatever the DeLong file compared everything against,
    # so the figure follows the analysis instead of assuming a fixed baseline.
    if "comparison" in dl.columns:
        ref = dl.comparison.iloc[0].split(" vs ")[0].strip()
        sig = dict(zip(dl.comparison.str.split(" vs ").str[-1].str.strip(), dl.signif))
    else:
        ref = str(dl.model_a.iloc[0]).strip()
        sig = dict(zip(dl.model_b.astype(str).str.strip(), dl.signif))
    if ref not in set(ci.arm):
        raise SystemExit(f"ablation_delong.csv compares against {ref!r}, which is not "
                         f"in ablation_ci.csv ({sorted(ci.arm)})")
    full = float(ci.loc[ci.arm == ref, "auc"].iloc[0])

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.9))
    c = ci.sort_values("auc").reset_index(drop=True)
    yy = np.arange(len(c))
    col = [RED if x == ref else BLUE for x in c.arm]
    a1.hlines(yy, c.lo, c.hi, color=col, lw=1.6, zorder=2)
    a1.scatter(c.auc, yy, s=26, color=col, zorder=3)
    a1.axvline(full, lw=0.8, ls="--", color=GREY, zorder=1)
    a1.set_yticks(yy); a1.set_yticklabels([NAME.get(x, x) for x in c.arm])
    # significance marks in one column clear of every interval and of the
    # reference line, so no asterisk collides with the dashed rule
    star_x = c.hi.max() + 0.006
    for i, arm in enumerate(c.arm):
        if arm in sig:
            a1.text(star_x, yy[i], sig[arm], fontsize=7, va="center", color="#6B6B6B")
    pad = 0.02
    a1.set_xlim(c.lo.min() - pad, star_x + 0.022)
    # the significance column occupies the right of a, and a tick label there
    # would run into b's first tick label, so keep ticks below the data maximum
    a1.set_xticks([x for x in a1.get_xticks() if x <= c.auc.max()])
    a1.set_xlabel("ROC-AUC")
    a1.set_title("Ablation")        # short: a and b abut, see below
    letter(a1, "a", -0.52)

    m = met.set_index("arm").loc[list(c.arm)]
    a2.barh(yy, m.ece.values, color=[RED if x == ref else BLUE for x in m.index], zorder=2)
    a2.set_yticks(yy); a2.set_yticklabels([])
    a2.set_xlabel("Expected calibration error"); a2.set_title("Calibration")
    letter(a2, "b", -0.10)
    a2.tick_params(axis="y", length=3)

    for lab, mk, co in (("CALFP-MHC (fingerprint)", "o", RED), ("one-hot control", "s", BLUE)):
        s = cost[cost.model == lab].sort_values("batch_size")
        if len(s):
            a3.plot(s.batch_size, s.pairs_per_s, mk + "-", lw=1.6, ms=5, color=co,
                    label="CALFP-MHC" if "finger" in lab else "one-hot", zorder=2)
    a3.set_xscale("log", base=2)
    a3.set_xticks(sorted(cost.batch_size.unique()))
    a3.set_xticklabels([str(b) for b in sorted(cost.batch_size.unique())])
    a3.set_xlabel("Batch size"); a3.set_ylabel("Pairs per second")
    dev = "GPU"
    if "device" in cost.columns and len(cost):
        d = str(cost.device.iloc[0]).lower()
        dev = "GPU" if d.startswith("cuda") else "CPU"
    a3.set_title(f"Inference cost ({dev})")
    # upper right puts the key on top of both curves, which rise to the right
    a3.legend(fontsize=7, loc="lower right")
    a3.margins(0.08); letter(a3, "c", -0.26)
    fig.tight_layout()
    # a and b show the same six variants on the same rows and differ only in the
    # quantity on x, so they abut and the row labels are read once, from a
    b1, b2 = a1.get_position(), a2.get_position()
    a2.set_position([b1.x1 + 0.012, b2.y0, b2.width + (b2.x0 - b1.x1) - 0.012, b2.height])
    fig.savefig(f"{outdir}/ablation_figure.png"); plt.close(fig)
    print("  wrote ablation_figure.png")


def fig_imbalance(indir, outdir):
    ok, missing = have(indir, "imbalance_sweep.csv")
    if not ok:
        print(f"  skip imbalance_figure.png - missing {', '.join(missing)}"); return
    R = pd.read_csv(f"{indir}/imbalance_sweep.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a1.errorbar(R.ratio, R.roc_auc_mean, yerr=R.roc_auc_sd, fmt="o-", lw=1.6, ms=5,
                capsize=2.5, color=BLUE, zorder=3, label="ROC-AUC")
    a1.errorbar(R.ratio, R.pr_auc_mean, yerr=R.pr_auc_sd, fmt="s-", lw=1.6, ms=5,
                capsize=2.5, color=RED, zorder=3, label="PR-AUC")
    a1.plot(R.ratio, R.prevalence, ":", lw=1.3, color=GREY, zorder=2, label="Prevalence")
    a1.set_xscale("log"); a1.set_xlabel("Negatives per positive")
    # headroom so the legend never sits on a curve, however high ROC-AUC runs
    a1.set_ylabel("Value")
    a1.set_ylim(0, max(1.02, float(R.roc_auc_mean.max()) + 0.22))
    a1.set_title("ROC-AUC holds, PR-AUC does not")
    a1.legend(fontsize=7, loc="upper center", ncol=3, columnspacing=1.0,
              handlelength=1.6, frameon=False)
    letter(a1, "a")
    a2.plot(R.ratio, R.pr_auc_mean / R.prevalence, "o-", lw=1.6, ms=5, color=GREEN, zorder=3)
    a2.axhline(1.0, lw=0.8, ls="--", color=GREY, zorder=1)
    a2.set_xscale("log"); a2.set_xlabel("Negatives per positive")
    a2.set_ylabel("PR-AUC / prevalence")
    a2.set_ylim(0, max(4.4, (R.pr_auc_mean / R.prevalence).max() * 1.25))
    a2.set_title("Lift over chance stays above one")
    a2.text(R.ratio.min() * 1.3, 1.25, "dashed = chance", fontsize=7, color="#6B6B6B")
    letter(a2, "b")
    fig.tight_layout(); fig.savefig(f"{outdir}/imbalance_figure.png"); plt.close(fig)
    print("  wrote imbalance_figure.png")


def fig_calibration(indir, outdir, scores=None):
    ok, missing = have(indir, "reliability_table.csv", "calibration_summary.csv")
    if not ok:
        print(f"  skip calibration_figure.png - missing {', '.join(missing)}"); return
    tab = pd.read_csv(f"{indir}/reliability_table.csv")
    rep = pd.read_csv(f"{indir}/calibration_summary.csv").iloc[0]
    n_panel = 2 if scores is not None else 1
    fig, axes = plt.subplots(1, n_panel, figsize=(7.2 if n_panel == 2 else 3.6, 3.0))
    a1 = axes[0] if n_panel == 2 else axes
    lim = max(0.92, float(tab.observed.max()) + 0.08)
    a1.plot([0, lim], [0, lim], lw=0.9, ls="--", color=GREY, zorder=1)
    a1.plot(tab.mean_pred, tab.observed, "o-", lw=1.6, ms=6, color=BLUE, zorder=3)
    for _, r in tab.iterrows():
        if abs(r.gap) > 0.1:
            a1.annotate(f"n={int(r.n):,}", (r.mean_pred, r.observed),
                        textcoords="offset points", xytext=(-34, 9),
                        fontsize=7, color="#6B6B6B")
    a1.set_xlim(0, lim); a1.set_ylim(0, lim)
    a1.set_xlabel("Mean predicted probability"); a1.set_ylabel("Observed binder fraction")
    a1.set_title("Reliability")
    a1.text(0.04, 0.95, f"ECE {rep.ece_uniform:.3f}\nMCE {rep.mce:.3f}\n"
            f"Brier {rep.brier:.3f}", fontsize=8, transform=a1.transAxes, va="top")
    a1.text(0.33, 0.05, "dashed = perfect calibration", fontsize=7,
            color="#6B6B6B", transform=a1.transAxes)
    letter(a1, "a")
    if n_panel == 2:
        a2 = axes[1]
        a2.hist(scores["score"], bins=40, color=BLUE, zorder=2)
        a2.axvline(scores["base_rate"], lw=1.3, ls="--", color=RED, zorder=3)
        a2.text(scores["base_rate"] + 0.012, a2.get_ylim()[1] * 0.9, "base rate",
                fontsize=7, color=RED)
        a2.set_xlabel("Predicted probability"); a2.set_ylabel("Held-out pairs")
        a2.set_title("Score distribution"); letter(a2, "b", -0.24)
    fig.tight_layout(); fig.savefig(f"{outdir}/calibration_figure.png"); plt.close(fig)
    print("  wrote calibration_figure.png")



def fig_mutagenesis(indir, outdir):
    ok, missing = have(indir, "mutagenesis_positions.csv", "mutagenesis_matrix.csv",
                       "mutagenesis_summary.csv")
    if not ok:
        print(f"  skip mutagenesis_figure.png - missing {', '.join(missing)}"); return
    pos = pd.read_csv(f"{indir}/mutagenesis_positions.csv")
    mat = pd.read_csv(f"{indir}/mutagenesis_matrix.csv", index_col=0)
    summ = pd.read_csv(f"{indir}/mutagenesis_summary.csv").iloc[0]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                 gridspec_kw={"width_ratios": [1, 1.5]})
    x = pos.position.values
    col = [RED if f else BLUE for f in pos.is_anchor]
    a1.bar(x, pos.mean_drop, color=col, zorder=2)
    a1.errorbar(x, pos.mean_drop, yerr=pos.sd / np.sqrt(pos.n_peptides),
                fmt="none", ecolor="#4A4A4A", lw=0.8, capsize=2, zorder=3)
    a1.set_xticks(x); a1.set_xticklabels([f"P{i}" for i in x])
    a1.set_xlabel("Peptide position"); a1.set_ylabel("Mean score drop")
    a1.set_title("Substitution effect")
    a1.margins(y=0.14)
    # the red bars are the anchors; say so once rather than adding a legend box
    anc = pos[pos.is_anchor].position.tolist()
    a1.text(0.97, 0.95, "red = canonical anchor", transform=a1.transAxes,
            fontsize=7, color=RED, ha="right", va="top")
    letter(a1, "a", -0.24)

    m = mat.values
    v = np.abs(m).max()
    im = a2.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    a2.set_xticks(range(len(mat.columns)))
    a2.set_xticklabels(mat.columns, fontsize=6)
    a2.set_yticks(range(len(mat.index)))
    a2.set_yticklabels(mat.index, fontsize=7)
    for i, lab in enumerate(mat.index):
        if int(lab[1:]) in anc:
            a2.get_yticklabels()[i].set_color(RED)
            a2.get_yticklabels()[i].set_fontweight("bold")
    a2.set_xlabel("Substituted residue")
    a2.set_title("Score drop by substitution")
    cb = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Mean score drop", fontsize=7)
    letter(a2, "b", -0.12)

    fig.tight_layout()
    fig.savefig(f"{outdir}/mutagenesis_figure.png"); plt.close(fig)
    print(f"  wrote mutagenesis_figure.png  "
          f"(anchor {summ.mean_drop_anchor:+.4f} vs other {summ.mean_drop_other:+.4f}, "
          f"p={summ.p_value:.2e})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--truth", default=None, help="adds the score histogram panel")
    ap.add_argument("--pred", default=None)
    ap.add_argument("--score_col", default="presentation_score")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    style()
    scores = None
    if a.truth and a.pred:
        truth = pd.read_csv(a.truth)[["peptide", "allele", "label"]]
        pred = pd.read_csv(a.pred)[["peptide", "allele", a.score_col]]
        d = truth.merge(pred, on=["peptide", "allele"], how="inner")
        scores = {"score": d[a.score_col].values, "base_rate": float(d.label.mean())}
    fig_ablation(a.indir, a.outdir)
    fig_imbalance(a.indir, a.outdir)
    fig_mutagenesis(a.indir, a.outdir)
    fig_calibration(a.indir, a.outdir, scores)
    print("\nFigures are written at 400 dpi and 7.2 inches wide, which is a "
          "two-column\nwidth. Open each one and read it at that size before using it.")


if __name__ == "__main__":
    main()
