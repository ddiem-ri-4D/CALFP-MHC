#!/usr/bin/env python3
"""
mutagenesis.py - in-silico substitution scan over peptide positions.

Attribution maps show which inputs are associated with the output. They do not
show which inputs the output depends on, because a feature can correlate with
the label without the model using it. This script intervenes instead: it
substitutes one residue at a time and measures how far the predicted score
moves. A position the model relies on produces a large change; a position it
ignores produces almost none.

What this establishes, and what it does not. The experiment is an intervention
on the model, so it shows that the model's decision depends on those positions.
It is not an intervention on biology and does not show that binding itself is
caused by them. Its value is that it rules out the alternative reading of an
attribution map, that the anchor signal is an artefact of correlated inputs
rather than something the model uses.

Each peptide is its own control: every substituted score is compared with the
unmutated score of the same peptide against the same allele, so the test is
paired and peptide composition cannot drive the result.

Usage:
  python3 scripts/mutagenesis.py \
      --truth data_calfp/mhci/test.csv --params_dir params_real2 \
      --tag mhci_trainable --length 9 --anchors 2,9 --n_peptides 300

Outputs mutagenesis_positions.csv (per position), mutagenesis_matrix.csv
(position x substituted residue) and mutagenesis_summary.csv (the test).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from calfp.data.data_utils import PepMHCDataset, PEP_MAX_LEN, MHC_PSEUDO_LEN
from calfp.encoding.fingerprint_encoder import AA_TO_IDX
from calfp.models.paper_model import PaperCALFP

AA = [a for a in "ACDEFGHIKLMNPQRSTVWY"]


def load_model(params_dir, tag, fold, device):
    suffix = f"_{tag}" if tag else ""
    path = _os.path.join(params_dir, f"paper_el_fold{fold}{suffix}.params")
    if not _os.path.isfile(path):
        raise SystemExit(f"checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    state = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    for key, default in (("encoding", "fingerprint"), ("use_backbone", True),
                         ("pe_mode", "add")):
        if key not in cfg:
            print(f"  warning: checkpoint records no {key!r}; assuming {default!r}")
    net = PaperCALFP(**cfg)
    net.load_state_dict(state)
    print(f"  loaded {_os.path.basename(path)}  cfg={cfg.get('encoding')}/"
          f"pe_mode={cfg.get('pe_mode', 'add')}")
    return net.to(device).eval()


@torch.no_grad()
def score(net, peptides, mhcs, device, batch=256):
    ds = PepMHCDataset(peptides, mhcs)
    out = []
    for i in range(0, len(ds), batch):
        pep = ds.pep[i:i + batch].to(device)
        mhc = ds.mhc[i:i + batch].to(device)
        out.append(torch.sigmoid(net(pep, mhc)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True, help="CSV with peptide, allele, label")
    ap.add_argument("--params_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--length", type=int, default=9)
    ap.add_argument("--anchors", default="2,9",
                    help="1-based anchor positions for this length, e.g. 2,9")
    ap.add_argument("--n_peptides", type=int, default=300)
    ap.add_argument("--min_score", type=float, default=0.5,
                    help="only scan peptides the model already calls binders; "
                         "a position cannot be shown to matter on a peptide the "
                         "model rejects for other reasons")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    anchors = sorted({int(x) for x in a.anchors.split(",") if x.strip()})
    if any(p < 1 or p > a.length for p in anchors):
        raise SystemExit(f"anchors {anchors} outside 1..{a.length}")
    if len(anchors) >= a.length:
        raise SystemExit("every position is an anchor; nothing to compare against")
    device = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")

    lib = pd.read_csv(_os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
        "resources", "HLA_library.csv"))
    lib.columns = [c.strip() for c in lib.columns]
    pseudo = dict(zip(lib["Allele Name"], lib["MHC pseudo-seq"]))

    df = pd.read_csv(a.truth)
    df = df[(df.label == 1) & (df.peptide.str.len() == a.length)]
    df = df[df.allele.isin(pseudo)]
    if df.empty:
        raise SystemExit(f"no positive {a.length}-mers with a known allele in {a.truth}")
    df = df.sample(n=min(a.n_peptides * 3, len(df)), random_state=a.seed)

    print(f"model:")
    net = load_model(a.params_dir, a.tag, a.fold, device)

    peps = df.peptide.tolist(); mhcs = [pseudo[x] for x in df.allele]
    base = score(net, peps, mhcs, device)
    keep = base >= a.min_score
    print(f"\n{len(df):,} candidate positive {a.length}-mers; "
          f"{keep.sum():,} scored >= {a.min_score}")
    if keep.sum() < 30:
        raise SystemExit("too few peptides above --min_score to test reliably")
    idx = np.where(keep)[0][:a.n_peptides]
    peps = [peps[i] for i in idx]; mhcs = [mhcs[i] for i in idx]
    base = base[idx]
    print(f"scanning {len(peps):,} peptides x {a.length} positions x 19 substitutions "
          f"= {len(peps) * a.length * 19:,} forward passes")

    # drop[p, i] = mean over substitutions of (wild-type score - mutant score)
    drop = np.zeros((len(peps), a.length))
    cell = np.zeros((a.length, len(AA)))
    cell_n = np.zeros((a.length, len(AA)))
    for pos in range(a.length):
        mut_p, mut_m, owner, sub = [], [], [], []
        for k, (p, m) in enumerate(zip(peps, mhcs)):
            for j, aa in enumerate(AA):
                if p[pos] == aa:
                    continue
                mut_p.append(p[:pos] + aa + p[pos + 1:]); mut_m.append(m)
                owner.append(k); sub.append(j)
        s = score(net, mut_p, mut_m, device)
        owner = np.array(owner); sub = np.array(sub)
        d = base[owner] - s
        for k in range(len(peps)):
            drop[k, pos] = d[owner == k].mean()
        for j in range(len(AA)):
            sel = sub == j
            if sel.any():
                cell[pos, j] = d[sel].mean(); cell_n[pos, j] = sel.sum()
        print(f"  position {pos + 1}/{a.length}: mean drop {drop[:, pos].mean():+.4f}")

    anchor_cols = [p - 1 for p in anchors]
    other_cols = [i for i in range(a.length) if i not in anchor_cols]
    anc = drop[:, anchor_cols].mean(axis=1)
    oth = drop[:, other_cols].mean(axis=1)
    stat, p = wilcoxon(anc, oth)
    ranks = np.argsort(-drop.mean(axis=0)) + 1

    pd.DataFrame(dict(
        position=np.arange(1, a.length + 1),
        is_anchor=[(i + 1) in anchors for i in range(a.length)],
        mean_drop=drop.mean(axis=0), sd=drop.std(axis=0, ddof=1),
        n_peptides=len(peps),
    )).to_csv(f"{a.outdir}/mutagenesis_positions.csv", index=False)
    pd.DataFrame(cell, index=[f"P{i+1}" for i in range(a.length)],
                 columns=AA).to_csv(f"{a.outdir}/mutagenesis_matrix.csv")
    pd.DataFrame([dict(
        length=a.length, anchors=",".join(map(str, anchors)),
        n_peptides=len(peps), mean_drop_anchor=anc.mean(),
        mean_drop_other=oth.mean(), ratio=anc.mean() / oth.mean() if oth.mean() else np.nan,
        wilcoxon_stat=stat, p_value=p,
        rank_order="".join(f"P{r} " for r in ranks).strip(),
    )]).to_csv(f"{a.outdir}/mutagenesis_summary.csv", index=False)

    print(f"\nanchor positions {anchors}: mean drop {anc.mean():+.4f}")
    print(f"other positions          : mean drop {oth.mean():+.4f}")
    if oth.mean() > 0:
        print(f"ratio {anc.mean() / oth.mean():.2f}x")
    print(f"Wilcoxon paired, n={len(peps)}: stat {stat:.1f}, p = {p:.3e}")
    print(f"positions by effect, largest first: "
          f"{' '.join(f'P{r}' for r in ranks)}")
    if anc.mean() <= oth.mean():
        print("\nThe anchors are NOT the positions this model depends on most. "
              "Report that: it contradicts the attribution reading and is the "
              "result that matters.")
    print(f"\nwrote mutagenesis_positions.csv, mutagenesis_matrix.csv, "
          f"mutagenesis_summary.csv in {a.outdir}")


if __name__ == "__main__":
    main()
