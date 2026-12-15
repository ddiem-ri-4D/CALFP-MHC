#!/usr/bin/env python3
"""
attribution.py - integrated gradients with a position-matched baseline.

The sinusoidal positional encoding is added to bits that mark the presence or
absence of a substructure, so a coordinate of the residue representation
carries chemistry and position together. Integrated gradients against a zero
baseline therefore attributes both at once, and a bit-level chemical reading of
the result is confounded by position.

The fix is the baseline, not the architecture. Integrated gradients measures
the change from a baseline, so any component the baseline shares with the input
cancels. A baseline that carries the same positional encoding and chemically
neutral residues leaves only the chemical contribution.

This script computes both so the difference can be seen:

  zero      the usual baseline, an all-zero representation. Chemistry and
            position together.
  neutral   the same positional encoding as the input, with every residue
            replaced by the mean fingerprint over the twenty residues.
            Position cancels; what remains is chemistry.

Report the neutral baseline when making chemical claims about particular bits.

Usage:
  python3 scripts/attribution.py --input peptides.csv --params_dir params_real2 \
      --tag mhci_trainable --steps 64 --out attribution.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
import pandas as pd
import torch

from calfp.data.data_utils import encode_sequence, PEP_MAX_LEN, MHC_PSEUDO_LEN
from calfp.encoding.fingerprint_encoder import AA_TO_IDX
from calfp.models.paper_model import PaperCALFP, _FP_TABLE, PAD_IDX


def load_model(params_dir, tag, fold, device):
    suffix = f"_{tag}" if tag else ""
    path = _os.path.join(params_dir, f"paper_el_fold{fold}{suffix}.params")
    if not _os.path.isfile(path):
        raise SystemExit(f"checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    state = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    net = PaperCALFP(**cfg)
    net.load_state_dict(state)
    return net.to(device).eval()


def baselines(net, pep_ids, device):
    """Return (zero, neutral) baselines in representation space."""
    X, mask = net.seq_encoder(pep_ids)
    zero = torch.zeros_like(X)
    # a residue whose fingerprint is the mean over the twenty real residues
    real = torch.arange(_FP_TABLE.shape[0], device=_FP_TABLE.device) != PAD_IDX
    mean_fp = _FP_TABLE[real].mean(dim=0).to(device)
    enc = net.seq_encoder
    B, L = pep_ids.shape
    x = mean_fp.view(1, 1, -1).expand(B, L, -1).clone()
    if enc.use_positional:
        pe = enc.pe_table[:L].unsqueeze(0).to(device)
        if enc.pe_mode == 'disjoint':
            x = torch.where(enc.pe_slots.view(1, 1, -1), pe.expand(B, L, -1), x)
        elif enc.pe_mode == 'block':
            x = torch.where(enc.pe_block.view(1, 1, -1), pe.expand(B, L, -1), x)
        else:
            x = x + pe
    m = mask.unsqueeze(-1)
    very_large = torch.finfo(x.dtype).max
    lo = x.masked_fill(~m, very_large).amin(dim=1, keepdim=True)
    hi = x.masked_fill(~m, -very_large).amax(dim=1, keepdim=True)
    neutral = ((x - lo) / (hi - lo).clamp_min(1e-8)) * m
    return X, mask, zero, neutral


def integrated_gradients(net, X, mask, mhc_ids, base, steps):
    """IG of the presentation logit with respect to X, against `base`."""
    total = torch.zeros_like(X)
    for k in range(1, steps + 1):
        alpha = k / steps
        xi = (base + alpha * (X - base)).detach().requires_grad_(True)
        logit = net.classifier(net.encode_from_x(xi, mask, mhc_ids)).squeeze(-1)
        g, = torch.autograd.grad(logit.sum(), xi)
        total += g
    return (X - base) * total / steps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV with peptide, allele")
    ap.add_argument("--params_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="attribution.csv")
    a = ap.parse_args()
    device = torch.device("cpu")

    lib = pd.read_csv(_os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
        "resources", "HLA_library.csv"))
    lib.columns = [c.strip() for c in lib.columns]
    pseudo = dict(zip(lib["Allele Name"], lib["MHC pseudo-seq"]))

    df = pd.read_csv(a.input)
    df = df[df.allele.isin(pseudo)].head(a.n)
    if df.empty:
        raise SystemExit("no rows with a known allele")
    net = load_model(a.params_dir, a.tag, a.fold, device)

    rows = []
    for i in range(0, len(df), a.batch):
        chunk = df.iloc[i:i + a.batch]
        pep = torch.stack([encode_sequence(p, PEP_MAX_LEN) for p in chunk.peptide])
        mhc = torch.stack([encode_sequence(pseudo[x], MHC_PSEUDO_LEN) for x in chunk.allele])
        X, mask, zero, neutral = baselines(net, pep, device)
        for name, base in (("zero", zero), ("neutral", neutral)):
            attr = integrated_gradients(net, X.detach(), mask, mhc, base, a.steps)
            per_pos = attr.sum(dim=-1).detach().cpu().numpy()
            for r, (_, row) in enumerate(chunk.iterrows()):
                L = len(row.peptide)
                for pos in range(L):
                    rows.append(dict(peptide=row.peptide, allele=row.allele,
                                     baseline=name, position=pos + 1,
                                     attribution=float(per_pos[r, pos])))
        print(f"  {min(i + a.batch, len(df))}/{len(df)} peptides")

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    piv = out.groupby(["baseline", "position"]).attribution.mean().unstack(0)
    print("\nmean attribution per position:")
    print(piv.round(4).to_string())
    c = piv.corr().iloc[0, 1] if piv.shape[1] == 2 else float("nan")
    print(f"\ncorrelation between the two baselines across positions: {c:.3f}")
    print("A high correlation means the positional term was not driving the "
          "zero-baseline result; a low one means it was, and the neutral "
          "baseline is the one to report.")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
