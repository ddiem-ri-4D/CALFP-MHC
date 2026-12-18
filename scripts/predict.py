"""
predict.py
----------
CALFP-MHC  —  Inference entry point

Runs an ensemble of pre-trained CALFP-MHC checkpoints to score peptide–MHC
pairs through the presentation head, and optionally the affinity head.

Usage
-----
Presentation only:
    python predict.py --input peptides.csv --output results.csv

Both heads:
    python predict.py --input peptides.csv --output results.csv --BA True

GPU inference:
    python predict.py --input peptides.csv --output results.csv --gpu True

Input format
------------
CSV file with columns:
    peptide  — amino acid sequence, length 7–25, standard residues only
    allele   — HLA allele name (must be present in HLA_library.csv)

TSV and Parquet files are also accepted (auto-detected by extension).

Output format
-------------
CSV with original columns plus:
    presentation_score  — probability of MHC surface display (> 0.5 = presented)
    affinity_score      — rescaled IC50 / %Rank target (with --BA True)
"""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))


import argparse
import os
import sys
import torch
import numpy as np
from tqdm import tqdm

from calfp.models.presentation_model import CALFP_PS
from calfp.models.affinity_model import CALFP_BA
from calfp.models.paper_model import PaperCALFP
from calfp.data.data_utils import (load_input, run_presentation_inference,
                                   run_affinity_inference)


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='predict.py',
        description=(
            'CALFP-MHC: predict peptide–MHC presentation probability '
            'for HLA class I and class II.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--input', required=True, metavar='FILE',
        help='Input CSV / TSV / Parquet file (columns: peptide, allele).')
    p.add_argument(
        '--output', required=True, metavar='FILE',
        help='Output CSV file path.')
    p.add_argument(
        '--gpu', default='auto', metavar='BOOL',
        help='Use GPU for inference: True, False or auto  (default: auto, '
             'which uses a GPU when torch reports one and the CPU otherwise).')
    p.add_argument(
        '--params_dir', default=None, metavar='DIR',
        help='Directory holding the checkpoints (default: <repo>/params).')
    p.add_argument(
        '--tag', default='', metavar='STR',
        help="Checkpoint filename suffix, e.g. --tag demo loads el_fold0_demo.params.")
    p.add_argument(
        '--BA', default='False', metavar='BOOL',
        help='Also run the affinity head: True or False (default: False). '
             'Needs paper_ba_fold*.params, or ba_fold*.params for crossattn.')
    p.add_argument(
        '--arch', default='paper', choices=['paper', 'crossattn'],
        help="'paper' selects the architecture specified by the equations in "
             "Methods, loading paper_fold*.params; 'crossattn' selects the "
             "cross-attention architecture in encoder.py, loading "
             "el_fold*.params.")
    p.add_argument(
        '--no_positional', action='store_true',
        help='Must match the checkpoint (ablation variants trained without PE).')
    p.add_argument(
        '--no_selfattn', action='store_true',
        help='Must match the checkpoint.')
    p.add_argument(
        '--no_crossattn', action='store_true',
        help='Must match the checkpoint.')
    p.add_argument(
        '--calibrator', default=None,
        help='JSON calibrator from scripts/recalibrate.py. When given, the '
             'presentation score is mapped through it so the output reads as '
             'a calibrated probability. The mapping is monotone and does not '
             'change the ranking.')
    p.add_argument(
        '--folds', default=None, metavar='LIST',
        help='Comma-separated fold indices to ensemble, e.g. "0" or "0,1,2,3,4". '
             'Default: every fold found in --params_dir.')
    return p


# ── Helpers ───────────────────────────────────────────────────────────────────

def _str_to_bool(s: str) -> bool:
    return s.strip().lower() in ('true', '1', 'yes')


def _resolve_folds(params_dir: str, prefix: str, tag: str, folds_arg):
    """Work out which fold checkpoints are actually present."""
    suffix = f'_{tag}' if tag else ''
    if folds_arg:
        folds = [int(x) for x in str(folds_arg).split(',') if x.strip() != '']
    else:
        folds = [f for f in range(10)
                 if os.path.isfile(os.path.join(
                     params_dir, f'{prefix}_fold{f}{suffix}.params'))]
    paths = []
    for f in folds:
        pth = os.path.join(params_dir, f'{prefix}_fold{f}{suffix}.params')
        if not os.path.isfile(pth):
            print(f'[ERROR] Checkpoint not found: {pth}', file=sys.stderr)
            sys.exit(1)
        paths.append(pth)
    if not paths:
        print(
            f'[ERROR] No {prefix}_fold*{suffix}.params found in "{params_dir}". '
            f'Train one first, e.g.:\n'
            f'  python scripts/train_presentation.py --train_csv train.csv '
            f'--val_csv val.csv --output_dir {params_dir} --fold 0',
            file=sys.stderr)
        sys.exit(1)
    return paths


def _load_paper(params_path, device):
    ckpt = torch.load(params_path, map_location=device, weights_only=False)
    cfg = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    # Checkpoints written before the ablation flags existed do not record
    # them. Loading such a file rebuilds the default architecture, which can
    # silently differ from the one that was trained, so say so rather than
    # returning predictions from the wrong graph.
    for key, default in (('encoding', 'fingerprint'), ('use_backbone', True), ('pe_mode', 'add')):
        if key not in cfg:
            print(f"  warning: {os.path.basename(params_path)} records no "
                  f"'{key}'; assuming {default!r}. Retrain if the checkpoint "
                  f"used a different setting.")
    net = PaperCALFP(**cfg)
    net.load_state_dict(state)
    return net.to(device).eval()


@torch.no_grad()
def _paper_affinity(net, loader, device) -> np.ndarray:
    """Scalar output of the affinity head."""
    out = []
    for pep, mhc in loader:
        out.append(net.forward_affinity(pep.to(device), mhc.to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def _paper_inference(net, loader, device) -> np.ndarray:
    """PaperCALFP returns a single logit, so apply sigmoid rather than a
    two-class softmax."""
    out = []
    for pep, mhc in loader:
        out.append(torch.sigmoid(net(pep.to(device), mhc.to(device))).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def _load_model(model_cls, params_path: str,
                device: torch.device, **model_kw) -> torch.nn.Module:
    net = model_cls(**model_kw)
    try:
        net.load_state_dict(
            torch.load(params_path, map_location=device, weights_only=True))
    except RuntimeError as exc:
        print(
            f'[ERROR] "{params_path}" does not match the current model '
            f'architecture (fingerprint input, fp_dim=4263). The .params '
            f'files under params/ belong to an earlier architecture and are '
            f'NOT compatible with this pipeline — retrain before using this '
            f'script.\n'
            f'If this is an ablation checkpoint, pass the SAME flags used for '
            f'training.\nOriginal error: {exc}',
            file=sys.stderr,
        )
        sys.exit(1)
    net.to(device)
    net.eval()
    return net


# ── Main ──────────────────────────────────────────────────────────────────────


def _apply_calibrator(scores, path):
    """Map raw presentation scores through a calibrator fitted by
    scripts/recalibrate.py. The mapping is monotone, so it changes the
    probabilities without reordering the predictions: ROC-AUC is unchanged
    and only the numbers read as probabilities move."""
    import json
    import numpy as np
    with open(path) as fh:
        c = json.load(fh)
    method = c.get('method')
    if method == 'platt':
        z = np.log(np.clip(scores, 1e-6, 1 - 1e-6)
                   / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
        out = 1.0 / (1.0 + np.exp(-(c['a'] * z + c['b'])))
    elif method == 'isotonic':
        out = np.interp(scores, np.asarray(c['x']), np.asarray(c['y']))
    else:
        raise SystemExit(f"{path}: unknown calibrator method {method!r}")
    print(f"  applied {method} calibrator from {os.path.basename(path)} "
          f"(fitted on {c.get('n_fit', '?')} pairs)")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def main():
    args   = build_parser().parse_args()
    if str(args.gpu).lower() == 'auto':
        use_gpu = torch.cuda.is_available()
    else:
        use_gpu = _str_to_bool(args.gpu)
        if use_gpu and not torch.cuda.is_available():
            print('[WARNING] --gpu True but torch.cuda.is_available() is False; '
                  'scoring on the CPU instead.')
            use_gpu = False
    device = torch.device('cuda' if use_gpu else 'cpu')

    repo_root    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    hla_lib_path = os.path.join(repo_root, 'resources', 'HLA_library.csv')
    params_dir   = args.params_dir or os.path.join(repo_root, 'params')
    log_path     = os.path.join(os.getcwd(), 'error.log')

    if not os.path.isfile(args.input):
        print(f'[ERROR] Input file not found: {args.input}', file=sys.stderr)
        sys.exit(1)

    # ── Load and validate input ────────────────────────────────────────────
    df, loader = load_input(args.input, hla_lib_path, log_path)

    # ── Presentation score  (5-fold ensemble) ─────────────────────────────
    run_ba = _str_to_bool(args.BA)
    prefix = 'paper_el' if args.arch == 'paper' else 'el'
    ps_paths = _resolve_folds(params_dir, prefix, args.tag, args.folds)
    print(f'\nPredicting presentation scores  [device: {device}, '
          f'{len(ps_paths)}-fold ensemble]')
    ps_scores = np.zeros(len(df), dtype=np.float32)
    if args.arch == 'paper':
        for params_path in tqdm(ps_paths, desc='PS folds', unit='fold'):
            ps_scores += _paper_inference(_load_paper(params_path, device),
                                          loader, device)
    else:
        model_kw = dict(
            use_positional=not args.no_positional,
            use_selfattn=not args.no_selfattn,
            use_crossattn=not args.no_crossattn,
        )
        for params_path in tqdm(ps_paths, desc='PS folds', unit='fold'):
            net = _load_model(CALFP_PS, params_path, device, **model_kw)
            ps_scores += run_presentation_inference(net, loader, device)
    ps_scores = ps_scores / len(ps_paths)
    if args.calibrator:
        if not os.path.isfile(args.calibrator):
            print(f'[ERROR] Calibrator not found: {args.calibrator}', file=sys.stderr)
            sys.exit(1)
        ps_scores = _apply_calibrator(ps_scores, args.calibrator)
    df['presentation_score'] = ps_scores

    # ── Write output ───────────────────────────────────────────────────────
    if run_ba:
        ba_prefix = 'paper_ba' if args.arch == 'paper' else 'ba'
        ba_paths = _resolve_folds(params_dir, ba_prefix, args.tag, args.folds)
        print(f'\nPredicting affinity scores  [device: {device}, '
              f'{len(ba_paths)}-fold ensemble]')
        ba_scores = np.zeros(len(df), dtype=np.float32)
        for params_path in tqdm(ba_paths, desc='BA folds', unit='fold'):
            if args.arch == 'paper':
                ba_scores += _paper_affinity(_load_paper(params_path, device),
                                             loader, device)
            else:
                net = _load_model(CALFP_BA, params_path, device)
                ba_scores += run_affinity_inference(net, loader, device)
        df['affinity_score'] = ba_scores / len(ba_paths)

    out_cols = ['peptide', 'allele', 'presentation_score']
    if run_ba:
        out_cols.append('affinity_score')

    out_path = args.output
    df[out_cols].to_csv(out_path, index=False)
    print(f'\nResults written to: {out_path}')
    print(f'Total pairs scored: {len(df)}')


if __name__ == '__main__':
    main()
