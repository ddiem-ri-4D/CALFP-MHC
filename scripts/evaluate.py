"""
evaluate.py
-----------
Score one or more CALFP-MHC checkpoints on the same labelled test set and
report ROC-AUC, PR-AUC and pairwise DeLong tests.

Used for ablation tables, where variants are compared with one another, and for
the main benchmark, where baselines are first harmonised with calfp_rescore.py.

Example:
    python scripts/evaluate.py --test_csv demo_test.csv \
        --params_dir params_ablation \
        --variant full:el_fold0_full.params \
        --variant nosupcon:el_fold0_nosupcon.params
"""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import torch

from calfp.models.presentation_model import CALFP_PS
from calfp.models.paper_model import PaperCALFP
from calfp.data.train_data_utils import load_hla_library, read_labeled_file
from calfp.data.data_utils import encode_sequence, PEP_MAX_LEN, MHC_PSEUDO_LEN


def parse_variant(spec):
    """'name:checkpoint.params[:--no_positional,--no_selfattn]' -> dict"""
    parts = spec.split(':')
    name, ckpt = parts[0], parts[1]
    kw = dict(use_positional=True, use_selfattn=True, use_crossattn=True)
    for flag in (parts[2].split(',') if len(parts) > 2 else []):
        flag = flag.strip()
        if flag == '--no_positional':
            kw['use_positional'] = False
        elif flag == '--no_selfattn':
            kw['use_selfattn'] = False
        elif flag == '--no_crossattn':
            kw['use_crossattn'] = False
        elif flag:
            raise ValueError(f'Unrecognised flag: {flag}')
    return dict(name=name, ckpt=ckpt, kw=kw)


@torch.no_grad()
def score(ckpt_path, kw, pep, mhc, device, arch='paper', head='el', batch_size=256):
    if arch == 'paper':
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt \
            else ckpt
        net = PaperCALFP(**cfg)
        net.load_state_dict(state)
        net.to(device).eval()
        out = []
        for i in range(0, len(pep), batch_size):
            P = pep[i:i + batch_size].to(device)
            M = mhc[i:i + batch_size].to(device)
            if head == 'ba':
                out.append(net.forward_affinity(P, M).cpu())
            else:
                out.append(torch.sigmoid(net(P, M)).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    net = CALFP_PS(**kw)
    net.load_state_dict(torch.load(ckpt_path, map_location=device,
                                   weights_only=True))
    net.to(device).eval()
    out = []
    for i in range(0, len(pep), batch_size):
        logits = net(pep[i:i + batch_size].to(device),
                     mhc[i:i + batch_size].to(device))
        out.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_csv', required=True,
                    help='Must contain columns peptide, allele, label.')
    ap.add_argument('--hla_lib', default='resources/HLA_library.csv')
    ap.add_argument('--params_dir', default='params')
    ap.add_argument('--variant', action='append', required=True,
                    help='name:checkpoint[:flags], repeated once per variant.')
    ap.add_argument('--arch', default='paper', choices=['paper', 'crossattn'])
    ap.add_argument('--head', default='el', choices=['el', 'ba'],
                    help="Which head to score. 'ba' reports the raw affinity "
                         "output, so use regression metrics rather than AUC.")
    ap.add_argument('--reference', default=None,
                    help='Variant used as the DeLong reference. Defaults to the '
                         'first one given.')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out_prefix', default='eval')
    a = ap.parse_args()

    df = read_labeled_file(a.test_csv)
    lib = load_hla_library(a.hla_lib)
    unknown = set(df['allele']) - set(lib)
    if unknown:
        sys.exit(f'Alleles absent from the HLA library: {sorted(unknown)[:5]}')

    pep = torch.stack([encode_sequence(p, PEP_MAX_LEN) for p in df['peptide']])
    mhc = torch.stack([encode_sequence(lib[al], MHC_PSEUDO_LEN)
                       for al in df['allele']])
    y = df['label'].astype(int).to_numpy()
    device = torch.device(a.device)

    scores = {}
    for spec in a.variant:
        v = parse_variant(spec)
        path = v['ckpt'] if os.path.isabs(v['ckpt']) or os.path.isfile(v['ckpt']) \
            else os.path.join(a.params_dir, v['ckpt'])
        print(f"[{v['name']}] {path}  {v['kw']}")
        scores[v['name']] = score(path, v['kw'], pep, mhc, device,
                                  arch=a.arch, head=a.head)

    sys.path.insert(0, os.getcwd())
    try:
        from calfp_stats import compare_predictors
    except ImportError:
        sys.exit('calfp_stats.py not found. Copy it into the working directory.')

    res = compare_predictors(y, scores,
                             reference=a.reference or list(scores)[0],
                             n_boot=1000)
    print('\n== Metrics ==')
    print(res['per_model'].round(4).to_string(index=False))
    print('\n== DeLong pairwise (BH-corrected) ==')
    print(res['pairwise'].round(4).to_string(index=False))

    res['per_model'].to_csv(f'{a.out_prefix}_metrics.csv', index=False)
    res['pairwise'].to_csv(f'{a.out_prefix}_delong.csv', index=False)
    pd.DataFrame({'peptide': df['peptide'], 'allele': df['allele'],
                  'label': y, **scores}).to_csv(
        f'{a.out_prefix}_scores.csv', index=False)
    print(f'\nWrote {a.out_prefix}_metrics.csv, {a.out_prefix}_delong.csv and '
          f'{a.out_prefix}_scores.csv')


if __name__ == '__main__':
    main()
