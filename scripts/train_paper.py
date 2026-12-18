"""
train_paper.py
--------------
Two-stage training for PaperCALFP, the architecture specified by the equations
in Methods (see calfp/models/paper_model.py).

Stage 1: supervised contrastive pre-training, equation (11).
Stage 2: fine-tuning one of the two heads of Figure 2e on the shared encoder.
         --head el  presentation, y^ = sigma(W.g + b), binary cross-entropy
         --head ba  affinity,     a^ = W_a.g + b_a,    MSE + Pearson loss

Both heads start from the same stage-1 encoder, so run stage 1 once and
fine-tune each head on its own labels.

Example:
    python scripts/train_paper.py \
        --train_csv train.csv --val_csv val.csv \
        --output_dir params_paper --fold 0 \
        --epochs_pretrain 30 --epochs_finetune 100 \
        --batch_size 256 --lr_pretrain 1e-4 --lr_finetune 1e-4 \
        --core_len 9
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, copy, os, time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from calfp.models.paper_model import PaperCALFP, PaperProjectionHead
from calfp.losses.supcon_loss import SupConLoss
from calfp.data.train_data_utils import (
    LabeledPepMHCDataset, load_hla_library, read_labeled_file, pearson_loss)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train_csv', required=True)
    p.add_argument('--val_csv', required=True)
    p.add_argument('--hla_lib', default='resources/HLA_library.csv')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--output_dir', default='params_paper')
    p.add_argument('--epochs_pretrain', type=int, default=30)
    p.add_argument('--epochs_finetune', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr_pretrain', type=float, default=1e-4)
    p.add_argument('--lr_finetune', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--temperature', type=float, default=0.07)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    # architecture
    p.add_argument('--core_len', type=int, default=9,
                   help='k, the binding core length in equations (2) and (3).')
    p.add_argument('--model_dim', type=int, default=256, help='d_b')
    p.add_argument('--num_heads', type=int, default=8)
    p.add_argument('--mlp_hidden', type=int, default=800)
    p.add_argument('--kernel_size', type=int, default=9)
    p.add_argument('--conv_channels', type=int, default=0,
                   help='0 for a pure depth-wise block; a positive value adds a '
                        'pointwise expansion.')
    p.add_argument('--dropout', type=float, default=0.2)
    # ablation variants
    p.add_argument('--head', default='el', choices=['el', 'ba'],
                   help="'el' trains the presentation head on 0/1 labels; "
                        "'ba' trains the affinity head on a continuous target.")
    p.add_argument('--pearson_weight', type=float, default=1.0,
                   help='Weight of the Pearson term beside MSE for --head ba.')
    p.add_argument('--encoding', choices=['fingerprint', 'onehot'],
                   default='fingerprint',
                   help='Residue representation. "onehot" is the '
                        'matched-capacity control: a '
                        'learned embedding of the same width replaces the '
                        'frozen cheminformatics table.')
    p.add_argument('--trainable_fingerprint', action='store_true',
                   help='Let the cheminformatics table be updated during '
                        'training instead of holding it fixed. Use this to '
                        'separate chemical content from adaptability when '
                        'comparing against --encoding onehot.')
    p.add_argument('--pe_mode', choices=['add', 'disjoint', 'block'], default='add',
                   help="How the sinusoidal positional encoding enters the residue "
                        "representation. 'add' sums it onto every fingerprint bit. "
                        "'disjoint' writes it into the bits that are constant across "
                        "all twenty residues, leaving every informative bit purely "
                        "chemical so that bit-level attribution stays interpretable.")
    p.add_argument('--pe_width', type=int, default=128,
                   help="Width of the positional band for --pe_mode block.")
    p.add_argument('--no_backbone', action='store_true',
                   help='Ablation: remove the bottleneck transformer and send '
                        'the MHC-conditioned windows straight to the residual '
                        'block.')
    p.add_argument('--no_positional', action='store_true',
                   help='Drop the sinusoidal positional encoding of equation (1).')
    p.add_argument('--no_supcon', action='store_true',
                   help='Skip stage 1, giving the "no contrastive pre-training" '
                        'control.')
    p.add_argument('--unfreeze_encoder', action='store_true',
                   help='Fine-tune the encoder together with the head in '
                        'stage 2. The default follows Figure 2d: the encoder '
                        'is frozen and only the head is trained. Implied by '
                        '--no_supcon, where a frozen random encoder would make '
                        'the control meaningless.')
    p.add_argument('--tag', default='')
    return p


def make_loaders(args):
    lib = load_hla_library(args.hla_lib)
    tr = LabeledPepMHCDataset(read_labeled_file(args.train_csv), lib)
    va = LabeledPepMHCDataset(read_labeled_file(args.val_csv), lib)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers)
    return (DataLoader(tr, shuffle=True, drop_last=True, **kw),
            DataLoader(va, shuffle=False, **kw))


def stage1_pretrain(net, proj, loader, args, device, binary_labels=None):
    print(f'\n[Stage 1] SupCon - {args.epochs_pretrain} epochs, '
          f'tau={args.temperature}, lr={args.lr_pretrain}')
    crit = SupConLoss(temperature=args.temperature)
    opt = torch.optim.Adam(list(net.parameters()) + list(proj.parameters()),
                           lr=args.lr_pretrain, weight_decay=args.weight_decay)
    for ep in range(args.epochs_pretrain):
        net.train(); proj.train()
        t0 = time.time()
        tot, nb = 0.0, 0
        for pep, mhc, lab in loader:
            pep, mhc, lab = pep.to(device), mhc.to(device), lab.to(device)
            if binary_labels is not None:
                lab = binary_labels(lab)
            if lab.unique().numel() < 2:
                continue
            opt.zero_grad()
            loss = crit(proj(net.encode(pep, mhc)), lab)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f'  epoch {ep+1:3d}/{args.epochs_pretrain}  '
              f'supcon_loss={tot/max(nb,1):.4f}  ({time.time()-t0:.1f}s)')
    return net


@torch.no_grad()
def eval_loss(net, loader, device, crit, head):
    net.eval(); tot, n = 0.0, 0
    fwd = net.forward if head == 'el' else net.forward_affinity
    for pep, mhc, lab in loader:
        pred = fwd(pep.to(device), mhc.to(device))
        tot += crit(pred, lab.to(device).float()).item(); n += 1
    return tot / max(n, 1)


def make_criterion(args):
    """
    Figure 2e: the presentation head is trained with binary cross-entropy and
    the affinity head with MSE plus a Pearson correlation term.
    """
    if args.head == 'el':
        return nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    def ba_loss(pred, target):
        return mse(pred, target) + args.pearson_weight * pearson_loss(pred, target)
    return ba_loss


def stage2_finetune(net, tr, va, args, device):
    # Figure 2d: "Frozen encoder + 2 independent linear heads". With
    # --no_supcon the encoder is randomly initialised, so freezing it would
    # train a head on random features and would not isolate the effect of
    # contrastive pre-training; that case trains end-to-end instead.
    freeze = not args.unfreeze_encoder and not args.no_supcon
    mode = 'frozen encoder, head only' if freeze else 'end-to-end'
    print(f'\n[Stage 2] Fine-tune {args.head.upper()} head ({mode}) - up to '
          f'{args.epochs_finetune} epochs, patience={args.patience}, '
          f'lr={args.lr_finetune}')

    head_mod = net.classifier if args.head == 'el' else net.affinity_head
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
        for p in head_mod.parameters():
            p.requires_grad = True
        params = head_mod.parameters()
    else:
        for p in net.parameters():
            p.requires_grad = True
        params = net.parameters()

    opt = torch.optim.Adam(params, lr=args.lr_finetune,
                           weight_decay=args.weight_decay)
    crit = make_criterion(args)
    fwd = net.forward if args.head == 'el' else net.forward_affinity
    best, best_state, bad = float('inf'), copy.deepcopy(net.state_dict()), 0

    for ep in range(args.epochs_finetune):
        t0 = time.time(); net.train()
        if freeze:
            net.seq_encoder.eval(); net.backbone.eval(); net.resblock.eval()
        tot, nb = 0.0, 0
        for pep, mhc, lab in tr:
            pep, mhc, lab = pep.to(device), mhc.to(device), lab.to(device).float()
            opt.zero_grad()
            loss = crit(fwd(pep, mhc), lab)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        vl = eval_loss(net, va, device, crit, args.head)
        print(f'  epoch {ep+1:3d}/{args.epochs_finetune}  '
              f'train_loss={tot/max(nb,1):.4f}  val_loss={vl:.4f}  '
              f'({time.time()-t0:.1f}s)')
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f'  Early stopping at epoch {ep+1}.'); break
    net.load_state_dict(best_state)
    return net, best


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)

    # Falling back to CPU without saying so turns a two-hour job into a
    # multi-day one that still looks like it is working, so say which device
    # was chosen and why, and stop outright when a GPU was asked for and is
    # not usable.
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        built = torch.version.cuda
        msg = ["ERROR: --device cuda was requested but torch.cuda.is_available() is False.",
               f"  torch {torch.__version__}, built for CUDA {built}"]
        if built is None:
            msg.append("  This is a CPU-only build of torch. Install a CUDA build.")
        else:
            msg.append("  Usually the driver on this node is older than the CUDA version")
            msg.append("  this torch was built against. Check `nvidia-smi` for the driver's")
            msg.append("  CUDA version and install a torch built for that version or older,")
            msg.append("  for example:")
            msg.append("    pip install --force-reinstall torch \\")
            msg.append("        --index-url https://download.pytorch.org/whl/cu121")
        msg.append("  To train on CPU on purpose, pass --device cpu. Expect it to be")
        msg.append("  roughly two orders of magnitude slower.")
        raise SystemExit("\n".join(msg))

    device = torch.device(args.device)
    if device.type == 'cuda':
        print(f'[device] {torch.cuda.get_device_name(device)}  '
              f'torch {torch.__version__} / CUDA {torch.version.cuda}')
    else:
        print(f'[device] CPU, torch {torch.__version__}  '
              f'(training on CPU is far slower; this is only sensible for a smoke test)')
    os.makedirs(args.output_dir, exist_ok=True)

    tr, va = make_loaders(args)
    net = PaperCALFP(
        core_len=args.core_len, model_dim=args.model_dim,
        num_heads=args.num_heads, mlp_hidden=args.mlp_hidden,
        kernel_size=args.kernel_size, conv_channels=args.conv_channels,
        dropout=args.dropout, use_positional=not args.no_positional,
        encoding=args.encoding, use_backbone=not args.no_backbone,
        trainable_fingerprint=args.trainable_fingerprint,
        pe_mode=args.pe_mode, pe_width=args.pe_width,
    ).to(device)
    n_par = sum(p.numel() for p in net.parameters())
    print(f'[config] PaperCALFP  head={args.head} k={args.core_len} d_b={args.model_dim} '
          f'h={args.num_heads} mlp={args.mlp_hidden} enc={args.encoding} '
          f'backbone={not args.no_backbone} '
          f'supcon={not args.no_supcon} | params = {n_par:,}')

    if args.no_supcon:
        print('\n[Stage 1] SKIPPED (--no_supcon).')
    else:
        proj = PaperProjectionHead(in_dim=net.d, hidden_dim=args.mlp_hidden).to(device)
        # SupCon needs binder / non-binder labels; a continuous affinity target
        # is thresholded at its median so stage 1 is comparable for both heads.
        binfn = None if args.head == 'el' else (lambda t: (t > t.median()).long())
        net = stage1_pretrain(net, proj, tr, args, device, binary_labels=binfn)

    net, best = stage2_finetune(net, tr, va, args, device)

    tag = f'_{args.tag}' if args.tag else ''
    # Every argument that changes the architecture must be recorded here, or
    # inference rebuilds a different model and either fails to load the
    # weights or, worse, loads them into the wrong graph without complaining.
    cfg = dict(encoding=args.encoding, use_backbone=not args.no_backbone,
               trainable_fingerprint=args.trainable_fingerprint,
               pe_mode=args.pe_mode, pe_width=args.pe_width,
               core_len=args.core_len, model_dim=args.model_dim,
               num_heads=args.num_heads, mlp_hidden=args.mlp_hidden,
               kernel_size=args.kernel_size, conv_channels=args.conv_channels,
               dropout=args.dropout, use_positional=not args.no_positional)
    cfg_head = args.head
    out = os.path.join(args.output_dir, f'paper_{args.head}_fold{args.fold}{tag}.params')
    torch.save({'state_dict': net.state_dict(), 'config': cfg,
                'head': cfg_head}, out)
    print(f'\nSaved: {out}  (best val loss = {best:.4f})')
    print('The checkpoint stores its architecture config, so inference '
          'reconstructs the same model.')


if __name__ == '__main__':
    main()
