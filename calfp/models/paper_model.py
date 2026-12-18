"""
paper_model.py
--------------
CALFP-MHC architecture as specified by the equations in Methods.

    (1)  Sequence encoder
         X in R^(L x d), Y in R^(34 x d), d = 4263
         sinusoidal positional encoding added element-wise
         column-normalised to [0, 1]

    (2)  MHC-conditioned kernel
         C = W_g . Y,      W_g in R^(k x 34),   C in R^(k x d)

    (3)  Sliding-window element-wise interaction
         F_t = sum_{j=1..k} X_{t+j-1} (*) C_j,   t = 1 ... L-k+1
         F in R^(T x d),  T = L - k + 1

    (4)  Dimensionality reduction
         U0 = F . W_red,   U0 in R^(T x d_b),   d_b < d

    (5-7) Multi-head self-attention with relative positional bias
         Q = U0 W^Q, K = U0 W^K, V = U0 W^V,   d_k = d_b / h
         Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k) + B) V,   B in R^(T x T)
         H = Concat(head_1 ... head_h) W^O

    (8)  Residual and feed-forward update
         U1 = LN(U0 + H)
         U2 = LN(U1 + MLP(U1))

    (9)  Expansion and convolution refinement
         F~ = ResBlock(F + U2 . W_exp)

    (10) Global pooling
         g = (1/T) sum_t F~_t in R^d

    (11) Stage 1, supervised contrastive projection
         z = W2 sigma(W1 g + b1) + b2,   ||z||_2 = 1

    (12) Stage 2, fine-tuning. The shared encoder is frozen and two
         independent linear heads are attached to the pooled representation,
         as in Figure 2e:
             presentation head   y^ = sigma(W . g + b),  binary cross-entropy
             affinity head       a^ = W_a . g + b_a,     MSE + Pearson loss
         Each head is fine-tuned on its own labels; they share stage 1.

Two points the equations leave open, resolved here by the most literal reading:

    - "ResNet blocks (1-D depth-wise convolutions with identity skip
      connections)" is implemented as a pure depth-wise convolution at
      dimension d (groups = d), with no pointwise expansion. Set
      conv_channels > 0 for a variant with pointwise expansion.

    - "column-normalized to the [0,1] range" is implemented as per-column
      min-max scaling, each column being one fingerprint dimension across
      residue positions, computed over real residues only, with padded rows
      set to zero afterwards.

Padding. L denotes the true peptide length. Batching requires padding, so the
window mask is derived from the true length of each peptide and the pooling in
(10) averages over valid windows only. Without that mask, padded positions
contribute to g.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from calfp.encoding.fingerprint_encoder import (
    AA_TO_IDX, FP_DIM, _FP_TABLE, _build_sinusoidal_table,
)

PAD_IDX = AA_TO_IDX['X']


class PaperSequenceEncoder(nn.Module):
    """
    Equation (1). Maps token indices to fingerprint vectors, adds the
    sinusoidal positional encoding element-wise, applies per-column min-max
    normalisation to [0, 1], and zeroes padded rows.

    No projection is applied here: dimension d = 4263 is preserved until
    equation (4), where W_red is the only reduction.
    """

    def __init__(self, max_len: int = 64, use_positional: bool = True,
                 pe_mode: str = 'add', pe_width: int = 128,
                 encoding: str = 'fingerprint',
                 trainable_fingerprint: bool = False):
        super().__init__()
        if encoding not in ('fingerprint', 'onehot'):
            raise ValueError(f"encoding must be 'fingerprint' or 'onehot', got {encoding!r}")
        self.encoding = encoding
        self.trainable_fingerprint = trainable_fingerprint
        if encoding == 'fingerprint':
            if trainable_fingerprint:
                # The chemical table as a starting point rather than a fixed
                # basis. This separates "chemistry" from "frozen": against the
                # onehot arm it asks whether chemical initialisation beats
                # random initialisation, which the frozen comparison cannot.
                self.fp_table = nn.Parameter(_FP_TABLE.clone())
            else:
                self.register_buffer('fp_table', _FP_TABLE)         # (21, 4263), frozen
        else:
            # Matched-capacity control for the fingerprint table: a one-hot
            # residue identity followed by a learned linear map of the same
            # width, so every later layer is identical. The chemistry is what
            # differs, not the dimensionality.
            self.fp_embed = nn.Embedding(_FP_TABLE.shape[0], FP_DIM, padding_idx=PAD_IDX)
        self.register_buffer('pe_table', _build_sinusoidal_table(max_len, FP_DIM))
        self.use_positional = use_positional
        self.pe_mode = pe_mode
        self.d = FP_DIM
        # MEASURED, pilot scale (8,000 training pairs, 2 + 4 epochs, matched
        # seed and data, 73,220 held-out pairs), ROC-AUC:
        #     add       0.7844      <- the default, keep it
        #     disjoint  0.6966      -0.088 vs add, DeLong p < 1e-300
        #     block     0.6434      -0.141 vs add, DeLong p < 1e-300
        # Both attempts to keep position out of the chemical bits cost
        # accuracy, and the narrow band cost more than the wide one, so
        # dilution does not explain it: the model appears to use the
        # positional shift of the chemical coordinates themselves. These modes
        # are kept only so the result can be reproduced. Do not use them.
        #
        # To read attribution without the positional confound, change the
        # integrated-gradients baseline instead of the architecture: give the
        # baseline the same positional encoding and neutral chemistry, and the
        # positional term cancels in the attribution.
        #
        # 'disjoint' keeps every informative bit purely chemical. Bits that are
        # constant across all twenty residues carry no chemical information and
        # are zeroed by the per-column min-max below, so the positional signal
        # is written into those columns instead of being added on top of the
        # chemistry. Each varying coordinate then still stands for exactly one
        # substructure, which is what bit-level attribution requires.
        if encoding == 'fingerprint':
            # judged over the twenty real residues only; the padding row is not
            # a residue and must not decide whether a bit carries chemistry
            real = torch.arange(_FP_TABLE.shape[0]) != PAD_IDX
            rows = _FP_TABLE[real]
            varies = (rows.amax(dim=0) != rows.amin(dim=0))
        else:
            varies = torch.ones(FP_DIM, dtype=torch.bool)
        # persistent=False keeps this out of state_dict: it is derived from the
        # fingerprint table, not learned, and saving it would stop every
        # checkpoint written before this option existed from loading.
        self.register_buffer('pe_slots', ~varies, persistent=False)
        # 'block' is the corrected form of the same idea: give position a narrow
        # band of the constant columns instead of all of them, so the chemistry
        # is not diluted. pe_width sets the band.
        slots = (~varies).nonzero(as_tuple=True)[0]
        if pe_mode in ('disjoint', 'block') and use_positional and len(slots) == 0:
            raise ValueError(
                f"pe_mode={pe_mode!r} needs at least one constant bit to carry the "
                "positional signal, but every bit varies across residues.")
        if pe_mode == 'block':
            if pe_width > len(slots):
                raise ValueError(
                    f"pe_width={pe_width} exceeds the {len(slots)} constant bits "
                    "available to carry position.")
            keep = torch.zeros(FP_DIM, dtype=torch.bool)
            keep[slots[:pe_width]] = True
            self.pe_slots = None
            self.register_buffer('pe_block', keep, persistent=False)

    def forward(self, token_ids: torch.Tensor):
        """
        Args:
            token_ids: (B, L) LongTensor of amino acid indices.
        Returns:
            x:    (B, L, d) normalised residue representations.
            mask: (B, L) bool, True for real residues.
        """
        B, L = token_ids.shape
        mask = token_ids.ne(PAD_IDX)

        x = self.fp_table[token_ids] if self.encoding == 'fingerprint' \
            else self.fp_embed(token_ids)
        if self.use_positional:
            pe = self.pe_table[:L].unsqueeze(0)
            if self.pe_mode == 'disjoint':
                x = torch.where(self.pe_slots.view(1, 1, -1), pe.expand(B, L, -1), x)
            elif self.pe_mode == 'block':
                x = torch.where(self.pe_block.view(1, 1, -1), pe.expand(B, L, -1), x)
            else:
                x = x + pe

        m = mask.unsqueeze(-1)
        very_large = torch.finfo(x.dtype).max
        col_min = x.masked_fill(~m, very_large).amin(dim=1, keepdim=True)
        col_max = x.masked_fill(~m, -very_large).amax(dim=1, keepdim=True)
        x = (x - col_min) / (col_max - col_min).clamp_min(1e-8)
        x = x * m
        return x, mask


class MHCConditionedInteraction(nn.Module):
    """
    Equations (2) and (3).

    C = W_g . Y projects the 34-position pseudo-sequence onto k kernel rows.
    F_t is then the element-wise product of each length-k peptide window with
    that kernel, summed over the window. Implemented with unfold rather than a
    Python loop; equivalence to the literal summation is asserted in
    verify_install.sh.
    """

    def __init__(self, core_len: int = 9, mhc_len: int = 34):
        super().__init__()
        self.k = core_len
        self.W_g = nn.Parameter(torch.empty(core_len, mhc_len))
        nn.init.xavier_uniform_(self.W_g)

    def forward(self, X: torch.Tensor, Y: torch.Tensor, pep_mask: torch.Tensor):
        """
        Args:
            X:        (B, L, d) peptide representation.
            Y:        (B, 34, d) MHC pseudo-sequence representation.
            pep_mask: (B, L) bool, True for real residues.
        Returns:
            Fmat:     (B, T, d) interaction matrix, T = L - k + 1.
            win_mask: (B, T) bool, True where the window lies entirely within
                      the real peptide.
        """
        B, L, d = X.shape
        k = self.k
        if L < k:
            raise ValueError(f'Padded peptide length {L} < binding core length {k}.')

        C = torch.einsum('km,bmd->bkd', self.W_g, Y)                # (B, k, d)

        windows = X.unfold(dimension=1, size=k, step=1)             # (B, T, d, k)
        windows = windows.permute(0, 1, 3, 2)                       # (B, T, k, d)
        Fmat = (windows * C.unsqueeze(1)).sum(dim=2)                # (B, T, d)

        win_mask = pep_mask.unfold(1, k, 1).all(dim=-1)             # (B, T)
        empty = ~win_mask.any(dim=1)
        if empty.any():
            win_mask[empty, 0] = True
        return Fmat, win_mask


class BottleneckTransformer(nn.Module):
    """Equations (4) to (8), plus the W_exp factor of equation (9)."""

    def __init__(self, d: int = FP_DIM, d_b: int = 256, num_heads: int = 8,
                 mlp_hidden: int = 800, dropout: float = 0.2,
                 max_T: int = 32):
        super().__init__()
        if d_b % num_heads:
            raise ValueError(f'd_b={d_b} is not divisible by num_heads={num_heads}.')
        self.d_b, self.h = d_b, num_heads
        self.d_k = d_b // num_heads

        self.W_red = nn.Linear(d, d_b, bias=False)
        self.W_Q = nn.Linear(d_b, d_b, bias=False)
        self.W_K = nn.Linear(d_b, d_b, bias=False)
        self.W_V = nn.Linear(d_b, d_b, bias=False)
        self.W_O = nn.Linear(d_b, d_b, bias=False)

        # B in R^(T x T), parameterised by relative distance and shared
        # across heads.
        self.rel_bias = nn.Parameter(torch.zeros(2 * max_T - 1))
        self.max_T = max_T

        self.ln1 = nn.LayerNorm(d_b)
        self.ln2 = nn.LayerNorm(d_b)
        self.mlp = nn.Sequential(
            nn.Linear(d_b, mlp_hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(mlp_hidden, d_b),
        )
        self.drop = nn.Dropout(dropout)
        self.W_exp = nn.Linear(d_b, d, bias=False)

    def _bias(self, T: int, device):
        idx = torch.arange(T, device=device)
        rel = idx[None, :] - idx[:, None] + (self.max_T - 1)
        return self.rel_bias[rel]

    def forward(self, Fmat: torch.Tensor, win_mask: torch.Tensor):
        B, T, _ = Fmat.shape
        U0 = self.W_red(Fmat)

        q = self.W_Q(U0).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.W_K(U0).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.W_V(U0).view(B, T, self.h, self.d_k).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        scores = scores + self._bias(T, Fmat.device)
        scores = scores.masked_fill(~win_mask[:, None, None, :], float('-inf'))
        attn = self.drop(scores.softmax(dim=-1))

        H = (attn @ v).transpose(1, 2).reshape(B, T, self.d_b)
        H = self.W_O(H)

        U1 = self.ln1(U0 + H)
        U2 = self.ln2(U1 + self.mlp(U1))
        return self.W_exp(U2)


class DepthwiseResBlock(nn.Module):
    """
    Equation (9). Depth-wise 1-D convolution at dimension d with an identity
    skip connection. A positive conv_channels inserts a pointwise expansion
    d -> conv_channels -> d.
    """

    def __init__(self, d: int = FP_DIM, kernel_size: int = 9,
                 dropout: float = 0.2, conv_channels: int = 0):
        super().__init__()
        pad = (kernel_size - 1) // 2
        layers = [nn.Conv1d(d, d, kernel_size, padding=pad, groups=d, bias=True)]
        if conv_channels > 0:
            layers += [
                nn.Conv1d(d, conv_channels, 1, bias=True), nn.SiLU(),
                nn.Conv1d(conv_channels, d, 1, bias=True),
            ]
        else:
            layers += [nn.SiLU()]
        layers += [nn.Dropout(dropout)]
        self.body = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x + y)


class PaperCALFP(nn.Module):
    """
    Full model. The pooled representation g has dimension d = 4263 as given by
    equation (10), so each head is a single linear layer d -> 1 as given by
    equation (12).

    Two heads are attached to the shared encoder, matching Figure 2e:
    ``classifier`` for presentation (binary cross-entropy) and
    ``affinity_head`` for the rescaled IC50 / %Rank target (MSE + Pearson).
    """

    def __init__(
        self,
        core_len: int = 9,
        model_dim: int = 256,
        num_heads: int = 8,
        mlp_hidden: int = 800,
        kernel_size: int = 9,
        conv_channels: int = 0,
        dropout: float = 0.2,
        pep_max_len: int = 25,
        mhc_len: int = 34,
        use_positional: bool = True,
        encoding: str = 'fingerprint',
        use_backbone: bool = True,
        trainable_fingerprint: bool = False,
        pe_mode: str = 'add',
        pe_width: int = 128,
    ):
        super().__init__()
        self.use_backbone = use_backbone
        self.d = FP_DIM
        self.core_len = core_len
        self.seq_encoder = PaperSequenceEncoder(
            max_len=max(pep_max_len, mhc_len), use_positional=use_positional,
            pe_mode=pe_mode, pe_width=pe_width,
            encoding=encoding, trainable_fingerprint=trainable_fingerprint)
        self.interaction = MHCConditionedInteraction(core_len, mhc_len)
        self.backbone = BottleneckTransformer(
            d=FP_DIM, d_b=model_dim, num_heads=num_heads,
            mlp_hidden=mlp_hidden, dropout=dropout,
            max_T=max(pep_max_len - core_len + 1, 2),
        )
        self.resblock = DepthwiseResBlock(FP_DIM, kernel_size, dropout, conv_channels)
        self.classifier = nn.Linear(FP_DIM, 1)       # presentation head, eq. (12)
        self.affinity_head = nn.Linear(FP_DIM, 1)    # affinity head, Fig. 2e

    def encode(self, pep: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        """Equations (1) to (10). Returns g of shape (B, 4263)."""
        X, pep_mask = self.seq_encoder(pep)
        Y, _ = self.seq_encoder(mhc)
        Fmat, win_mask = self.interaction(X, Y, pep_mask)
        if self.use_backbone:
            Ftil = self.resblock(Fmat + self.backbone(Fmat, win_mask))
        else:
            # Ablation: the MHC-conditioned windows go straight to the
            # residual block, with no bottleneck transformer in between.
            Ftil = self.resblock(Fmat)
        m = win_mask.unsqueeze(-1).to(Ftil.dtype)
        g = (Ftil * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return g

    def encode_from_x(self, X: torch.Tensor, pep_mask: torch.Tensor,
                      mhc: torch.Tensor) -> torch.Tensor:
        """Equations (2) to (10) from a peptide representation supplied
        directly, so that an attribution method can interpolate in X. The
        peptide path of equation (1) is skipped; everything after it is
        identical to encode()."""
        Y, _ = self.seq_encoder(mhc)
        Fmat, win_mask = self.interaction(X, Y, pep_mask)
        if self.use_backbone:
            Ftil = self.resblock(Fmat + self.backbone(Fmat, win_mask))
        else:
            Ftil = self.resblock(Fmat)
        m = win_mask.unsqueeze(-1).to(Ftil.dtype)
        return (Ftil * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def forward(self, pep: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        """Presentation logits, shape (B,). Use BCEWithLogitsLoss."""
        return self.classifier(self.encode(pep, mhc)).squeeze(-1)

    def forward_affinity(self, pep: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        """Affinity prediction, shape (B,). Use MSE combined with pearson_loss."""
        return self.affinity_head(self.encode(pep, mhc)).squeeze(-1)

    def forward_both(self, pep: torch.Tensor, mhc: torch.Tensor):
        """Both heads from one encoder pass: (presentation logits, affinity)."""
        g = self.encode(pep, mhc)
        return self.classifier(g).squeeze(-1), self.affinity_head(g).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, pep: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(pep, mhc))


class PaperProjectionHead(nn.Module):
    """Equation (11). Two-layer projection onto the unit hypersphere."""

    def __init__(self, in_dim: int = FP_DIM, hidden_dim: int = 800,
                 out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(g), p=2, dim=-1)
