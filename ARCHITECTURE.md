# Architecture

Two model definitions are available. `--arch paper` is the default.

| `--arch` | Module | Training script | Checkpoints |
|---|---|---|---|
| `paper` | `calfp/models/paper_model.py` | `scripts/train_paper.py` | `paper_fold*.params` |
| `crossattn` | `calfp/models/encoder.py` | `scripts/train_presentation.py` | `el_fold*.params` |

Both encode residues with the concatenated 4,263-dimensional cheminformatics
fingerprint. No one-hot encoding path exists in this codebase.

---

## `paper_model.py`

Implements the equations given in Methods.

```
(1)  X in R^(L x d), Y in R^(34 x d), d = 4263
     sinusoidal positional encoding added element-wise, column-normalised to [0,1]
(2)  C = W_g . Y,                W_g in R^(k x 34),  C in R^(k x d)
(3)  F_t = sum_{j=1..k} X_{t+j-1} (*) C_j,   F in R^(T x d),  T = L-k+1
(4)  U0 = F . W_red,             U0 in R^(T x d_b)
(5-7) softmax(Q K^T / sqrt(d_k) + B) V,     H = Concat(heads) . W^O
(8)  U1 = LN(U0 + H),            U2 = LN(U1 + MLP(U1))
(9)  F~ = ResBlock(F + U2 . W_exp)
(10) g = (1/T) sum_t F~_t in R^d
(11) z = W2 sigma(W1 g + b1) + b2,  ||z||_2 = 1      stage 1
(12) y^ = sigma(W . g + b),  binary cross-entropy    stage 2, presentation
     a^ = W_a . g + b_a,     MSE + Pearson           stage 2, affinity
```

The pooled representation `g` has dimension d = 4263 as given by equation (10),
so each head is a single linear layer 4263 to 1 as given by equation (12).
Parameter count: 2,916,503, plus 3,462,464 for the stage 1 projection head,
which is discarded after stage 1.

### Verification

`verify_install.sh` asserts that the `unfold`-based implementation of equation (3)
matches a literal `for t: for j: acc += X[t+j] * C[j]` summation, with a maximum
absolute difference of 9.5e-07 in float32.

Two further properties were checked during development: `g` is invariant to the
amount of padding (a 9-mer padded to 15 or to 25 gives the same `g` to within
1.9e-06), and changing the MHC pseudo-sequence changes the output.

### Points the equations leave open

`ResNet blocks (1-D depth-wise convolutions with identity skip connections)` is
implemented as a pure depth-wise convolution at dimension d, with no pointwise
expansion. Set `--conv_channels 3200` for the expanded variant.

`column-normalized to the [0,1] range` is implemented as per-column min-max
scaling, each column being one fingerprint dimension across residue positions,
computed over real residues only, with padded rows set to zero afterwards.

L denotes the true peptide length. Batching requires padding, so the pooling in
equation (10) averages over valid windows only.

The binding core length k is set by `--core_len`, default 9.

---

## Hyperparameters

```
fp_dim (raw)         4263        model_dim (d_b)      256
num_heads            8           mlp_hidden           800
kernel_size          9           conv_channels        0
dropout              0.2         pep_max_len          25
mhc_pseudo_len       34          SupCon temperature   0.07
lr, both stages      1e-4        weight_decay         1e-4
batch_size           256         epochs, stage 1      30
epochs, stage 2      100         early-stop patience  10
trainable parameters 2,912,239
```

---

## Changes relative to commit fe682d0

**Fingerprint dimension.** `FP_DIM` was `166 + 1024 + 2048 + 1024 = 4262`, but
RDKit's `MACCSkeys.GenMACCSKeys()` returns 167 bits, so the concatenated vector
is 4263 long. With RDKit installed, the table build raised
`ValueError: could not broadcast input array from shape (4263,) into shape
(4262,)` at import. Without RDKit, an `except ImportError` branch silently
substituted random vectors. `MACCS_NBITS` is now 167, `FP_DIM` is 4263, the
random fallback raises instead, and the per-residue vector length is asserted.

**Inference.** `scripts/predict.py` gained `--params_dir`, `--tag`, `--folds`
and `--arch`, discovers which folds are present, and reports the training
command when no checkpoint is found.

**Two heads.** `PaperCALFP` carries both heads of Figure 2e on the shared
encoder: `classifier` for presentation (binary cross-entropy) and
`affinity_head` for the rescaled IC50 / %Rank target (MSE + Pearson). Each is
fine-tuned separately from the same stage-1 encoder, selected with
`--head el` or `--head ba`, and the checkpoints are named `paper_el_fold*.params`
and `paper_ba_fold*.params`. Parameter count: 2,916,503.

**Stage 2 freezing.** Figure 2d states "frozen encoder + 2 independent linear
heads", and that is the default: stage 2 trains the head only. The one exception
is `--no_supcon`, where the encoder is still randomly initialised and freezing it
would train a head on random features, making the control meaningless; that case
trains end-to-end. `--unfreeze_encoder` forces end-to-end training otherwise.

**Environment.** `calfp.yaml` specified `python=3.8.x` and `pytorch=1.1x`, which
conda cannot parse, and omitted rdkit, scikit-learn, tqdm and pyarrow. `run.sh`
invoked `predict.py` from the repository root rather than `scripts/`.

**Checkpoints.** The `.params` files distributed at fe682d0 belong to an earlier
architecture and do not load. They are not included here; retrain before
distributing checkpoints.

---

## Differences between `encoder.py` and the Methods equations

These apply to `--arch crossattn` only; `--arch paper` matches the equations.

`encoder.py` applies scaled dot-product cross-attention with the peptide as
query and the MHC pseudo-sequence as key and value. It does not compute
`C = W_g . Y` or the sliding-window element-wise product of equation (3).

`presentation_model.py` classifies from the flattened encoder output, 25 x 256 =
6400 dimensions, through a three-layer MLP 6400-800-64-2. The pooled
representation is used only for the stage 1 contrastive objective, not by the
classifier of equation (12).
