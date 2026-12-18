# Figure 2 against the code

Every labelled claim in Figure 2, and where the code implements it. Checked
against `CALFP_Figure2_nature_dual.drawio` and the Methods equations.

## a — Input data

| Figure says | Code |
|---|---|
| Peptide sequences, MHC-I 8–11 aa, MHC-II 9–18 aa | `data_utils.PEP_MAX_LEN = 25` pads to a common length; `preflight.py` warns outside 8–18 |
| MHC(I/II) pseudo-sequences, 34 amino acids per allele | `data_utils.MHC_PSEUDO_LEN = 34`; `resources/HLA_library.csv` |

## b — Feature extraction

| Figure says | Code |
|---|---|
| MACCS, ECFP, RDKit fingerprints | `fingerprint_encoder._build_fingerprint_table`, MACCS 167 + ECFP4 1,024 + ECFP6 2,048 + RDKit 1,024 |
| 4,263-dimensional vector encoding | `fingerprint_encoder.FP_DIM = 4263`, asserted per residue at build time |
| Trigonometric positional encoding, sin/cos additively encoded per residue position | `PaperSequenceEncoder.forward`, `x = x + pe_table[:L]` |

## c — MHC-conditioned kernel

| Figure says | Code |
|---|---|
| `C = W_g Y`, `W_g ∈ R^(k×34)` | `MHCConditionedInteraction.W_g`, shape `(core_len, mhc_len)` |
| `F_t = Σ_{j=1..k} X_{t+j−1} ⊙ C_j` | same class, `unfold` implementation; `verify_install.sh` asserts it equals the literal summation to 9.5e-07 |
| sliding windows of length k | `--core_len`, default 9 |

## d — Backbone and training

| Figure says | Code |
|---|---|
| Bottleneck Transformers, MHSA, Residual | `BottleneckTransformer`, `h = 8` heads, `U1 = LN(U0 + H)` |
| ResNet blocks, 1-D depthwise convolutions, identity skip | `DepthwiseResBlock`, `groups = d` |
| Stage 1, projection head, 2-layer MLP → ℓ2 norm | `PaperProjectionHead`, `F.normalize(..., p=2)` |
| ‖z‖₂ = 1 on the unit hypersphere | same |
| SupCon loss, cluster binders, repel non-binders | `losses/supcon_loss.SupConLoss`, τ = 0.07 |
| Stage 2, dual-output fine-tuning | `train_paper.py --head el` and `--head ba` |
| **Frozen encoder** + 2 independent linear heads | stage 2 freezes the encoder by default; `--unfreeze_encoder` overrides |

## e — Output heads

| Figure says | Code |
|---|---|
| EL head, binary CE → P(presented) | `PaperCALFP.classifier`, `BCEWithLogitsLoss` |
| BA head, MSE + Pearson → IC50, %Rank | `PaperCALFP.affinity_head`, `MSELoss + pearson_weight * pearson_loss` |
| Presentation score, threshold P > 0.5 | `predict.py` writes `presentation_score`; threshold applied downstream |
| Binding affinity, IC50 (nM) and %Rank | `predict.py --BA True` writes `affinity_score` |

## Two points to settle in the text

**softmax or σ.** Panel e says "Output: softmax → P(presented)", while Methods
equation (12) says `ŷ = σ(Wg + b)`. For one binary output the two are
equivalent: a 2-logit softmax and a 1-logit sigmoid give the same probability.
`PaperCALFP` follows equation (12) and emits one logit through a sigmoid;
`CALFP_PS`, the earlier cross-attention model, emits two logits through a
softmax. Pick one wording for the figure and the Methods so they agree.

**IC50 rescaling.** Panel e says "IC50 rescaled via log transform". The code
does not rescale: `train_paper.py --head ba` reads the `label` column as the
target already prepared. If the paper claims a log rescaling, state the exact
transform in Methods, for example `1 − log50000(IC50)`, and apply it when
building the file.
