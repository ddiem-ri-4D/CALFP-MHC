# CALFP-MHC

**Interpretable Pan-Allelic Prediction of Peptide–MHC Binding and Presentation Using Chemically Grounded Fingerprints and Contrastive Learning**

A deep learning framework using **repurposed amino acid molecular fingerprints** and **supervised contrastive learning** to jointly predict peptide–MHC **presentation probability** and **binding affinity** for both **HLA class I and class II** in a single unified model.

![pipeline](figs/CALFP_v2.png)

---

## Quick start

```bash
conda env create -f calfp.yaml
conda activate calfp
bash pipelines/run_all.sh demo        # synthetic data, verifies the installation
```

`run_all.sh demo` generates synthetic data and runs every stage end to end. The
metrics it prints are not meaningful — the purpose is to confirm that the
environment works and to show the shape of the output.

See [RUNBOOK.md](RUNBOOK.md) for running on real data, training on a cluster and
reproducing the analyses.

---

## Installation

The environment can be configured by hand, or from the Conda YAML file provided:

```bash
conda env create -f calfp.yaml
conda activate calfp
```

With micromamba on a cluster:

```bash
micromamba create -f calfp.yaml -y
micromamba activate calfp
```

RDKit is required: the residue fingerprint table is built from it at import.

---

## Usage

### Prediction

`scripts/predict.py` scores presentation probability and binding affinity for
HLA class I and class II. Run from the repository root:

```bash
python scripts/predict.py \
    --input  input/test.parquet \
    --output prediction/test_predictions.parquet
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | CSV, TSV or Parquet with `peptide` and `allele` |
| `--output` | required | Output path |
| `--gpu` | `auto` | `True`, `False` or `auto` |
| `--BA` | `False` | Also run the affinity head |
| `--params_dir` | `params/` | Directory holding the checkpoints |
| `--folds` | all found | Fold indices to ensemble, e.g. `0,1,2` |
| `--calibrator` | none | JSON calibrator from `scripts/recalibrate.py` |

### Training

Two stages: supervised contrastive pre-training, then head fine-tuning.

```bash
python scripts/train_paper.py \
    --train_csv data/el_train_fold0.csv \
    --val_csv   data/el_val_fold0.csv \
    --head el --fold 0
```

On a SLURM cluster, submit the array job from the repository root:

```bash
mkdir -p logs
sbatch pipelines/slurm/slurm_train_paper.sh
```

---

## Model

Residues are encoded as the concatenation of four cheminformatics fingerprints
(MACCS 167, ECFP4 1024, ECFP6 2048, RDKit 1024 = 4263 bits), column-normalised
and summed with a sinusoidal positional encoding. The MHC pseudo-sequence
generates a convolution kernel applied along the peptide, whose output passes
through a bottleneck transformer and depth-wise residual blocks to two heads:
presentation (sigmoid, cross-entropy) and affinity (linear, MSE).

```
fp_dim (raw)         4263        model_dim            256
num_heads            8           mlp_hidden           800
kernel_size          9           conv_channels        0
dropout              0.2         pep_max_len          25
mhc_pseudo_len       34          SupCon temperature   0.07
lr, both stages      1e-4        weight_decay         1e-4
batch_size           256         epochs, stage 1      30
epochs, stage 2      100         early-stop patience  10
trainable parameters 2,916,503
```

Stage 2 trains the head on a frozen encoder by default; `--unfreeze_encoder`
trains end to end. Every architecture-changing argument is recorded in the
checkpoint and checked when it is loaded.

---

## Project structure

```
CALFP-MHC/
├── calfp/                      # importable package
│   ├── models/                 # PaperCALFP, CALFP_PS, CALFP_BA, projection head
│   ├── encoding/               # FingerprintResidueEncoder, positional encoding
│   ├── data/                   # dataset and CSV loading utilities
│   ├── losses/                 # SupConLoss
│   ├── stats.py                # ROC-AUC, PR-AUC, bootstrap CIs, DeLong tests
│   └── rescore.py              # harmonises baseline scores to one convention
├── scripts/                    # Python entry points
│   ├── predict.py              # inference
│   ├── train_paper.py          # two-stage training
│   ├── evaluate.py             # ROC-AUC, PR-AUC, DeLong, regression metrics
│   ├── preflight.py            # data validation
│   └── ...                     # analysis scripts, see RUNBOOK.md
├── pipelines/                  # shell entry points
│   ├── run_all.sh              # full pipeline, one fold
│   ├── run_ablation.sh         # ablation arms as a job array
│   ├── run_analyses.sh         # every analysis
│   ├── run_class2.sh           # the class II pipeline
│   ├── run_pack.sh             # several arms in one GPU allocation
│   ├── predict.sh              # inference with a presentation checkpoint
│   ├── verify_install.sh       # installation check
│   └── slurm/                  # SLURM batch scripts
├── resources/
│   └── HLA_library.csv         # allele to pseudo-sequence lookup
├── params/                     # trained checkpoints
├── data/, input/, prediction/, figs/
└── calfp.yaml, requirements.txt, README.md, RUNBOOK.md, LICENSE
```

---

## Input format

| peptide | allele |
|---|---|
| GILGFVFTL | HLA-A*02:01 |
| SAVRLRSSVPGVR | HLA-B*08:01 |
| PKYVKQNTLKLAT | HLA-DRB1*03:01 |

- **peptide** — amino acid sequence (HLA-I: 8–11 aa; HLA-II: 13–18 aa)
- **allele** — standard format, e.g. `HLA-A*02:01`, `HLA-DRB1*03:01`

Allele names are matched exactly against `resources/HLA_library.csv`, so
canonicalise forms such as `A0201` or `HLA-A*02:01:01` beforehand. Training
files need a third column, `label`.

---

## Output format

| peptide | allele | PB_score | BA_score |
|---|---|---|---|
| GILGFVFTL | HLA-A*02:01 | 0.91 | 0.87 |
| SAVRLRSSVPGVR | HLA-B*08:01 | 0.74 | 0.65 |
| PKYVKQNTLKLAT | HLA-DRB1*03:01 | 0.83 | 0.71 |

- **PB_score** — presentation probability (> 0.5 = likely presented)
- **BA_score** — rescaled binding affinity, present with `--BA True`

The raw presentation score ranks well but is not a calibrated probability.
Pass `--calibrator` to map it through a calibrator fitted on a validation
fold; the mapping is monotone and does not change the ranking.

---

## Supported HLA alleles

Pan-allelic prediction for:

- **HLA class I** — HLA-A, HLA-B, HLA-C (48 alleles benchmarked)
- **HLA class II** — HLA-DR, HLA-DP, HLA-DQ (53 alleles benchmarked)

Full list in `data/supported_alleles.txt`.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{calfpmhc,
  title   = {Interpretable Pan-Allelic Prediction of Peptide-MHC Binding and
             Presentation Using Chemically Grounded Fingerprints and
             Contrastive Learning},
  author  = {Pham, Nguyen My Diem and others},
  journal = {Manuscript in preparation},
  year    = {2026}
}
```

---

## License

See [LICENSE](LICENSE).
