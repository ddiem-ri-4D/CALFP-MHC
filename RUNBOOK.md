# RUNBOOK

For a claim-by-claim check of Figure 2 against the code, see
[FIGURE_CODE_MAP.md](FIGURE_CODE_MAP.md).

Step-by-step instructions for running CALFP-MHC from a clean checkout.

---

## 1. Environment

```bash
conda env create -f calfp.yaml
conda activate calfp
```

On a cluster with micromamba:

```bash
micromamba create -f calfp.yaml -y
micromamba activate calfp
```

RDKit is required. Without it the code raises an error and stops rather than
substituting random vectors for the fingerprint table.

---

## 2. Verify the installation

```bash
bash run_all.sh demo
```

This generates synthetic data and runs all five stages. The metrics are
meaningless; the purpose is to confirm the environment works and to show the
shape of the output. The final table looks like this:

```
model   n  n_pos  roc_auc  roc_auc_lo  roc_auc_hi  pr_auc  pr_auc_baseline
CALFP 240     75   0.5063      0.4269      0.5856  0.3295           0.3125
```

A ROC-AUC near 0.5 is expected here: synthetic labels, three epochs.

`bash verify_install.sh` runs a shorter check that additionally asserts the
fingerprint table is (21, 4263) and that the implementation of equations (2)
and (3) matches a literal summation.

---

## 3. Run on real data

Edit the five lines at the top of `run_all.sh`:

```bash
TRAIN_CSV="/path/to/el_train.csv"
VAL_CSV="/path/to/el_val.csv"
TEST_CSV="/path/to/el_test.csv"
DEVICE="cuda"       # cuda or cpu
```

Then:

```bash
bash run_all.sh
```

| Stage | Action | Script |
|---|---|---|
| 1 | Validate columns, alleles, label balance, peptide leakage, sequence identity | `scripts/preflight.py` |
| 2 | Two-stage training, supervised contrastive then the presentation head | `scripts/train_paper.py` |
| 3 | Score the test set | `scripts/predict.py` |
| 4 | ROC-AUC, PR-AUC with confidence intervals, pairwise DeLong | `scripts/evaluate.py` |

Output in `run_output/`:

```
params/paper_el_fold0_run.params   checkpoint, stores its architecture config
predictions.csv                 per-peptide scores
eval_metrics.csv                ROC-AUC, PR-AUC, 95% confidence intervals
eval_delong.csv                 pairwise DeLong tests
eval_scores.csv                 labels and scores, for figures
```

---

## 4. Five folds on a cluster

`run_all.sh` trains fold 0 only. For the full run:

```bash
mkdir -p logs
DATA_ROOT=/path/to/calfp_folds sbatch slurm/slurm_train_paper.sh
```

The job array trains one fold per task. Before training, each task prints
`nvidia-smi`, the torch version and a check of the fingerprint table, so a
misconfigured job fails within seconds rather than after days.

Affinity head. The presentation head is trained by default. To train the
affinity head of Figure 2e from the same stage-1 encoder, pass a file whose
`label` column holds the rescaled IC50 or %Rank target:

```bash
python scripts/train_paper.py --head ba \
    --train_csv ba_train.csv --val_csv ba_val.csv \
    --output_dir params_paper --fold 0 --pearson_weight 1.0

python scripts/predict.py --arch paper --BA True \
    --input peptides.csv --output results.csv --params_dir params_paper
```

With `--BA True` the output carries both `presentation_score` and
`affinity_score`. Score the affinity head with regression metrics, not AUC:
`scripts/evaluate.py --head ba` returns its raw output.

Ablation variants:

```bash
sbatch run_ablation.sh
```

---

## 5. Input format

Training and evaluation files require three columns:

```
peptide,allele,label
AAADIVNFL,HLA-A*02:02,1
RRGLEKGLN,HLA-A*11:01,0
```

- `peptide`: 7 to 25 residues, standard amino acids only.
- `allele`: must match a row of `resources/HLA_library.csv` exactly. No fuzzy
  matching is applied, so canonicalise names such as `A0201` or
  `HLA-A*02:01:01` to `HLA-A*02:01` before training.
- `label`: 0 or 1.

Prediction input requires only `peptide` and `allele`.

---

## 6. Troubleshooting

| Message | Cause | Action |
|---|---|---|
| `RDKit is required...` | RDKit not installed | `micromamba install -c conda-forge rdkit` |
| `ERROR: ... not found` | wrong path in `run_all.sh` | correct the three CSV paths |
| `Unrecognised allele(s)` | allele absent from `resources/HLA_library.csv` | inspect `dropped_alleles.csv`; non-human alleles are dropped by design |
| `FAILED: N error(s)` at stage 2 | genuine data problem | read the `ERROR` lines above it, fix the data, rerun |
| `Peptide ... has length N` | peptide shorter than 7 or longer than 25 | filter before training |
| `CUDA out of memory` | batch too large | reduce `BATCH_SIZE` to 128 or 64 |
| `Checkpoint not found` | training incomplete, or wrong `--tag` | check that `run_output/params/` contains a `.params` file |
| `does not match the current model architecture` | ablation checkpoint loaded without its flags | pass the same flags used for training |
| affinity head gives a flat output | trained on 0/1 labels | `--head ba` expects a continuous target in the `label` column |

---

## 7. Preflight warnings

`training set is imbalanced at N:1` reports the negative-to-positive ratio of
the training split. Either subsample negatives to match the positives, or
record the actual ratio in the Methods.

`train and test share N identical peptides` reports peptides present in both
splits. It appears when folds were split by row rather than by peptide: a
peptide paired with several alleles then lands on both sides.

`N of M peptides have a train peptide at >= 90% identity` reports near-duplicate
sequences across splits. Above 5%, cluster the splits at that threshold. For
sets too large to compare directly, preflight writes a FASTA file and prints the
corresponding `cd-hit` and `mmseqs easy-cluster` commands.

---

## 8. Throughput

Measured on two CPU cores without a GPU: 80 to 120 pairs per second.

| Hardware | One epoch, 490k pairs | 130 epochs, one fold |
|---|---|---|
| 2 CPU cores | ~1.4 h | ~7.5 days |
| 1 A4000 (estimated) | 1 to 2 min | 2 to 4 h |

Per-epoch timings are printed from the first epoch, so the real figure for a
given machine is known within minutes.

## If training is slow: check the device first

`torch.cuda.is_available()` returning False makes training fall back to the
CPU, which is roughly two orders of magnitude slower: an epoch that takes a
minute on a GPU takes close to half an hour. `run_analyses.sh` prints the
device before anything else, and `train_paper.py` now stops instead of
falling back when `--device cuda` was asked for.

The usual cause on a cluster is a torch built for a newer CUDA than the node's
driver supports. Check the driver, then install a matching build:

    nvidia-smi                      # read the CUDA version in the header
    python -c "import torch; print(torch.__version__, torch.version.cuda,
                                   torch.cuda.is_available())"
    pip install --force-reinstall torch \
        --index-url https://download.pytorch.org/whl/cu121

Pick the wheel index for the driver's CUDA version or older: a driver
reporting 12.4 runs cu121 and cu124 wheels but not cu126 or cu128.

## On a cluster

Both scripts carry SBATCH directives for this cluster (partition GPU, qos gpu,
account artemis_main, one a4000). Change them for another one; anything given
on the sbatch command line wins.

    mkdir -p logs

    # training: nine arms as one array job, three at a time
    CONDA_ENV=calfp sbatch run_ablation.sh

    # everything else, once the six have finished
    sbatch run_analyses.sh

Submit from the repository root. SLURM copies a batch script into a spool
directory before running it, so the script cannot find the repository from its
own path; both scripts use `$SLURM_SUBMIT_DIR`, the directory the job was
submitted from, and stop with a clear message if it is not the repository. To
submit from somewhere else, set the path explicitly:

    CALFP_REPO=/path/to/CALFP-MHC sbatch run_analyses.sh

Under SLURM no shell rc is read, so each script activates `$CONDA_ENV`
(default `calfp`) itself.

## One command

    bash run_analyses.sh                 everything, training included
    bash run_analyses.sh --skip-train    checkpoints already exist
    bash run_analyses.sh --class2        prepare the class II splits too

Edit the paths at the top first. Steps whose output already exists are
skipped, so an interrupted run continues where it stopped; delete an output
file to force that step to run again. Every step checks its inputs and stops
with the name of what is missing rather than writing a file that looks right.

The training step is the long one. On a cluster submit it separately and then
rerun with `--skip-train`:

    sbatch run_ablation.sh

## Analyses

Each script answers one question about the model and writes a CSV that
`make_figures.py` turns into the corresponding figure.

| Script | Question it answers | Writes |
|---|---|---|
| `scripts/baseline_linear.py` | What does the representation alone achieve, with no architecture? | `baseline_scaling.csv` |
| `scripts/fingerprint_rank.py` | What is the rank of the residue table? | stdout |
| `scripts/identity_check.py` | Do near-duplicate peptides cross the split boundary? | `identity_check.csv` |
| `scripts/make_allele_split.py` | Generalisation to unseen alleles | `data_real/allele_split/` |
| `scripts/imbalance_sweep.py` | Is ROC-AUC invariant to class imbalance? | `imbalance_sweep.csv` |
| `scripts/calibrate.py` | Are the probabilities calibrated? | `reliability_table.csv`, `calibration_summary.csv` |
| `scripts/benchmark_cost.py` | Peak memory and throughput | `cost_benchmark.csv` |
| `scripts/diagnose_supcon.py` | Why is the contrastive loss not falling? | stdout |
| `scripts/recalibrate.py` | Can the probabilities be corrected after training? | `recalibration_summary.csv`, `calibrator.json` |
| `scripts/mutagenesis.py` | Does the output depend on the anchor positions? | `mutagenesis_positions.csv`, `mutagenesis_matrix.csv`, `mutagenesis_summary.csv` |
| `scripts/attribution.py` | Integrated gradients, zero against position-matched baseline | `attribution.csv` |
| `scripts/make_figures.py` | Regenerates every analysis figure | four PNGs |

### The comparison the claim rests on

`run_ablation.sh` trains nine arms. The one that tests whether the chemical
representation carries information is `trainable` against `onehot`:

    python scripts/train_paper.py ... --trainable_fingerprint --tag trainable
    python scripts/train_paper.py ... --encoding onehot        --tag onehot

Both have 3,006,026 parameters and the same architecture. They differ only
in whether the residue embedding starts from the cheminformatics table or
from random initialisation. If the chemical starting point wins, the
representation is doing work that a learned embedding does not reach on its
own; if it does not, the accuracy argument for fingerprints does not hold
and the contribution should be stated in other terms.

The frozen arm cannot answer this, because a frozen table loses to a
trainable one for reasons that have nothing to do with chemistry.

### Checkpoint configuration

`train_paper.py` records every architecture-changing argument in the
checkpoint. This matters: `load_state_dict` raises when a tensor is missing,
but an argument that only changes the forward path, such as
`--no_backbone`, loads without complaint into the wrong graph and returns
plausible numbers. Any new flag that alters the architecture must be added
to `cfg` in `train_paper.py` at the same time it is added to the parser.

## Working from the released training data

    python scripts/convert_calfp_parquet.py --mhci calfp_mhci.parquet \
        --mhcii train_final.parquet --outdir data_calfp
    python scripts/make_splits.py --input data_calfp/mhci_all.csv  --outdir data_calfp/mhci
    python scripts/make_splits.py --input data_calfp/mhcii_all.csv --outdir data_calfp/mhcii

The fold files are regenerated rather than distributed: five folds are five
near-copies of the same table, and the assignment is a function of the seed,
so the command above reproduces the same split every time.

### Train the reference configuration

    python scripts/train_paper.py --train_csv data_calfp/mhci/train_fold0.csv \
        --val_csv data_calfp/mhci/val_fold0.csv --head el \
        --trainable_fingerprint --tag mhci_trainable

`--trainable_fingerprint` matters. Holding the cheminformatics table fixed
cost 0.112 ROC-AUC in the ablation, the second largest effect measured. The
table works as an informative starting point, not as a fixed basis.


## Probability calibration

The model ranks well before calibration but its probabilities are not
calibrated, so a score should not be read as a chance of presentation until
the mapping below is applied. Fit it on a validation fold and apply it to
anything else; fitting and scoring on the same pairs understates the error.

    python scripts/recalibrate.py --method platt \
        --fit_truth  data_calfp/mhci/val_fold0.csv --fit_pred  val_fold0_scored.csv \
        --test_truth data_calfp/mhci/test.csv      --test_pred test_scored.csv \
        --out_calibrator calibrator.json

    python scripts/predict.py --input peptides.csv --output scored.csv \
        --params_dir params_ablation --tag trainable --arch paper \
        --calibrator calibrator.json

Platt scaling is monotone, so it cannot reorder predictions: ROC-AUC is
unchanged and only the numbers read as probabilities move. Isotonic
regression reaches a slightly lower calibration error but ties adjacent
scores, which can move ROC-AUC in the fourth decimal.

## Attribution baselines

The sinusoidal positional encoding is added to bits that mark the presence or
absence of a substructure, so a coordinate carries chemistry and position
together and integrated gradients against a zero baseline attributes both at
once. The remedy is the baseline, not the architecture: a baseline that
carries the same positional encoding with chemically neutral residues cancels
the positional term. `attribution.py` computes both so the difference can be
seen; report the neutral baseline when making chemical claims about particular
bits.

Two architectural variants that keep position out of the chemical bits are
available as `--pe_mode disjoint` and `--pe_mode block`. Both were measured at
pilot scale and both cost accuracy against the default `--pe_mode add`; they
are kept only so that result can be reproduced. Use the default.


## What each arm answers

Arms 0 to 6 ask which component contributes, and each differs from the
reference in exactly one respect so that its delta can be attributed. Arm 6
exists because `--no_supcon` also switches Stage 2 to end-to-end training:
without an arm that holds the training mode end-to-end *with* pre-training,
the two effects cannot be separated, and removing contrastive pre-training
appears to help when almost all of the gain comes from the training mode.

| arm | tag | question |
|---|---|---|
| 0 | `trainable` | the reference |
| 1 | `onehot` | chemistry against a random start, matched parameter count |
| 2 | `nope` | the sinusoidal positional encoding |
| 3 | `nosupcon` | contrastive pre-training, confounded with the training mode |
| 4 | `frozenfp` | fine-tuning the table against freezing it |
| 5 | `nobackbone` | the bottleneck transformer |
| 6 | `e2e` | the Stage 2 training mode, with pre-training held on |
| 7 | `allelesplit` | generalisation to an allele never seen in training |
| 8 | `ba` | the affinity head, on continuous IC50 targets |

Arm 7 answers a different question from the others: not which component helps
but whether the model generalises to an unseen allele, which a peptide-grouped
split cannot test. Its score is read against the held-out-peptide score of the
reference; the gap is what a new allele costs.

Resubmitting the array is safe: an arm whose checkpoint already exists is
skipped, so adding arms 7 and 8 after 0 to 6 have finished does not retrain
them. `FORCE_RETRAIN=1` trains every arm again. To submit only the new arms,
override the array on the command line:

    sbatch --array=7-8 run_ablation.sh

### Preparing the affinity data

The eluted-ligand files carry binary labels; the affinity head needs the IC50
measurements on [0, 1]. `make_ba_data.py` does the conversion and the split:

    python3 scripts/make_ba_data.py --input binding_data.txt --outdir data_real

It detects and prints the column names, applies
`y = 1 - log10(clip(IC50, 1, 50000)) / log10(50000)` so that a lower IC50 is a
stronger binder, drops censored measurements (`>50000` is a bound, not a
measurement; `--keep_censored` overrides), drops alleles absent from the HLA
library, and splits grouped by peptide. It prints the two commands to run next.

Arm 8 needs continuous targets. The eluted-ligand files carry binary labels,
so it is skipped unless `BA_TRAIN` and `BA_VAL` point at the IC50 data:

    BA_TRAIN=data_real/ba_train_fold0.csv BA_VAL=data_real/ba_val_fold0.csv \
        sbatch run_ablation.sh
    BA_TEST=data_real/ba_test.csv sbatch run_analyses.sh

Without arm 8 every number in a run is the EL head alone, and the scripts say
so rather than leaving it to be assumed.
