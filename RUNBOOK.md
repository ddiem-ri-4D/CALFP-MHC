# RUNBOOK

Step-by-step instructions for running CALFP-MHC from a clean checkout.
For installation and the prediction interface, see [README.md](README.md).

---

## 1. Verify the installation

```bash
bash pipelines/run_all.sh demo
```

Generates synthetic data and runs all stages, then writes the metrics table to
`run_output/eval_metrics.csv`. The demo runs on random labels for three epochs,
so it checks only that the environment is sound and the pipeline completes end
to end. Run on real data (section 2) for meaningful metrics.

```bash
bash pipelines/verify_install.sh
```

A shorter check that additionally asserts the fingerprint table is (21, 4263)
and that the vectorised sliding-window product matches a literal summation
(maximum absolute difference 9.5e-07 in float32).

---

## 2. Run on real data

Edit the paths at the top of `run_all.sh`:

```bash
TRAIN_CSV="/path/to/el_train.csv"
VAL_CSV="/path/to/el_val.csv"
TEST_CSV="/path/to/el_test.csv"
DEVICE="cuda"       # cuda or cpu
```

Then:

```bash
bash pipelines/run_all.sh
```

| Stage | Action | Script |
|---|---|---|
| 1 | Validate columns, alleles, label balance, peptide leakage, sequence identity | `scripts/preflight.py` |
| 2 | Two-stage training: supervised contrastive, then the presentation head | `scripts/train_paper.py` |
| 3 | Score the test set | `scripts/predict.py` |
| 4 | ROC-AUC, PR-AUC with confidence intervals, pairwise DeLong | `scripts/evaluate.py` |

Output in `run_output/`:

```
params/paper_el_fold0_run.params   checkpoint, stores its architecture config
predictions.csv                    per-peptide scores
eval_metrics.csv                   ROC-AUC, PR-AUC, 95% confidence intervals
eval_delong.csv                    pairwise DeLong tests
eval_scores.csv                    labels and scores, for figures
```

---

## 3. Input format

Training and evaluation files require three columns:

```
peptide,allele,label
AAADIVNFL,HLA-A*02:02,1
RRGLEKGLN,HLA-A*11:01,0
```

- `peptide` — 7 to 25 residues, standard amino acids only.
- `allele` — must match a row of `resources/HLA_library.csv` exactly. No fuzzy
  matching is applied, so canonicalise names such as `A0201` or
  `HLA-A*02:01:01` to `HLA-A*02:01` beforehand.
- `label` — 0 or 1 for the presentation head, a continuous target on [0, 1] for
  the affinity head.

Prediction input requires only `peptide` and `allele`.

---

## 4. Five folds on a cluster

`run_all.sh` trains fold 0 only. For the full run:

```bash
mkdir -p logs
DATA_ROOT=/path/to/calfp_folds sbatch pipelines/slurm/slurm_train_paper.sh
```

The job array trains one fold per task. Before training, each task prints
`nvidia-smi`, the torch version and a check of the fingerprint table, so a
misconfigured job fails within seconds rather than after days.

### Affinity head

The presentation head is trained by default. To train the affinity head from
the same stage-1 encoder, pass a file whose `label` column holds the rescaled
IC50 target:

```bash
python scripts/train_paper.py --head ba \
    --train_csv ba_train.csv --val_csv ba_val.csv \
    --output_dir params_paper --fold 0 --pearson_weight 1.0

python scripts/predict.py --arch paper --BA True \
    --input peptides.csv --output results.csv --params_dir params_paper
```

With `--BA True` the output carries both `presentation_score` and
`affinity_score`. Score it with regression metrics rather than AUC:
`scripts/evaluate.py` detects a continuous target, reports Pearson, Spearman
and RMSE, and binarises at the 500 nM convention for the ranking metrics.

---

## 5. Preparing the affinity data

Eluted-ligand files carry binary labels; the affinity head needs IC50
measurements rescaled to [0, 1]. `make_ba_data.py` does the conversion and the
split:

```bash
python scripts/make_ba_data.py --input binding_data.txt --outdir data_real
```

It detects and prints the column names, handles headerless IEDB exports,
applies

```
y = 1 - log10(clip(IC50, 1, 50000)) / log10(50000)
```

so that a lower IC50 is a stronger binder, drops censored measurements
(`>50000` is a bound, not a measurement; `--keep_censored` overrides), drops
alleles absent from the HLA library, and splits grouped by peptide. It prints
the commands to run next.

---

## 6. Running on a cluster

Both batch scripts carry SBATCH directives for one cluster (partition GPU, qos
gpu, account artemis_main, one A4000). Change them for another; anything given
on the `sbatch` command line wins.

```bash
mkdir -p logs

# training: the ablation arms as one array job
CONDA_ENV=calfp sbatch pipelines/run_ablation.sh

# everything else, once training has finished
sbatch pipelines/run_analyses.sh
```

Submit from the repository root. SLURM copies a batch script into a spool
directory before running it, so the script cannot find the repository from its
own path; both scripts use `$SLURM_SUBMIT_DIR` and stop with a clear message if
it is not the repository. To submit from elsewhere:

```bash
CALFP_REPO=/path/to/CALFP-MHC sbatch pipelines/run_analyses.sh
```

Under SLURM no shell rc is read, so each script activates `$CONDA_ENV`
(default `calfp`) itself.

### One command

```bash
bash pipelines/run_analyses.sh                 everything, training included
bash pipelines/run_analyses.sh --skip-train    checkpoints already exist
bash pipelines/run_analyses.sh --class2        prepare the class II splits too
```

Edit the paths at the top first. Steps whose output already exists are
skipped, so an interrupted run continues where it stopped; delete an output
file to force that step to run again. Every step checks its inputs and stops
with the name of what is missing rather than writing a file that looks right.

The training step is the long one. On a cluster submit it separately and then
rerun with `--skip-train`.

### Packing several arms into one allocation

Where GPUs are scarce, `run_pack.sh` runs several arms concurrently inside a
single allocation, with one log per arm:

```bash
sbatch pipelines/run_pack.sh
```

---

## 7. Class II

`run_class2.sh` runs the class II pipeline. Outputs are suffixed `_ii` and
checkpoints go to `params_ablation_ii/`, so class I results are not
overwritten.

```bash
sbatch pipelines/run_class2.sh
```

---

## 8. Analyses

Each script answers one question and writes a CSV that `make_figures.py` turns
into the corresponding figure.

| Script | Question | Writes |
|---|---|---|
| `baseline_linear.py` | What does the representation alone achieve, with no architecture? | `baseline_scaling.csv` |
| `fingerprint_rank.py` | What is the rank of the residue table? | stdout |
| `identity_check.py` | Do near-duplicate peptides cross the split boundary? | `identity_check.csv` |
| `make_allele_split.py` | Builds the held-out-allele split | `data_real/allele_split/` |
| `imbalance_sweep.py` | Is ROC-AUC invariant to class imbalance? | `imbalance_sweep.csv` |
| `calibrate.py` | Are the probabilities calibrated? | `reliability_table.csv`, `calibration_summary.csv` |
| `recalibrate.py` | Can the probabilities be corrected after training? | `recalibration_summary.csv`, `calibrator.json` |
| `benchmark_cost.py` | Peak memory and throughput | `cost_benchmark.csv` |
| `mutagenesis.py` | Does the output depend on the anchor positions? | `mutagenesis_*.csv` |
| `attribution.py` | Integrated gradients against a position-matched baseline | `attribution.csv` |
| `toplist_metrics.py` | Precision and enrichment at the top of the ranking | `toplist_metrics.csv` |
| `make_figures.py` | Regenerates every analysis figure | PNGs |

`baseline_linear.py` drops fingerprint bits that are constant across all
residues by default, which makes the design matrix small enough to fit in
memory for class II; `--all_bits` keeps every bit and gives the same result at
roughly twice the peak memory.

### What each arm answers

Arms 0 to 6 each differ from the reference in exactly one respect, so that the
difference can be attributed to that component.

| arm | tag | varies |
|---|---|---|
| 0 | `trainable` | the reference |
| 1 | `onehot` | cheminformatics table against a random start, matched parameter count |
| 2 | `nope` | the sinusoidal positional encoding |
| 3 | `nosupcon` | contrastive pre-training |
| 4 | `frozenfp` | fine-tuning the table against freezing it |
| 5 | `nobackbone` | the bottleneck transformer |
| 6 | `e2e` | the stage-2 training mode, with pre-training held on |
| 7 | `allelesplit` | generalisation to an allele never seen in training |
| 8 | `ba` | the affinity head, on continuous IC50 targets |

`--no_supcon` also switches stage 2 to end-to-end training, so arm 6 holds the
training mode end to end *with* pre-training: the two effects are separable
only when both arms are present.

Arm 7 answers a different question from the others — not which component
contributes, but how the model behaves on an allele absent from training,
which a peptide-grouped split cannot test. Its score is read against the
held-out-peptide score of the reference.

Arm 8 needs continuous targets, so it is skipped unless `BA_TRAIN` and
`BA_VAL` point at the IC50 data:

```bash
BA_TRAIN=data_real/ba_train_fold0.csv BA_VAL=data_real/ba_val_fold0.csv \
    sbatch pipelines/run_ablation.sh
BA_TEST=data_real/ba_test.csv sbatch pipelines/run_analyses.sh
```

Resubmitting the array is safe: an arm whose checkpoint already exists is
skipped, so adding arms 7 and 8 after 0 to 6 have finished does not retrain
them. `FORCE_RETRAIN=1` trains every arm again. To submit only the new arms:

```bash
sbatch --array=7-8 run_ablation.sh
```

### The parameter-matched comparison

Arm 1 is the one that isolates the representation:

```bash
python scripts/train_paper.py ... --trainable_fingerprint --tag trainable
python scripts/train_paper.py ... --encoding onehot        --tag onehot
```

Both have 3,006,026 parameters and the same architecture. They differ only in
whether the residue embedding starts from the cheminformatics table or from
random initialisation, so the difference between them measures what the
chemical starting point contributes. The frozen arm does not isolate this,
because a frozen table also loses the capacity to adapt.

### Attribution baselines

The sinusoidal positional encoding is added to bits that mark the presence or
absence of a substructure, so a coordinate carries chemistry and position
together, and integrated gradients against a zero baseline attributes both at
once. The remedy is the baseline: one that carries the same positional
encoding with chemically neutral residues cancels the positional term.
`attribution.py` computes both, so the difference can be seen; report the
neutral baseline when making chemical claims about particular bits.

Two architectural variants that keep position out of the chemical bits are
available as `--pe_mode disjoint` and `--pe_mode block`, and are kept so that
the comparison can be reproduced. The default is `--pe_mode add`.

### Calibration

The model ranks well before calibration, but a raw score should not be read as
a probability of presentation until the mapping below is applied. Fit it on a
validation fold and apply it to anything else; fitting and scoring on the same
pairs understates the error.

```bash
python scripts/recalibrate.py --method platt \
    --fit_truth  data_calfp/mhci/val_fold0.csv --fit_pred  val_fold0_scored.csv \
    --test_truth data_calfp/mhci/test.csv      --test_pred test_scored.csv \
    --out_calibrator calibrator.json

python scripts/predict.py --input peptides.csv --output scored.csv \
    --params_dir params_ablation --tag trainable --arch paper \
    --calibrator calibrator.json
```

Platt scaling is monotone and cannot reorder predictions, so ROC-AUC is
unchanged and only the numbers read as probabilities move. Isotonic regression
ties adjacent scores, which can move ROC-AUC in the fourth decimal.

---

## 9. Checkpoint configuration

`train_paper.py` records every architecture-changing argument in the
checkpoint. This matters: `load_state_dict` raises when a tensor is missing,
but an argument that only changes the forward path, such as `--no_backbone`,
would otherwise load without complaint into the wrong graph and return
plausible numbers. Any new flag that alters the architecture must be added to
`cfg` in `train_paper.py` at the same time it is added to the parser.

---

## 10. Throughput

Measured on two CPU cores with no GPU: 80 to 120 pairs per second.

| Hardware | One epoch, 490k pairs | 130 epochs, one fold |
|---|---|---|
| 2 CPU cores | ~1.4 h | ~7.5 days |
| 1 A4000 | 1 to 2 min | 2 to 4 h |

Per-epoch timings are printed from the first epoch, so the real figure for a
given machine is known within minutes.

### If training is slow, check the device first

`torch.cuda.is_available()` returning False makes training fall back to the
CPU, roughly two orders of magnitude slower. `run_analyses.sh` prints the
device before anything else, and `train_paper.py` stops rather than falling
back when `--device cuda` was requested.

The usual cause on a cluster is a torch built for a newer CUDA than the node's
driver supports. Check the driver, then install a matching build:

```bash
nvidia-smi                      # read the CUDA version in the header
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
```

Pick the wheel index for the driver's CUDA version or older: a driver reporting
12.4 runs cu121 and cu124 wheels, but not cu126 or cu128.

---

## 11. Preflight warnings

`training set is imbalanced at N:1` reports the negative-to-positive ratio of
the training split. Either subsample negatives to match the positives, or
record the ratio in the Methods.

`train and test share N identical peptides` reports peptides present in both
splits. It appears when folds were split by row rather than by peptide: a
peptide paired with several alleles then lands on both sides.

`N of M peptides have a train peptide at >= 90% identity` reports
near-duplicate sequences across splits. Above 5%, cluster the splits at that
threshold. For sets too large to compare directly, preflight writes a FASTA
file and prints the corresponding `cd-hit` and `mmseqs easy-cluster` commands.

---

## 12. Troubleshooting

| Message | Cause | Action |
|---|---|---|
| `RDKit is required...` | RDKit not installed | `micromamba install -c conda-forge rdkit` |
| `ERROR: ... not found` | wrong path in `run_all.sh` | correct the CSV paths |
| `Unrecognised allele(s)` | allele absent from `resources/HLA_library.csv` | inspect `dropped_alleles.csv`; non-human alleles are dropped by design |
| `FAILED: N error(s)` at stage 2 | data problem | read the `ERROR` lines above it, fix the data, rerun |
| `Peptide ... has length N` | peptide shorter than 7 or longer than 25 | filter before training |
| `CUDA out of memory` | batch too large | reduce `BATCH_SIZE` to 128 or 64 |
| `Checkpoint not found` | training incomplete, or wrong `--tag` | check that `run_output/params/` holds a `.params` file |
| `does not match the current model architecture` | ablation checkpoint loaded without its flags | pass the same flags used for training |
| affinity head gives a flat output | trained on 0/1 labels | `--head ba` expects a continuous target in the `label` column |
