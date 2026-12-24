#!/usr/bin/env bash
# verify_install.sh - exercise the pipeline on synthetic data to confirm the code
# runs in this environment. Takes two to three minutes on CPU and is not a
# training run.
set -euo pipefail
cd "$(dirname "$0")"

# Make the repository importable regardless of the caller's working
# directory or a PYTHONSAFEPATH setting on the cluster.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[1/6] RDKit and the fingerprint lookup table"
python3 -c "
from calfp.encoding.fingerprint_encoder import FP_DIM, _FP_TABLE
assert FP_DIM == 4263, FP_DIM
assert tuple(_FP_TABLE.shape) == (21, 4263), _FP_TABLE.shape
assert int((_FP_TABLE.sum(1) > 0).sum()) == 20
print('    OK: table is (21, 4263) with 20 non-zero residues and a zero pad row')"

echo "[2/6] Equations (2) and (3) against a literal summation"
python3 -c "
import torch
from calfp.models.paper_model import MHCConditionedInteraction
torch.manual_seed(0)
k,d,L,B = 9,7,11,3
it = MHCConditionedInteraction(core_len=k, mhc_len=34)
X = torch.randn(B,L,d); Y = torch.randn(B,34,d)
Fv,_ = it(X, Y, torch.ones(B,L,dtype=torch.bool))
C = torch.einsum('km,bmd->bkd', it.W_g, Y)
T = L-k+1
Fn = torch.zeros(B,T,d)
for b in range(B):
    for t in range(T):
        for j in range(k):
            Fn[b,t] += X[b,t+j]*C[b,j]
err = float((Fv-Fn).abs().max())
assert err < 1e-4, err
assert Fv.shape[1] == T
print(f'    OK: F_t = sum_j X_(t+j-1) * C_j matches (max diff {err:.1e}), T = L-k+1 = {T}')"

echo "[3/6] Generate synthetic data"
python3 scripts/make_demo_data.py --n 600

echo "[4/6] Train PaperCALFP"
python3 scripts/train_paper.py \
    --train_csv demo_train.csv --val_csv demo_val.csv \
    --output_dir params_demo --fold 0 --tag demo \
    --epochs_pretrain 2 --epochs_finetune 3 \
    --batch_size 64 --num_workers 0 --device cpu

echo "[5/6] Inference"
python3 scripts/predict.py --arch paper \
    --input demo_predict_input.csv --output demo_pred_out.csv \
    --params_dir params_demo --tag demo --folds 0 --BA False

echo "[6/6] Evaluate"
python3 scripts/evaluate.py --arch paper --test_csv demo_test.csv \
    --params_dir params_demo --variant paper:paper_el_fold0_demo.params

echo
echo "SMOKE TEST PASSED: the pipeline runs end to end."
echo "The metrics above are meaningless: synthetic data, three epochs."
