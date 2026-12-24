#!/usr/bin/env python3
"""
recalibrate.py - fit a post-hoc probability calibrator and report the effect.

Discrimination and calibration are different properties. A model can rank
correctly and still report probabilities that are systematically wrong, which
matters whenever a score is read as "the chance this peptide is presented"
rather than used only to sort candidates.

The calibrator is fitted on one split and applied to another. Fitting and
reporting on the same scores would understate the error, because the mapping
would be tuned to the very points it is scored on.

Two methods:
  platt     a one-parameter logistic fit on the logit of the score. Monotone,
            cannot reorder predictions, so ROC-AUC is unchanged by construction.
  isotonic  a non-parametric monotone fit. More flexible, needs more data, and
            can tie adjacent scores, which may move ROC-AUC very slightly.

Usage:
  python3 scripts/recalibrate.py \
      --fit_truth  data_calfp/mhci/val_fold0.csv  --fit_pred  val_scored.csv \
      --test_truth data_calfp/mhci/test.csv       --test_pred test_scored.csv \
      --method platt --out_pred test_calibrated.csv --out_summary recalibration.csv

Truth files carry peptide, allele, label. Prediction files carry peptide,
allele and the score column.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calfp import stats as cs


def load(truth_path, pred_path, score_col):
    truth = pd.read_csv(truth_path)
    pred = pd.read_csv(pred_path)
    keys = ["peptide", "allele"]
    for frame, name in ((truth, truth_path), (pred, pred_path)):
        missing = [k for k in keys if k not in frame.columns]
        if missing:
            raise SystemExit(f"{name} is missing {missing}; found {list(frame.columns)}")
    if score_col not in pred.columns:
        raise SystemExit(f"{pred_path} has no column {score_col!r}; "
                         f"found {list(pred.columns)}")
    if "label" not in truth.columns:
        raise SystemExit(f"{truth_path} has no 'label' column")
    # select before merging: both frames may carry a 'label', and a silent
    # merge would produce label_x / label_y and drop the one meant here
    m = truth[keys + ["label"]].merge(pred[keys + [score_col]], on=keys, how="inner")
    if m.empty:
        raise SystemExit(f"no rows shared between {truth_path} and {pred_path}")
    if len(m) < len(truth):
        print(f"  note: {len(truth) - len(m):,} of {len(truth):,} truth rows "
              f"had no prediction and were dropped")
    return m["label"].to_numpy(int), m[score_col].to_numpy(float), m


def fit_calibrator(y, s, method):
    if method == "platt":
        z = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(z.reshape(-1, 1), y)
        def apply(x):
            zx = np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
            return lr.predict_proba(zx.reshape(-1, 1))[:, 1]
        return apply, {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(s, y)
    return (lambda x: iso.predict(x)), {"knots": int(len(iso.X_thresholds_)),
                                        "x": iso.X_thresholds_, "y": iso.y_thresholds_}


def report(y, s, bins):
    return dict(
        ece=cs.expected_calibration_error(y, s, n_bins=bins)[0],   # returns (ece, table)
        mce=cs.maximum_calibration_error(y, s, n_bins=bins),
        brier=cs.brier_score(y, s),
        brier_skill=cs.brier_skill_score(y, s),
        roc_auc=roc_auc_score(y, s),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit_truth", required=True)
    ap.add_argument("--fit_pred", required=True)
    ap.add_argument("--test_truth", required=True)
    ap.add_argument("--test_pred", required=True)
    ap.add_argument("--score_col", default="presentation_score")
    ap.add_argument("--method", choices=["platt", "isotonic"], default="platt")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out_pred", default="calibrated_predictions.csv")
    ap.add_argument("--out_summary", default="recalibration_summary.csv")
    ap.add_argument("--out_calibrator", default="calibrator.json",
                    help="Where to save the fitted mapping for predict.py. "
                         "Empty string disables saving.")
    a = ap.parse_args()

    if _os.path.abspath(a.fit_pred) == _os.path.abspath(a.test_pred):
        raise SystemExit(
            "fit and test predictions are the same file. Fitting and scoring on the "
            "same points understates the calibration error. Use a validation fold to "
            "fit and the held-out set to score.")

    print("fitting split:")
    y_fit, s_fit, _ = load(a.fit_truth, a.fit_pred, a.score_col)
    print(f"  {len(y_fit):,} pairs, base rate {y_fit.mean():.4f}")
    print("test split:")
    y_te, s_te, m_te = load(a.test_truth, a.test_pred, a.score_col)
    print(f"  {len(y_te):,} pairs, base rate {y_te.mean():.4f}")

    apply, params = fit_calibrator(y_fit, s_fit, a.method)
    iso_x, iso_y = params.get("x", []), params.get("y", [])
    s_cal = apply(s_te)

    before, after = report(y_te, s_te, a.bins), report(y_te, s_cal, a.bins)
    rows = []
    print(f"\n{'metric':14s} {'before':>10s} {'after':>10s}")
    for k in ("ece", "mce", "brier", "brier_skill", "roc_auc"):
        print(f"{k:14s} {before[k]:10.4f} {after[k]:10.4f}")
        rows.append(dict(metric=k, before=before[k], after=after[k],
                         method=a.method, n_fit=len(y_fit), n_test=len(y_te)))
    pd.DataFrame(rows).to_csv(a.out_summary, index=False)

    m_te = m_te.copy()
    m_te[a.score_col + "_calibrated"] = s_cal
    m_te.to_csv(a.out_pred, index=False)

    # save the fitted mapping so predict.py can apply it without refitting
    if a.out_calibrator:
        import json
        payload = dict(method=a.method, score_col=a.score_col,
                       n_fit=int(len(y_fit)), fit_base_rate=float(y_fit.mean()))
        if a.method == "platt":
            payload["a"], payload["b"] = params["a"], params["b"]
        else:
            payload["x"] = np.asarray(iso_x).tolist()
            payload["y"] = np.asarray(iso_y).tolist()
        with open(a.out_calibrator, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {a.out_calibrator}; pass it to predict.py --calibrator")
    print(f"\nwrote {a.out_summary} and {a.out_pred}")
    print(f"calibrator: {a.method} {params}")

    d_auc = after["roc_auc"] - before["roc_auc"]
    if a.method == "platt" and abs(d_auc) > 1e-9:
        print(f"  warning: Platt scaling is monotone and should leave ROC-AUC "
              f"unchanged, but it moved by {d_auc:+.2e}. Check for ties or "
              f"clipped scores before reporting this.")
    if after["ece"] >= before["ece"]:
        print("  note: calibration did not improve on this split. Report that "
              "outcome rather than the fitted mapping.")


if __name__ == "__main__":
    main()
