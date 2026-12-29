"""Shared helpers for Block B experiments (temporal / DMS / external)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.linear_model import LogisticRegression

PAPER = Path(__file__).resolve().parent.parent  # experiments/
REPO = PAPER.parent  # repository root
RESULTS = PAPER / "results"
DATA = PAPER / "data"
sys.path.insert(0, str(REPO / "src"))


def load_clinvar():
    df = pd.read_csv(REPO / "data/processed/variants_mapped.csv.gz")
    emb = np.load(REPO / "data/processed/esm_embeddings.npz")
    assert (emb["allele_id"] == df["allele_id"].to_numpy()).all()
    return df, emb


def combined_X(df, emb):
    from features import build_feature_matrix
    x1 = build_feature_matrix(df).to_numpy(dtype=np.float32)
    xesm = np.hstack([emb["delta_hidden"].astype(np.float32),
                      emb["mean_hidden"].astype(np.float32),
                      emb["wt_log_odds"].reshape(-1, 1).astype(np.float32)])
    return np.hstack([x1, xesm])


def make_lgbm(seed=42):
    from lightgbm import LGBMClassifier
    # Exactly repo/src/train_phase2.py combined-model settings.
    return LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                          subsample=0.9, colsample_bytree=0.25,
                          class_weight="balanced", random_state=seed, verbose=-1)


def sens_at_spec(y, p, target):
    fpr, tpr, thr = roc_curve(y, p)
    spec = 1 - fpr
    ok = spec >= target
    if not ok.any():
        return {"sens": None, "threshold": None, "achieved_spec": None}
    i = np.argmax(np.where(ok, tpr, -1))
    return {"sens": float(tpr[i]), "threshold": float(thr[i]),
            "achieved_spec": float(spec[i])}


def calibration(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
    ece = 0.0; rows = []
    for b in range(10):
        m = idx == b
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
            rows.append({"bin": b, "n": int(m.sum()),
                         "mean_pred": float(p[m].mean()),
                         "observed": float(y[m].mean())})
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logit, y)
    return {"ece_10_equal_width": float(ece),
            "calibration_intercept": float(lr.intercept_[0]),
            "calibration_slope": float(lr.coef_[0][0]),
            "mean_pred": float(p.mean()), "prevalence": float(y.mean()),
            "bins": rows}


def full_metrics(y, p):
    y = np.asarray(y); p = np.asarray(p, float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
           "prevalence": float(y.mean())}
    if len(np.unique(y)) < 2:
        return out
    out.update({
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "mcc_at_0.5": float(matthews_corrcoef(y, (p >= 0.5).astype(int))),
        "brier": float(brier_score_loss(y, p)),
        "sens_at_spec90": sens_at_spec(y, p, 0.90),
        "sens_at_spec95": sens_at_spec(y, p, 0.95),
        "calibration": calibration(y, p),
    })
    return out
