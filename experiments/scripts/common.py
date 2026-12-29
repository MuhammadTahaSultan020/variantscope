"""Shared utilities for VariantScope paper Block A (core evaluation).

Data: repo/data/processed/variants_mapped.csv.gz (66,133 WT-validated ClinVar
missense variants, 7,422 genes) + esm_embeddings.npz (ESM2-8M delta_hidden,
mean_hidden 320d each, wt_log_odds). Feature sets match src/train_phase2.py:
AA = 56 substitution features; ESM = delta+mean+wt_log_odds (641);
combined = 697. LightGBM hyper-parameters identical to train_phase2.py
(n_estimators=500, lr=0.05, num_leaves=63, subsample=0.9, colsample_bytree=
0.25, class_weight='balanced'); n_jobs capped at 4. Note: as in the original
code, `subsample` is set without `subsample_freq`, so LightGBM bagging is
inactive; kept identical for comparability and documented as a caveat.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             matthews_corrcoef, roc_auc_score, roc_curve)

PAPER = Path(__file__).resolve().parent.parent  # experiments/
REPO = PAPER.parent  # repository root
RESULTS = PAPER / "results" / "blockA"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src"))
from features import build_feature_matrix  # noqa: E402

CANCER_GENES = ["TP53", "BRCA1", "BRCA2", "PTEN", "MSH2", "MLH1", "KRAS",
                "APC", "ATM", "CHEK2", "PALB2", "RB1", "NF1", "VHL",
                "CDH1", "STK11", "SMAD4", "BRAF", "PIK3CA"]


def load_all(sets=("aa", "esm", "combined"), keep_emb=False):
    df = pd.read_csv(REPO / "data/processed/variants_mapped.csv.gz")
    emb = np.load(REPO / "data/processed/esm_embeddings.npz")
    assert (emb["allele_id"] == df["allele_id"].to_numpy()).all()
    y = df["label"].to_numpy(dtype=np.int64)
    X = {}
    X_aa = build_feature_matrix(df).to_numpy(dtype=np.float32) \
        if ("aa" in sets or "combined" in sets) else None
    X_esm = np.hstack([emb["delta_hidden"].astype(np.float32),
                       emb["mean_hidden"].astype(np.float32),
                       emb["wt_log_odds"].astype(np.float32).reshape(-1, 1)]) \
        if ("esm" in sets or "combined" in sets) else None
    if "aa" in sets: X["aa"] = X_aa
    if "esm" in sets: X["esm"] = X_esm
    if "combined" in sets: X["combined"] = np.hstack([X_aa, X_esm]).astype(np.float32)
    zero_shot = -emb["wt_log_odds"].astype(np.float64)  # higher = pathogenic
    return df, y, X, zero_shot, (emb if keep_emb else None)


def make_lgbm(seed: int) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                          subsample=0.9, colsample_bytree=0.25,
                          class_weight="balanced", random_state=seed,
                          n_jobs=4, verbose=-1)


def sens_at_spec(y, p, target_spec):
    fpr, tpr, _ = roc_curve(y, p)
    ok = (1 - fpr) >= target_spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def metrics(y, p, sample_weight=None) -> dict:
    y = np.asarray(y); p = np.asarray(p, dtype=np.float64)
    out = {"n": int(len(y)), "prevalence": float(np.average(y, weights=sample_weight))}
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p, sample_weight=sample_weight))
        out["auprc"] = float(average_precision_score(y, p, sample_weight=sample_weight))
        if sample_weight is None:
            out["sens_at_90spec"] = sens_at_spec(y, p, 0.90)
            out["sens_at_95spec"] = sens_at_spec(y, p, 0.95)
    pred = (p >= 0.5).astype(int)
    out["mcc_at_0.5"] = float(matthews_corrcoef(y, pred, sample_weight=sample_weight)) \
        if len(np.unique(pred)) == 2 else 0.0
    out["brier"] = float(brier_score_loss(y, np.clip(p, 0, 1), sample_weight=sample_weight))
    out["accuracy_at_0.5"] = float(np.average(pred == y, weights=sample_weight))
    return out


def balanced_group_folds(groups, y, n_splits=5, seed=0, proportions=None):
    """Assign whole groups to folds balancing variant count and positives.

    Groups are shuffled with `seed`, then processed largest-first (stable sort
    after shuffle, so ties/small groups vary by seed) and greedily placed in
    the fold minimising squared normalised deviation of (n, n_pos) from the
    fold targets after placement. Returns fold_id array aligned to rows.
    """
    groups = np.asarray(groups); y = np.asarray(y)
    uniq, inv = np.unique(groups, return_inverse=True)
    g_n = np.bincount(inv).astype(np.float64)
    g_pos = np.bincount(inv, weights=y).astype(np.float64)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-g_n[order], kind="stable")]
    if proportions is None:
        proportions = np.ones(n_splits) / n_splits
    proportions = np.asarray(proportions, dtype=np.float64)
    proportions = proportions / proportions.sum()
    tgt_n = proportions * g_n.sum()
    tgt_pos = proportions * g_pos.sum()
    fold_n = np.zeros(n_splits); fold_pos = np.zeros(n_splits)
    g_fold = np.empty(len(uniq), dtype=np.int64)
    unequal = not np.allclose(proportions, proportions[0])
    for g in order:
        if unequal:
            # Fill folds proportionally: place in fold with lowest current
            # fill ratio (max of n and positives). The squared-deviation
            # cost below is biased toward the largest fold when targets
            # are unequal (found in A5: train prevalence 0.51 vs test 0.25).
            cost = np.maximum(fold_n / tgt_n, fold_pos / tgt_pos)
        else:
            cost = ((fold_n + g_n[g]) / tgt_n) ** 2 + ((fold_pos + g_pos[g]) / tgt_pos) ** 2
        f = int(np.argmin(cost))
        g_fold[g] = f; fold_n[f] += g_n[g]; fold_pos[f] += g_pos[g]
    return g_fold[inv], uniq, g_fold


def folds_to_splits(fold_id, n_splits=5):
    return [(np.where(fold_id != f)[0], np.where(fold_id == f)[0])
            for f in range(n_splits)]


def oof_lgbm(X, y, fold_id, seed_base=0, label="", cache_name=None):
    """OOF probabilities; fold-level checkpoint cache if cache_name given."""
    p = np.full(len(y), np.nan)
    cache = RESULTS / f"foldcache_{cache_name}.npz" if cache_name else None
    if cache is not None and cache.exists():
        d = np.load(cache)
        if np.array_equal(d["fold_id"], fold_id) and d["seed_base"] == seed_base:
            p = d["prob"].astype(np.float64)
            print(f"  {label}: resumed {int((~np.isnan(p)).sum())}/{len(p)} "
                  f"cached rows", flush=True)
    for f, (tr, te) in enumerate(folds_to_splits(fold_id, int(fold_id.max()) + 1)):
        if not np.isnan(p[te]).any():
            print(f"  {label} fold {f}: cached", flush=True); continue
        t0 = time.time()
        m = make_lgbm(seed_base + f)
        def _progress(env, _t0=t0, _label=label, _f=f):
            if env.iteration % 50 == 49:
                print(f"  {_label} fold {_f}: tree {env.iteration + 1}/500 "
                      f"({time.time() - _t0:.0f}s)", flush=True)
        m.fit(X[tr], y[tr], callbacks=[_progress])
        p[te] = m.predict_proba(X[te])[:, 1]
        print(f"  {label} fold {f}: n_test={len(te)} "
              f"auroc={roc_auc_score(y[te], p[te]):.4f} ({time.time()-t0:.0f}s)",
              flush=True)
        if cache is not None:
            np.savez_compressed(cache, prob=p, fold_id=fold_id,
                                seed_base=seed_base)
    assert not np.isnan(p).any()
    return p


def save_json(obj, name):
    path = RESULTS / name
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    print("wrote", path, flush=True)
    return path


def append_log(text):
    with open(PAPER / "EXPERIMENT-LOG.md", "a") as fh:
        fh.write(text.rstrip() + "\n")
