"""Phase 2 training: ESM2 embedding features vs phase-1 features.

Ablation on the WT-validated subset (same rows for every feature set, so
comparisons are fair):
  A. Phase-1 substitution features only (56)
  B. ESM features only (delta embedding 320 + mean window embedding 320
     + WT-marginal zero-shot log-odds 1)
  C. Combined A + B
Models: LightGBM and MLP (scikit-learn). Evaluation identical in spirit to
phase 1: random stratified 5-fold vs gene-disjoint GroupKFold (headline),
plus chromosome hold-out (leave-one-chromosome-group-out, 5 folds over
chromosomes). Cancer-gene subset reported for the combined LightGBM.

Usage:
    python src/esm_features.py     # first: mapping + embeddings
    python src/train_phase2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score, matthews_corrcoef, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_feature_matrix

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CANCER_GENES = ["TP53", "BRCA1", "BRCA2", "PTEN", "MSH2", "MLH1", "KRAS",
                "APC", "ATM", "CHEK2", "PALB2", "RB1", "NF1", "VHL",
                "CDH1", "STK11", "SMAD4", "BRAF", "PIK3CA"]


def metrics(y_true, y_prob) -> dict:
    pred = (y_prob >= 0.5).astype(int)
    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "mcc_at_0.5": round(float(matthews_corrcoef(y_true, pred)), 4),
    }


def make_model(kind: str):
    if kind == "LightGBM":
        # colsample_bytree=0.25: with 641-697 embedding features, per-tree
        # feature subsampling is both a regulariser and ~4x faster on CPU.
        # Same settings for every feature set, so the ablation stays fair.
        return LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=63,
            subsample=0.9, colsample_bytree=0.25, class_weight="balanced",
            random_state=SEED, verbose=-1)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3,
                      batch_size=256, learning_rate_init=1e-3,
                      max_iter=60, early_stopping=True,
                      random_state=SEED))


def oof_probs(X, y, splits, kind: str) -> np.ndarray:
    prob = np.zeros(len(y))
    for train_idx, test_idx in splits:
        model = make_model(kind)
        model.fit(X[train_idx], y[train_idx])
        prob[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    return prob


def chromosome_splits(chrom: np.ndarray, n_splits: int = 5):
    """Group chromosomes into folds (balanced by variant count)."""
    counts = pd.Series(chrom).value_counts()
    folds: list[list[str]] = [[] for _ in range(n_splits)]
    sizes = [0] * n_splits
    for c, n in counts.items():
        i = int(np.argmin(sizes))
        folds[i].append(c)
        sizes[i] += n
    splits = []
    for fold in folds:
        test = np.isin(chrom, fold)
        splits.append((np.where(~test)[0], np.where(test)[0]))
    return splits, folds


def main() -> None:
    df = pd.read_csv(DATA / "variants_mapped.csv.gz")
    emb = np.load(DATA / "esm_embeddings.npz")
    assert (emb["allele_id"] == df["allele_id"].to_numpy()).all(), \
        "embedding rows do not align with variants_mapped.csv.gz"
    y = df["label"].to_numpy()
    genes = df["gene"].to_numpy()
    print(f"{len(df)} WT-validated variants, {df['gene'].nunique()} genes, "
          f"{y.mean():.1%} pathogenic")

    X_phase1 = build_feature_matrix(df).to_numpy(dtype=np.float32)
    X_esm = np.hstack([
        emb["delta_hidden"].astype(np.float32),
        emb["mean_hidden"].astype(np.float32),
        emb["wt_log_odds"].reshape(-1, 1),
    ])
    feature_sets = {
        "A_phase1_only": X_phase1,
        "B_esm_only": X_esm,
        "C_combined": np.hstack([X_phase1, X_esm]),
    }
    print({k: v.shape for k, v in feature_sets.items()})

    # Zero-shot score alone (no training): lower log-odds = pathogenic.
    zero_shot = -emb["wt_log_odds"].astype(np.float64)
    results: dict = {
        "n_variants": int(len(df)),
        "n_genes": int(df["gene"].nunique()),
        "zero_shot_wt_log_odds": {
            "auroc": round(float(roc_auc_score(y, zero_shot)), 4),
            "auprc": round(float(average_precision_score(y, zero_shot)), 4),
        },
    }
    print("zero-shot", results["zero_shot_wt_log_odds"])

    random_splits = list(StratifiedKFold(
        5, shuffle=True, random_state=SEED).split(X_phase1, y))
    gene_splits = list(GroupKFold(5).split(X_phase1, y, groups=genes))
    chrom_splits, chrom_folds = chromosome_splits(df["chrom"].astype(str).to_numpy())
    results["chromosome_folds"] = chrom_folds

    oof_store = {}
    for fs_name, X in feature_sets.items():
        for kind in ["LightGBM", "MLP"]:
            name = f"{fs_name} + {kind}"
            entry = {}
            for eval_name, splits in [("random_split", random_splits),
                                      ("gene_disjoint", gene_splits),
                                      ("chromosome_holdout", chrom_splits)]:
                prob = oof_probs(X, y, splits, kind)
                entry[eval_name] = metrics(y, prob)
                oof_store[(name, eval_name)] = prob
                print(name, eval_name, entry[eval_name], flush=True)
            entry["auroc_leakage_gap"] = round(
                entry["random_split"]["auroc"]
                - entry["gene_disjoint"]["auroc"], 4)
            results[name] = entry

    # Cancer-gene subset, combined LightGBM gene-disjoint OOF.
    mask = df["gene"].isin(CANCER_GENES).to_numpy()
    prob = oof_store[("C_combined + LightGBM", "gene_disjoint")]
    results["cancer_gene_subset_combined_lightgbm_gene_disjoint"] = {
        "genes_present": sorted(df.loc[mask, "gene"].unique().tolist()),
        "variants": int(mask.sum()),
        **metrics(y[mask], prob[mask]),
    }
    print("cancer subset",
          results["cancer_gene_subset_combined_lightgbm_gene_disjoint"])

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "metrics_phase2.json", "w") as fh:
        json.dump(results, fh, indent=2)
    np.savez_compressed(
        RESULTS / "oof_phase2.npz",
        **{f"{n}|{e}": p for (n, e), p in oof_store.items()})

    # Figures: ablation ROC/PR (gene-disjoint) + calibration (combined).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in ["A_phase1_only + LightGBM", "B_esm_only + LightGBM",
                 "C_combined + LightGBM", "C_combined + MLP"]:
        p = oof_store[(name, "gene_disjoint")]
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, label=name)
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC — gene-disjoint (phase 2 ablation)")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=1, label="prevalence")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall — gene-disjoint")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "roc_pr_phase2.png", dpi=200)
    plt.close(fig)

    p = oof_store[("C_combined + LightGBM", "gene_disjoint")]
    bins = np.quantile(p, np.linspace(0, 1, 11))
    bins[0], bins[-1] = -1e-9, 1 + 1e-9
    idx = np.digitize(p, bins[1:-1])
    rows = [{"bin": b, "n": int((idx == b).sum()),
             "mean_predicted": float(p[idx == b].mean()),
             "observed_fraction": float(y[idx == b].mean())}
            for b in range(10) if (idx == b).sum()]
    cal = pd.DataFrame(rows)
    cal.to_csv(RESULTS / "calibration_phase2.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    ax.plot(cal["mean_predicted"], cal["observed_fraction"], "o-",
            label="Combined LightGBM (gene-disjoint)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed pathogenic fraction")
    ax.set_title("Calibration — phase 2 combined, gene-disjoint")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration_phase2.png", dpi=200)
    plt.close(fig)
    print("wrote results/metrics_phase2.json and figures")


if __name__ == "__main__":
    main()
