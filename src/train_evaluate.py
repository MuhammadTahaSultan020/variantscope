"""Train and evaluate VariantScope phase-1 models.

Compares logistic regression, random forest, LightGBM, and a gene-identity
null model under two evaluation designs:

1. Random split (comparable to most published numbers, but leaky: the same
   gene appears in train and test).
2. Gene-disjoint GroupKFold (headline honest estimate: test genes are never
   seen during training).

The gap between the two quantifies how much apparent performance comes from
gene identity rather than the variant itself.

Usage:
    python src/train_evaluate.py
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, matthews_corrcoef, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_feature_matrix

SEED = 42
DATA = Path("data/processed/clinvar_missense_labeled.csv.gz")
RESULTS = Path("results")


def metrics(y_true, y_prob) -> dict:
    pred = (y_prob >= 0.5).astype(int)
    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "mcc_at_0.5": round(float(matthews_corrcoef(y_true, pred)), 4),
    }


def gene_null_probs(train_genes, y_train, test_genes) -> np.ndarray:
    """Predict each test variant by its gene's pathogenic fraction in train.

    Genes unseen in training get the overall training prevalence. This model
    knows nothing about the variant itself — only which gene it is in.
    """
    frame = pd.DataFrame({"gene": train_genes, "y": y_train})
    frac = frame.groupby("gene")["y"].mean()
    prevalence = float(np.mean(y_train))
    return pd.Series(test_genes).map(frac).fillna(prevalence).to_numpy()


def make_models() -> dict:
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced",
                               random_state=SEED),
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1,
            class_weight="balanced_subsample", random_state=SEED,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.9, colsample_bytree=0.9, class_weight="balanced",
            random_state=SEED, verbose=-1,
        ),
    }


def cross_validate(X, y, genes, splitter, groups=None):
    """Out-of-fold probabilities for every model, including the gene null."""
    oof = {name: np.zeros(len(y)) for name in make_models()}
    oof["Gene-identity null"] = np.zeros(len(y))
    splits = splitter.split(X, y, groups) if groups is not None \
        else splitter.split(X, y)
    for train_idx, test_idx in splits:
        for name, model in make_models().items():
            model.fit(X.iloc[train_idx], y[train_idx])
            oof[name][test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
        oof["Gene-identity null"][test_idx] = gene_null_probs(
            genes[train_idx], y[train_idx], genes[test_idx]
        )
    return oof


def plot_curves(y, oof_random, oof_gene, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in oof_random:
        fpr, tpr, _ = roc_curve(y, oof_random[name])
        axes[0].plot(fpr, tpr, "--", alpha=0.55,
                     label=f"{name} random ({roc_auc_score(y, oof_random[name]):.3f})")
        fpr, tpr, _ = roc_curve(y, oof_gene[name])
        axes[0].plot(fpr, tpr, label=f"{name} gene-disjoint ({roc_auc_score(y, oof_gene[name]):.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC — random (dashed) vs gene-disjoint (solid)")
    axes[0].legend(fontsize=7, loc="lower right")

    for name in oof_random:
        prec, rec, _ = precision_recall_curve(y, oof_random[name])
        axes[1].plot(rec, prec, "--", alpha=0.55, label=f"{name} random")
        prec, rec, _ = precision_recall_curve(y, oof_gene[name])
        axes[1].plot(rec, prec, label=f"{name} gene-disjoint")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=1, label="prevalence")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall — random (dashed) vs gene-disjoint (solid)")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_calibration(y, prob, path: Path, title: str) -> pd.DataFrame:
    bins = np.quantile(prob, np.linspace(0, 1, 11))
    bins[0], bins[-1] = -1e-9, 1 + 1e-9
    idx = np.digitize(prob, bins[1:-1])
    rows = []
    for b in range(10):
        mask = idx == b
        if mask.sum():
            rows.append({
                "bin": b, "n": int(mask.sum()),
                "mean_predicted": float(prob[mask].mean()),
                "observed_fraction": float(y[mask].mean()),
            })
    cal = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    ax.plot(cal["mean_predicted"], cal["observed_fraction"], "o-",
            label="LightGBM (gene-disjoint)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed pathogenic fraction")
    ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return cal


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X = build_feature_matrix(df)
    y = df["label"].to_numpy()
    genes = df["gene"].to_numpy()
    print(f"{len(df)} variants, {df['gene'].nunique()} genes, "
          f"{y.mean():.1%} pathogenic, {X.shape[1]} features")

    oof_random = cross_validate(
        X, y, genes, StratifiedKFold(5, shuffle=True, random_state=SEED))
    oof_gene = cross_validate(
        X, y, genes, GroupKFold(5), groups=genes)

    results = {}
    for name in oof_random:
        results[name] = {
            "random_split": metrics(y, oof_random[name]),
            "gene_disjoint": metrics(y, oof_gene[name]),
            "auroc_leakage_gap": round(
                float(roc_auc_score(y, oof_random[name])
                      - roc_auc_score(y, oof_gene[name])), 4),
        }
        print(name, json.dumps(results[name]))

    # Cancer-gene subset: gene-disjoint LightGBM performance on variants in
    # well-known cancer-associated genes present in the dataset.
    cancer_genes = ["TP53", "BRCA1", "BRCA2", "PTEN", "MSH2", "MLH1",
                    "KRAS", "APC", "ATM", "CHEK2", "PALB2", "RB1", "NF1",
                    "VHL", "CDH1", "STK11", "SMAD4", "BRAF", "PIK3CA"]
    mask = df["gene"].isin(cancer_genes).to_numpy()
    if mask.sum() > 50 and len(np.unique(y[mask])) == 2:
        results["cancer_gene_subset_lightgbm_gene_disjoint"] = {
            "genes_present": sorted(df.loc[mask, "gene"].unique().tolist()),
            "variants": int(mask.sum()),
            **metrics(y[mask], oof_gene["LightGBM"][mask]),
        }
        print("cancer subset", results["cancer_gene_subset_lightgbm_gene_disjoint"])

    with open(RESULTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)

    plot_curves(y, oof_random, oof_gene, RESULTS / "roc_pr_curves.png")
    cal = plot_calibration(
        y, oof_gene["LightGBM"], RESULTS / "calibration.png",
        "Calibration — LightGBM, gene-disjoint")
    cal.to_csv(RESULTS / "calibration.csv", index=False)

    # Feature importance from a LightGBM fit on all data (for interpretation;
    # performance numbers above come from cross-validation, not this fit).
    model = make_models()["LightGBM"].fit(X, y)
    importance = pd.Series(model.feature_importances_, index=X.columns) \
        .sort_values(ascending=False)
    importance.to_csv(RESULTS / "feature_importance.csv",
                      header=["importance"])
    top = importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values)
    ax.set_xlabel("LightGBM split importance")
    ax.set_title("Top 20 features (phase 1: amino-acid properties)")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=200)
    plt.close(fig)
    print("Saved results to", RESULTS)


if __name__ == "__main__":
    main()
