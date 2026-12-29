"""A3: Identical-split baselines. Gene-disjoint = repeat-1 folds from A1;
random = StratifiedKFold(5, shuffle, seed 42). Models: gene-identity null
(train gene pathogenic fraction, unseen gene = train prior), AA-only LightGBM,
ESM zero-shot LLR (-wt_log_odds, no training; pooled OOF identical under both
splits by construction), embeddings-only LightGBM, combined LightGBM (gene-
disjoint reuses A1 repeat-1 OOF), combined logistic regression (StandardScaler
+ LogisticRegression C=1, class_weight balanced, lbfgs). Resumable per model."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

def gene_null_oof(genes, y, fold_id):
    p = np.full(len(y), np.nan)
    for f in range(int(fold_id.max()) + 1):
        tr, te = fold_id != f, fold_id == f
        prior = y[tr].mean()
        s = pd.Series(y[tr]).groupby(genes[tr]).mean()
        p[te] = pd.Series(genes[te]).map(s).fillna(prior).to_numpy()
    return p

def logreg_oof(X, y, fold_id):
    p = np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(folds_to_splits(fold_id)):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(C=1.0, class_weight="balanced",
                                             max_iter=1000, solver="lbfgs"))
        m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        print(f"  logreg fold {f} done", flush=True)
    return p

def get_oof(name, compute):
    cache = RESULTS / f"a3_oof_{name}.npz"
    if cache.exists():
        print(name, "cache", flush=True); return np.load(cache)["prob"]
    print(name, "computing", flush=True)
    p = compute(); np.savez_compressed(cache, prob=p); return p

def main():
    df, y, X, zs, emb = load_all()
    genes = df["gene"].to_numpy()
    gene_folds = np.load(RESULTS / "a1_oof_repeat1.npz")["fold_id"]
    rand_folds = np.empty(len(y), dtype=np.int64)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42)
                                 .split(X["aa"], y)):
        rand_folds[te] = f
    np.savez_compressed(RESULTS / "a3_folds.npz", gene_disjoint=gene_folds,
                        random=rand_folds, allele_id=df["allele_id"].to_numpy())
    # zero-shot as a "probability" for Brier/MCC: sigmoid of LLR (documented);
    # AUROC/AUPRC invariant to this monotone transform.
    zs_prob = 1 / (1 + np.exp(-zs))
    jobs = {}
    for split, fid in [("gene_disjoint", gene_folds), ("random", rand_folds)]:
        jobs[f"gene_null__{split}"] = lambda fid=fid: gene_null_oof(genes, y, fid)
        jobs[f"aa_lgbm__{split}"] = lambda fid=fid, split=split: oof_lgbm(X["aa"], y, fid, 2000, "aa", cache_name=f"a3_aa_{split}")
        jobs[f"esm_lgbm__{split}"] = lambda fid=fid, split=split: oof_lgbm(X["esm"], y, fid, 3000, "esm", cache_name=f"a3_esm_{split}")
        jobs[f"combined_logreg__{split}"] = lambda fid=fid: logreg_oof(X["combined"], y, fid)
    jobs["combined_lgbm__random"] = lambda: oof_lgbm(X["combined"], y, rand_folds, 4000, "comb-rand", cache_name="a3_combined_random")
    oofs = {name: get_oof(name, fn) for name, fn in jobs.items()}
    oofs["combined_lgbm__gene_disjoint"] = np.load(
        RESULTS / "a1_oof_repeat1.npz")["prob"]  # identical folds/model as A1 repeat 1
    oofs["esm_zeroshot__gene_disjoint"] = zs_prob
    oofs["esm_zeroshot__random"] = zs_prob
    rows = []
    for name, p in sorted(oofs.items()):
        model, split = name.split("__")
        m = metrics(y, p); m.update(model=model, split=split); rows.append(m)
        print(name, {k: round(m[k], 4) for k in ["auroc", "auprc", "mcc_at_0.5", "brier"]}, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "a3_baselines.csv", index=False)
    np.savez_compressed(RESULTS / "a3_oof_all.npz",
                        allele_id=df["allele_id"].to_numpy(), y=y, **oofs)
    gaps = {}
    for model in tab.model.unique():
        g = tab[(tab.model == model) & (tab.split == "gene_disjoint")].iloc[0]
        r = tab[(tab.model == model) & (tab.split == "random")].iloc[0]
        gaps[model] = {"auroc_random_minus_gene_disjoint": float(r.auroc - g.auroc),
                       "auprc_random_minus_gene_disjoint": float(r.auprc - g.auprc)}
    save_json({"method": "Identical folds within each split type. Gene-disjoint = A1 "
                         "repeat-1 folds. Random = StratifiedKFold seed 42. Zero-shot "
                         "score -wt_log_odds; sigmoid(LLR) used only for Brier/MCC. "
                         "Combined LightGBM gene-disjoint = A1 repeat-1 OOF (same folds).",
               "table": rows, "leakage_gaps": gaps}, "a3_baselines.json")
    def cell(model, split):
        r = tab[(tab.model == model) & (tab.split == split)].iloc[0]
        return f"{r.auroc:.3f}/{r.auprc:.3f}"
    append_log("\n### A3 Identical-split baselines (AUROC/AUPRC, gene-disjoint vs random)\n"
               + "\n".join(f"- {m}: {cell(m,'gene_disjoint')} vs {cell(m,'random')} "
                           f"(AUROC gap {gaps[m]['auroc_random_minus_gene_disjoint']:+.3f})"
                           for m in ["gene_null", "aa_lgbm", "esm_zeroshot", "esm_lgbm",
                                     "combined_lgbm", "combined_logreg"])
               + "\n- Files: scripts/a3_baselines.py, results/blockA/a3_*")

if __name__ == "__main__":
    main()
