"""A6: Error analysis on gene-disjoint OOF (A1 repeat 1). Subgroups:
prot_len quartile (variant-level), review_stars 2 vs >=3, per-gene variant
count bins, per-gene label-balance bins (descriptive only: stratifier uses
full-data gene label fraction, so it is not a prospective variable), cancer
genes (19-gene list from train_phase2.py) vs non-cancer, match_type, WT AA
groups, mutant AA groups, WT->mut physicochemical class change.
>=3-star sensitivity: (a) eval-only on >=3-star subset of the OOF;
(b) train+eval within >=3-star subset, gene-disjoint 5-fold combined
LightGBM (smaller training set, so not directly comparable to (a))."""
import numpy as np, pandas as pd
from common import *

AA_GROUPS = {"hydrophobic": "AILMVFWY", "polar": "STNQ", "positive": "RKH",
             "negative": "DE", "special": "CGP"}
def aa_group(a):
    return next(k for k, v in AA_GROUPS.items() if a in v)

def subgroup_rows(df, y, p, series, dimension):
    series = pd.Series(np.asarray(series))
    rows = []
    for level, idx in series.groupby(series, observed=True).indices.items():
        idx = np.asarray(idx)
        m = metrics(y[idx], p[idx])
        rows.append({"dimension": dimension, "level": str(level), **m,
                     "mean_pred": float(p[idx].mean())})
    return rows

def main():
    df, y, X, zs, emb = load_all(sets=('combined',))
    p = np.load(RESULTS / "a1_oof_repeat1.npz")["prob"]
    gene_n = df.groupby("gene")["label"].transform("size")
    gene_prev = df.groupby("gene")["label"].transform("mean")
    rows = []
    rows += subgroup_rows(df, y, p, pd.qcut(df.prot_len, 4, duplicates="drop")
                          .astype(str), "prot_len_quartile")
    rows += subgroup_rows(df, y, p, np.where(df.review_stars >= 3, ">=3", "2"),
                          "review_stars")
    rows += subgroup_rows(df, y, p, pd.cut(gene_n, [0, 1, 4, 9, 24, 99, 10**9],
                          labels=["1", "2-4", "5-9", "10-24", "25-99", "100+"])
                          .astype(str), "gene_variant_count")
    rows += subgroup_rows(df, y, p, pd.cut(gene_prev, [-.01, 0, .25, .5, .75, .999, 1.01],
                          labels=["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1)", "1"])
                          .astype(str), "gene_label_balance_descriptive")
    rows += subgroup_rows(df, y, p, np.where(df.gene.isin(CANCER_GENES),
                          "cancer19", "non_cancer"), "cancer_genes")
    rows += subgroup_rows(df, y, p, df.match_type, "match_type")
    rows += subgroup_rows(df, y, p, df.wt_aa.map(aa_group), "wt_aa_group")
    rows += subgroup_rows(df, y, p, df.mut_aa.map(aa_group), "mut_aa_group")
    rows += subgroup_rows(df, y, p, df.wt_aa.map(aa_group) + "->" +
                          df.mut_aa.map(aa_group), "wt_to_mut_group")
    rows += subgroup_rows(df, y, p, df.wt_aa, "wt_aa")
    rows += subgroup_rows(df, y, p, df.mut_aa, "mut_aa")
    rows += subgroup_rows(df, y, p, pd.qcut(df.position / df.prot_len, 4,
                          duplicates="drop").astype(str), "relative_position_quartile")
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "a6_error_analysis.csv", index=False)
    # >=3-star sensitivity
    mask = (df.review_stars >= 3).to_numpy()
    eval_only = metrics(y[mask], p[mask])
    cache = RESULTS / "a6_stars_ge3_oof.npz"
    if cache.exists():
        p_sub = np.load(cache)["prob"]; print("stars subset cache", flush=True)
    else:
        fid_sub, _, _ = balanced_group_folds(df.gene.to_numpy()[mask], y[mask], 5, seed=21)
        p_sub = oof_lgbm(X["combined"][mask], y[mask], fid_sub, 7000, "stars>=3", cache_name="a6_stars")
        np.savez_compressed(cache, prob=p_sub, fold_id=fid_sub,
                            allele_id=df.allele_id.to_numpy()[mask])
    train_eval = metrics(y[mask], p_sub)
    stars = {"n_variants_ge3": int(mask.sum()),
             "n_genes_ge3": int(df.gene[mask].nunique()),
             "prevalence_ge3": float(y[mask].mean()),
             "eval_only_from_full_oof": eval_only,
             "train_and_eval_within_subset_gene_disjoint": train_eval,
             "note": "train+eval uses only >=3-star variants for training "
                     "(much smaller), so lower performance there does not "
                     "imply >=3-star labels are harder per se"}
    # worst/best genes by Brier among >=25-variant genes (descriptive)
    g = df.assign(p=p).groupby("gene").apply(
        lambda d: pd.Series({"n": len(d), "prevalence": d.label.mean(),
                             "brier": np.mean((d.label - d.p) ** 2),
                             "mean_pred": d.p.mean()}), include_groups=False)
    g = g[g.n >= 25].sort_values("brier", ascending=False)
    g.to_csv(RESULTS / "a6_gene_brier_ge25.csv")
    save_json({"method": __doc__, "overall_repeat1": metrics(y, p),
               "stars_ge3_sensitivity": stars,
               "worst_genes_brier_ge25": g.head(15).reset_index().to_dict("records")},
              "a6_error_analysis.json")
    def cell(dim, level):
        r = tab[(tab.dimension == dim) & (tab.level == level)]
        if len(r) == 0: return "n/a"
        r = r.iloc[0]; return f"AUROC {r.auroc:.3f}/AUPRC {r.auprc:.3f} (n={int(r.n)}, prev {r.prevalence:.3f})"
    append_log("\n### A6 Error analysis (gene-disjoint OOF repeat 1)\n"
               f"- review_stars 2: {cell('review_stars','2')}; >=3: {cell('review_stars','>=3')}\n"
               f"- cancer19: {cell('cancer_genes','cancer19')}; non-cancer: {cell('cancer_genes','non_cancer')}\n"
               f"- match primary: {cell('match_type','primary')}; isoform: {cell('match_type','isoform')}; alias: {cell('match_type','alias')}\n"
               f"- >=3-star train+eval within subset: AUROC {train_eval['auroc']:.4f}/"
               f"AUPRC {train_eval['auprc']:.4f} (n={int(mask.sum())})\n"
               "- Full subgroup table: results/blockA/a6_error_analysis.csv; "
               "scripts/a6_error_analysis.py")

if __name__ == "__main__":
    main()
