"""A2: Within-gene AUROC/AUPRC distribution from gene-disjoint OOF (repeat 1;
mean-probability across repeats as sensitivity). Genes with >=10 variants and
both classes. Also stricter >=20 / >=5-per-class subsets in summary."""
import numpy as np, pandas as pd
from common import *

def per_gene(df, y, p, col):
    rows = []
    for gene, idx in df.groupby("gene").indices.items():
        idx = np.asarray(idx); yg, pg = y[idx], p[idx]
        if len(idx) >= 10 and len(np.unique(yg)) == 2:
            m = metrics(yg, pg)
            rows.append({"gene": gene, "n": len(idx), "n_pos": int(yg.sum()),
                         "prevalence": float(yg.mean()),
                         f"auroc_{col}": m["auroc"], f"auprc_{col}": m["auprc"],
                         f"mcc_{col}": m["mcc_at_0.5"], f"brier_{col}": m["brier"]})
    return pd.DataFrame(rows)

def summarise(s):
    return {"n_genes": int(len(s)), "mean": float(s.mean()),
            "median": float(s.median()), "q1": float(s.quantile(.25)),
            "q3": float(s.quantile(.75)), "sd": float(s.std(ddof=1)),
            "frac_gt_0.5": float((s > .5).mean()), "frac_gt_0.7": float((s > .7).mean()),
            "frac_gt_0.8": float((s > .8).mean()), "frac_lt_0.5": float((s < .5).mean())}

def main():
    df, y, X, zs, emb = load_all(sets=())
    allrep = RESULTS / "a1_oof_all_repeats.npz"
    if allrep.exists():
        d = np.load(allrep); p1, pm = d["prob_repeat1"], d["prob_mean"]
    else:  # core-first checkpoint: repeat 1 only, mean-prob pending repeats 2-5
        p1 = np.load(RESULTS / "a1_oof_repeat1.npz")["prob"]; pm = p1
    a = per_gene(df, y, p1, "repeat1")
    b = per_gene(df, y, pm, "meanprob")
    tab = a.merge(b.drop(columns=["n", "n_pos", "prevalence"]), on="gene")
    tab = tab.sort_values("auroc_repeat1", ascending=False)
    tab.to_csv(RESULTS / "a2_within_gene.csv", index=False)
    out = {"method": "Genes >=10 variants, both classes; gene-disjoint OOF repeat 1 "
                     "(primary) and mean probability over 5 repeats (sensitivity). "
                     "Unweighted per-gene distribution; variant-weighted means also given.",
           "n_genes_total": int(df.gene.nunique()),
           "variants_in_eligible_genes": int(tab.n.sum()),
           "auroc_repeat1": summarise(tab.auroc_repeat1),
           "auprc_repeat1": summarise(tab.auprc_repeat1),
           "auroc_meanprob": summarise(tab.auroc_meanprob),
           "auprc_meanprob": summarise(tab.auprc_meanprob),
           "variant_weighted_auroc_repeat1": float(np.average(tab.auroc_repeat1, weights=tab.n)),
           "variant_weighted_auprc_repeat1": float(np.average(tab.auprc_repeat1, weights=tab.n)),
           "subsets": {}}
    for name, sub in [("ge20_variants", tab[tab.n >= 20]),
                      ("ge5_each_class", tab[(tab.n_pos >= 5) & (tab.n - tab.n_pos >= 5)]),
                      ("ge50_variants", tab[tab.n >= 50])]:
        out["subsets"][name] = {"auroc": summarise(sub.auroc_repeat1),
                                "auprc": summarise(sub.auprc_repeat1)}
    out["top10_genes_by_n"] = tab.sort_values("n", ascending=False).head(10).to_dict("records")
    save_json(out, "a2_within_gene.json")
    u = out["auroc_repeat1"]; v = out["auprc_repeat1"]
    append_log(f"\n### A2 Within-gene performance (gene-disjoint OOF repeat 1)\n"
               f"- {u['n_genes']} genes (>=10 variants, both classes; "
               f"{out['variants_in_eligible_genes']} variants): within-gene AUROC "
               f"median {u['median']:.3f} (IQR {u['q1']:.3f}-{u['q3']:.3f}), mean "
               f"{u['mean']:.3f}; {u['frac_gt_0.7']:.1%} of genes >0.7, "
               f"{u['frac_lt_0.5']:.1%} <0.5. AUPRC median {v['median']:.3f} "
               f"(IQR {v['q1']:.3f}-{v['q3']:.3f}).\n"
               f"- Files: scripts/a2_within_gene.py, results/blockA/a2_within_gene.{{csv,json}}")

if __name__ == "__main__":
    main()
