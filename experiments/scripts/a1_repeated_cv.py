"""A1: Repeated gene-disjoint CV (5 repeats x 5 folds), combined LightGBM.

Split: balanced_group_folds (gene shuffle seed=repeat, greedy balance of
variant count + positives). Model seed = 1000*repeat+fold. Resumable at fold
level (foldcache) and repeat level (a1_oof_repeat{r}.npz).
Order (core-first checkpointing, full scope unchanged): run with
A1_REPEATS=1 first -> repeat-1 OOF + gene-cluster bootstrap CIs checkpointed
immediately; later A1_REPEATS=2,3,4,5 -> full 5-repeat summary. Default runs
all 5 repeats. Bootstrap: 1000 gene-cluster resamples on repeat-1 OOF.
"""
import os
import numpy as np, pandas as pd
from common import *

ALL_REPEATS = [1, 2, 3, 4, 5]
REPEATS = [int(x) for x in os.environ.get("A1_REPEATS", "1,2,3,4,5").split(",")]

def bootstrap_repeat1(df, y, p1):
    genes = df["gene"].to_numpy()
    rng = np.random.default_rng(20261227)
    uniq, inv = np.unique(genes, return_inverse=True)
    gene_rows = [np.where(inv == i)[0] for i in range(len(uniq))]
    boot = {k: [] for k in ["auroc", "auprc", "mcc_at_0.5", "brier"]}
    for b in range(1000):
        sampled = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([gene_rows[i] for i in sampled])
        m = metrics(y[idx], p1[idx])
        for k in boot: boot[k].append(m[k])
        if (b + 1) % 200 == 0: print(f"bootstrap {b+1}/1000", flush=True)
    np.savez_compressed(RESULTS / "a1_bootstrap_repeat1.npz",
                        **{k: np.array(v) for k, v in boot.items()})
    point = metrics(y, p1)
    return {k: {"point_repeat1": point[k], "boot_mean": float(np.mean(v)),
                "boot_sd": float(np.std(v, ddof=1)),
                "ci95_lo": float(np.percentile(v, 2.5)),
                "ci95_hi": float(np.percentile(v, 97.5))}
            for k, v in boot.items()}

def main():
    df, y, X, zs, emb = load_all(sets=('combined',))
    genes = df["gene"].to_numpy()
    probs = {}
    for r in REPEATS:
        fold_id, _, _ = balanced_group_folds(genes, y, 5, seed=r)
        cache = RESULTS / f"a1_oof_repeat{r}.npz"
        if cache.exists():
            d = np.load(cache); p = d["prob"]
            print(f"repeat {r}: loaded cache", flush=True)
        else:
            print(f"repeat {r}: training", flush=True)
            p = oof_lgbm(X["combined"], y, fold_id, seed_base=1000 * r,
                         label=f"repeat{r}", cache_name=f"a1_repeat{r}")
            np.savez_compressed(cache, prob=p, fold_id=fold_id,
                                allele_id=df["allele_id"].to_numpy())
        probs[r] = p
        print("repeat", r, metrics(y, p), flush=True)
    # collect every repeat available on disk
    for r in ALL_REPEATS:
        cache = RESULTS / f"a1_oof_repeat{r}.npz"
        if r not in probs and cache.exists():
            probs[r] = np.load(cache)["prob"]
    rows = []
    for r in sorted(probs):
        m = metrics(y, probs[r]); m["repeat"] = r; m["seed"] = r; rows.append(m)
    pd.DataFrame(rows).to_csv(RESULTS / "a1_repeated_cv_metrics.csv", index=False)
    # bootstrap checkpoint as soon as repeat 1 exists
    cis = None
    boot_json = RESULTS / "a1_repeat1_bootstrap.json"
    if 1 in probs:
        if boot_json.exists() and os.environ.get("A1_REBOOTSTRAP") != "1":
            import json; cis = json.load(open(boot_json))["gene_cluster_bootstrap_repeat1"]
            print("bootstrap: loaded checkpoint", flush=True)
        else:
            cis = bootstrap_repeat1(df, y, probs[1])
            d1 = np.load(RESULTS / "a1_oof_repeat1.npz"); fid = d1["fold_id"]
            balance = [{"fold": f, "n": int((fid == f).sum()),
                        "n_genes": int(len(np.unique(genes[fid == f]))),
                        "prevalence": float(y[fid == f].mean())} for f in range(5)]
            save_json({"repeat1_metrics": metrics(y, probs[1]),
                       "repeat1_fold_balance": balance,
                       "gene_cluster_bootstrap_repeat1": cis},
                      "a1_repeat1_bootstrap.json")
            m1 = metrics(y, probs[1])
            append_log(f"\n### A1 repeat 1 + bootstrap (checkpoint, repeats 2-5 pending)\n"
                       f"- Repeat-1 gene-disjoint OOF: AUROC {m1['auroc']:.4f}, AUPRC "
                       f"{m1['auprc']:.4f}, MCC {m1['mcc_at_0.5']:.4f}, Brier "
                       f"{m1['brier']:.4f}, sens@90%spec {m1['sens_at_90spec']:.4f}, "
                       f"@95%spec {m1['sens_at_95spec']:.4f}.\n"
                       f"- Gene-cluster bootstrap 95% CIs (1000 resamples): AUROC "
                       f"[{cis['auroc']['ci95_lo']:.4f}, {cis['auroc']['ci95_hi']:.4f}], "
                       f"AUPRC [{cis['auprc']['ci95_lo']:.4f}, {cis['auprc']['ci95_hi']:.4f}], "
                       f"MCC [{cis['mcc_at_0.5']['ci95_lo']:.4f}, {cis['mcc_at_0.5']['ci95_hi']:.4f}], "
                       f"Brier [{cis['brier']['ci95_lo']:.4f}, {cis['brier']['ci95_hi']:.4f}].\n"
                       f"- Files: results/blockA/a1_oof_repeat1.npz, a1_repeat1_bootstrap.json")
    if len(probs) < 5:
        print(f"partial: repeats {sorted(probs)} done; full summary pending",
              flush=True)
        return
    met = pd.DataFrame(rows)
    keys = ["auroc", "auprc", "mcc_at_0.5", "sens_at_90spec",
            "sens_at_95spec", "brier", "accuracy_at_0.5"]
    summary = {k: {"mean": float(met[k].mean()), "sd": float(met[k].std(ddof=1)),
                   "min": float(met[k].min()), "max": float(met[k].max())}
               for k in keys}
    d1 = np.load(RESULTS / "a1_oof_repeat1.npz"); fid = d1["fold_id"]
    balance = [{"fold": f, "n": int((fid == f).sum()),
                "n_genes": int(len(np.unique(genes[fid == f]))),
                "prevalence": float(y[fid == f].mean())} for f in range(5)]
    p_mean = np.mean([probs[r] for r in ALL_REPEATS], axis=0)
    np.savez_compressed(RESULTS / "a1_oof_all_repeats.npz",
                        allele_id=df["allele_id"].to_numpy(), y=y,
                        **{f"prob_repeat{r}": probs[r] for r in ALL_REPEATS},
                        prob_mean=p_mean)
    out = {"method": "5 repeats x 5 folds gene-disjoint, balanced greedy gene "
                     "assignment (shuffle seed=repeat), combined LightGBM "
                     "(500 trees, lr .05, leaves 63, colsample .25, balanced; "
                     "model seed 1000*repeat+fold). Bootstrap: 1000 gene-cluster "
                     "resamples on repeat-1 OOF, percentile 95% CI.",
           "per_repeat": rows, "summary_mean_sd": summary,
           "repeat1_fold_balance": balance,
           "gene_cluster_bootstrap_repeat1": cis,
           "mean_prob_ensemble_descriptive": metrics(y, p_mean)}
    save_json(out, "a1_repeated_cv.json")
    append_log(f"\n### A1 Repeated gene-disjoint CV complete (combined LightGBM)\n"
               f"- AUROC {summary['auroc']['mean']:.4f}±{summary['auroc']['sd']:.4f}, "
               f"AUPRC {summary['auprc']['mean']:.4f}±{summary['auprc']['sd']:.4f}, "
               f"MCC {summary['mcc_at_0.5']['mean']:.4f}±{summary['mcc_at_0.5']['sd']:.4f}, "
               f"Brier {summary['brier']['mean']:.4f}±{summary['brier']['sd']:.4f} "
               f"(mean±SD, 5 repeats x 5 folds). Sens@90%spec "
               f"{summary['sens_at_90spec']['mean']:.4f}, @95%spec "
               f"{summary['sens_at_95spec']['mean']:.4f}.\n"
               f"- Files: scripts/a1_repeated_cv.py, results/blockA/a1_*")

if __name__ == "__main__":
    main()
