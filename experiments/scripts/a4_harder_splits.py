"""A4: Harder splits, combined LightGBM.
- Position-disjoint: group = gene+protein position. This is also the
  codon-disjoint grouping at protein level: one codon encodes each residue
  position in the canonical transcript used for WT validation, so holding out
  gene+position holds out that codon; no separate run (identical grouping).
  Caveat: alternative transcripts/isoforms could in principle place a
  different codon at the same gene+position label; match_type isoform/alias
  rows (5.1%) make exact genomic-codon identity approximate.
- Homology/family-disjoint proxy: per-gene fingerprint = mean of mean_hidden
  over the gene's variants, L2-normalised; spherical KMeans (k=200, seed 42)
  on fingerprints; GroupKFold-style balanced assignment by cluster. This is
  an embedding-similarity proxy, NOT curated gene families/paralogues:
  fingerprints average over ascertained variant windows only, and ESM
  similarity conflates fold, function and composition. It removes close
  embedding neighbours from train, which is stricter than gene-disjoint in
  that specific sense; true family leakage may remain.
- Chromosome holdout: reuses existing repo OOF (results/oof_phase2.npz,
  combined LightGBM, chromosome-grouped folds from train_phase2.py) and
  verifies it reproduces metrics_phase2.json; not retrained.
"""
import json
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from common import *

def run_split(name, groups, y, X, seed):
    cache = RESULTS / f"a4_oof_{name}.npz"
    fold_id, uniq, g_fold = balanced_group_folds(groups, y, 5, seed=seed)
    if cache.exists():
        d = np.load(cache); p, fold_id = d["prob"], d["fold_id"]
        print(name, "cache", flush=True)
    else:
        print(name, f"{len(uniq)} groups; training", flush=True)
        p = oof_lgbm(X, y, fold_id, seed_base=5000, label=name, cache_name=f"a4_{name}")
        np.savez_compressed(cache, prob=p, fold_id=fold_id)
    return p, fold_id, uniq, g_fold

def main():
    df, y, X, zs, emb = load_all(sets=('combined',), keep_emb=True)
    genes = df["gene"].to_numpy()
    results = {}
    # position / codon
    pos_groups = (df["gene"] + ":" + df["position"].astype(str)).to_numpy()
    p, fid, uniq, _ = run_split("position_disjoint", pos_groups, y, X["combined"], seed=11)
    results["position_disjoint"] = {**metrics(y, p), "n_groups": int(len(uniq)),
        "note": "group=gene+protein position; identical grouping to codon-disjoint "
                "at protein level (one codon per residue in canonical transcript)"}
    # homology proxy clusters
    mean_hidden = emb["mean_hidden"].astype(np.float32)
    uniq_genes, inv = np.unique(genes, return_inverse=True)
    fp = np.zeros((len(uniq_genes), 320), dtype=np.float64)
    np.add.at(fp, inv, mean_hidden)
    fp /= np.bincount(inv)[:, None]
    fp /= np.linalg.norm(fp, axis=1, keepdims=True)
    km = KMeans(n_clusters=200, n_init=10, random_state=42).fit(fp)
    gene_cluster = km.labels_
    var_cluster = gene_cluster[inv]
    pd.DataFrame({"gene": uniq_genes, "cluster": gene_cluster,
                  "n_variants": np.bincount(inv)}).to_csv(
        RESULTS / "a4_gene_clusters.csv", index=False)
    cl_sizes = pd.Series(gene_cluster).value_counts()
    # nearest-neighbour cosine between gene fingerprints (sample for speed)
    rng = np.random.default_rng(0)
    samp = rng.choice(len(uniq_genes), 1000, replace=False)
    sims = fp[samp] @ fp.T
    np.fill_diagonal(sims, -1)  # only removes self if samp index == column; approx ok
    for i, g in enumerate(samp): sims[i, g] = -1
    nn = sims.max(axis=1)
    p, fid, uniq_c, _ = run_split("homology_cluster_disjoint", var_cluster, y,
                                  X["combined"], seed=12)
    results["homology_cluster_disjoint"] = {**metrics(y, p),
        "n_clusters": 200,
        "cluster_gene_count": {"min": int(cl_sizes.min()), "median": float(cl_sizes.median()),
                               "max": int(cl_sizes.max())},
        "gene_nn_cosine_sample1000": {"median": float(np.median(nn)),
                                      "q90": float(np.quantile(nn, .9)),
                                      "max": float(nn.max())},
        "note": "per-gene mean of mean_hidden, L2-normalised, KMeans k=200 seed 42; "
                "embedding-similarity proxy, not curated families/paralogues"}
    # chromosome holdout from existing OOF
    repo_oof = np.load(REPO / "results/oof_phase2.npz")
    key = "C_combined + LightGBM|chromosome_holdout"
    p_chr = repo_oof[key]
    repo_metrics = json.load(open(REPO / "results/metrics_phase2.json"))
    m_chr = metrics(y, p_chr)
    assert abs(m_chr["auroc"] - repo_metrics["C_combined + LightGBM"]
               ["chromosome_holdout"]["auroc"]) < 5e-4, "chromosome OOF mismatch"
    np.savez_compressed(RESULTS / "a4_oof_chromosome_holdout_existing.npz", prob=p_chr)
    results["chromosome_holdout_existing"] = {**m_chr,
        "chromosome_folds": repo_metrics["chromosome_folds"],
        "note": "existing repo OOF reused (train_phase2.py), verified vs metrics_phase2.json"}
    # reference rows
    p_r1 = np.load(RESULTS / "a1_oof_repeat1.npz")["prob"]
    results["gene_disjoint_reference_repeat1"] = metrics(y, p_r1)
    a1f = RESULTS / "a1_repeated_cv.json"
    if a1f.exists():
        a1 = json.load(open(a1f))
        results["gene_disjoint_reference_mean"] = {
            k: v["mean"] for k, v in a1["summary_mean_sd"].items()}
    save_json({"method": __doc__, "results": results}, "a4_harder_splits.json")
    pd.DataFrame([{"split": k, **{kk: vv for kk, vv in v.items()
                                  if isinstance(vv, (int, float))}}
                  for k, v in results.items()]).to_csv(
        RESULTS / "a4_harder_splits.csv", index=False)
    append_log("\n### A4 Harder splits (combined LightGBM, AUROC/AUPRC/MCC/Brier)\n"
               + "\n".join(f"- {k}: {v['auroc']:.4f}/{v['auprc']:.4f}/"
                           f"{v['mcc_at_0.5']:.4f}/{v['brier']:.4f}"
                           for k, v in results.items())
               + "\n- Codon-disjoint = position-disjoint grouping (documented in script); "
                 "homology = ESM-fingerprint KMeans k=200 proxy, not curated families.\n"
                 "- Files: scripts/a4_harder_splits.py, results/blockA/a4_*")

if __name__ == "__main__":
    main()
