"""Block B2 (light): zero-shot LLR aggregation from completed WT cache.
No embedding compute; safe to run while heavy DMS mutant embedding paused.
Spearman(zeroshot_llr, DMS_score) expected POSITIVE (higher LLR = mutant
more compatible; higher DMS_score = higher fitness)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from b_common import REPO, RESULTS, DATA, load_clinvar

CACHE = DATA / "dms_embed_cache"


def main():
    variants = pd.read_csv(RESULTS / "b_dms_human_variants.csv.gz")
    wt_keys = variants.drop_duplicates(["seq_sha1", "position"])[
        ["seq_sha1", "position"]].reset_index(drop=True)
    parts = []
    for start in range(0, len(wt_keys), 4096):
        parts.append(np.load(CACHE / f"dms_wt_{start:06d}.npz")["logits"])
    wt_logits = np.concatenate(parts)
    assert len(wt_logits) == len(wt_keys)
    vocab = (REPO / "models/esm2_8m_onnx/vocab.txt").read_text().splitlines()
    tok = {t: i for i, t in enumerate(vocab)}
    key_to_i = {(r.seq_sha1, int(r.position)): i for i, r in enumerate(wt_keys.itertuples())}
    wt_idx = np.array([key_to_i[(r.seq_sha1, int(r.position))]
                       for r in variants.itertuples()])
    logp = wt_logits[wt_idx].astype(np.float64)
    logp -= logp.max(axis=1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
    variants["zeroshot_llr"] = np.array([
        logp[i, tok[r.mut_aa]] - logp[i, tok[r.wt_aa]]
        for i, r in enumerate(variants.itertuples())], dtype=np.float32)
    clin, _ = load_clinvar()
    variants["gene_seen_in_clinvar_train"] = variants["gene"].isin(set(clin["gene"].astype(str)))
    variants.to_csv(RESULTS / "b_dms_zeroshot_scores.csv.gz", index=False)

    meta = pd.read_csv(RESULTS / "b_dms_assays.csv").set_index("assay_id")
    rows = []
    for assay, d in variants.groupby("assay_id"):
        non = d[~d["clinvar_overlap_gene"]]
        def rho(sub):
            return float(spearmanr(sub["zeroshot_llr"], sub["DMS_score"]).statistic) if len(sub) >= 20 else np.nan
        rows.append({"assay_id": assay, "gene": d["gene"].iloc[0],
                     "coarse_selection_type": meta.loc[assay, "coarse_selection_type"],
                     "map_type": d["map_type"].iloc[0],
                     "gene_seen_in_clinvar_train": bool(d["gene_seen_in_clinvar_train"].iloc[0]),
                     "n_variants": len(d), "n_overlap": int(d["clinvar_overlap_gene"].sum()),
                     "n_nonoverlap": len(non),
                     "rho_zeroshot_all": rho(d), "rho_zeroshot_nonoverlap": rho(non)})
    per = pd.DataFrame(rows)
    per.to_csv(RESULTS / "b_dms_zeroshot_per_assay.csv", index=False)

    def agg(sub, col="rho_zeroshot_nonoverlap"):
        v = sub[col].dropna()
        return {"n_assays": int(len(v)), "median_rho": float(v.median()),
                "mean_rho": float(v.mean()),
                "iqr_rho": [float(v.quantile(.25)), float(v.quantile(.75))],
                "min_rho": float(v.min()), "max_rho": float(v.max())}
    summary = {"n_assays": int(len(per)), "n_variants": int(len(variants)),
               "n_overlap": int(variants["clinvar_overlap_gene"].sum()),
               "sign": "rho(zeroshot_llr, DMS_score), positive expected",
               "all": agg(per, "rho_zeroshot_all"),
               "nonoverlap": agg(per),
               "nonoverlap_excl_unmapped": agg(per[per.map_type != "no_uniprot_entry"]),
               "by_gene_seen": {str(k): agg(g) for k, g in per.groupby("gene_seen_in_clinvar_train")},
               "by_coarse_type": {str(k): agg(g) for k, g in per.groupby("coarse_selection_type")}}
    with open(RESULTS / "b_dms_zeroshot_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(per.sort_values("rho_zeroshot_nonoverlap").head(8).to_string())
    print(per.sort_values("rho_zeroshot_nonoverlap").tail(8).to_string())


if __name__ == "__main__":
    main()
