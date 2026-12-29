"""Block B2: score human ProteinGym DMS variants.

- ESM2-8M ONNX (repo quantized model, +/-100 window, same as training).
- WT forward pass for every unique (sequence, position): zero-shot LLR
  for ALL 329,664 human single mutants.
- Mutant forward passes (delta embedding) for a capped sample:
  up to 500 non-ClinVar-overlapping variants per assay (seed 42)
  plus all ClinVar-overlapping variants. Combined LightGBM trained on
  all 66,133 ClinVar variants predicts pathogenicity probability.
- DMS_score higher = higher fitness, so Spearman(prob, DMS_score) is
  expected NEGATIVE; fitness-aligned rho = -Spearman is also reported.
DMS fitness != clinical pathogenicity: assays measure stability,
binding, activity, expression or growth in specific contexts; gain-of-
function pathogenic variants can score as fit.
Checkpointed embedding cache under paper/data/dms_embed_cache/.
"""
from __future__ import annotations
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
from b_common import REPO, RESULTS, DATA, load_clinvar, combined_X, make_lgbm

CAP = 500  # quality-first cap (parent revised: no time pressure); zero-shot uses all variants
SEED = 42
CACHE = DATA / "dms_embed_cache"


def main():
    import sys
    sys.path.insert(0, str(REPO / "src"))
    import esm_features
    import onnxruntime as ort
    esm_features.BATCH = 64

    variants = pd.read_csv(RESULTS / "b_dms_human_variants.csv.gz")
    ref = pd.read_csv(DATA / "proteingym/DMS_substitutions_reference.csv")
    human = ref[ref["taxon"] == "Human"]
    sequences = {}
    for _, a in human.iterrows():
        seq = str(a["target_seq"])
        sequences[hashlib.sha1(seq.encode()).hexdigest()[:12]] = seq
    assert set(variants["seq_sha1"]) <= set(sequences)

    vocab = (REPO / "models/esm2_8m_onnx/vocab.txt").read_text().splitlines()
    tok = {t: i for i, t in enumerate(vocab)}
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(REPO / "models/esm2_8m_onnx/model_quantized_hidden.onnx"),
        opts, providers=["CPUExecutionProvider"])

    # ---- WT tasks (all variants, zero-shot) ----
    wt_keys = variants.drop_duplicates(["seq_sha1", "position"])[
        ["seq_sha1", "position"]].reset_index(drop=True)
    wt_tasks = [{"accession": r.seq_sha1, "position": int(r.position),
                 "mut_aa": None} for r in wt_keys.itertuples()]
    print(f"WT tasks {len(wt_tasks)}", flush=True)
    t0 = time.time()
    wt_hidden, wt_mean, wt_logits = esm_features.run_chunked(
        wt_tasks, sequences, session, tok, CACHE, "dms_wt")
    print(f"WT done {time.time()-t0:.0f}s", flush=True)
    key_to_i = {(r.seq_sha1, int(r.position)): i for i, r in enumerate(wt_keys.itertuples())}
    wt_idx = np.array([key_to_i[(r.seq_sha1, int(r.position))]
                       for r in variants.itertuples()])
    logp = wt_logits[wt_idx].astype(np.float64)
    logp = logp - logp.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    variants["zeroshot_llr"] = np.array([
        logp[i, tok[r.mut_aa]] - logp[i, tok[r.wt_aa]]
        for i, r in enumerate(variants.itertuples())], dtype=np.float32)
    del logp
    # Validate WT-cache ordering against the completed zero-shot run.
    prev_path = RESULTS / "b_dms_zeroshot_scores.csv.gz"
    if prev_path.exists():
        prev = pd.read_csv(prev_path, usecols=["zeroshot_llr"])["zeroshot_llr"].to_numpy()
        assert len(prev) == len(variants)
        max_diff = float(np.nanmax(np.abs(prev - variants["zeroshot_llr"].to_numpy())))
        print(f"zero-shot LLR vs previous run: max|diff|={max_diff:.3g}", flush=True)
        assert max_diff < 1e-4, "WT cache / variant order mismatch vs zero-shot run"

    # ---- capped sample for combined model ----
    rng = np.random.default_rng(SEED)
    sampled = np.zeros(len(variants), bool)
    for assay, idx in variants.groupby("assay_id").groups.items():
        idx = np.array(sorted(idx))
        non = idx[~variants.loc[idx, "clinvar_overlap_gene"].to_numpy()]
        over = idx[variants.loc[idx, "clinvar_overlap_gene"].to_numpy()]
        perm = rng.permutation(non)  # nested: smaller caps are subsets
        chosen = perm[:CAP]
        sampled[chosen] = True
        sampled[over] = True  # all overlapping, for sensitivity
    variants["in_combined_sample"] = sampled
    samp = variants[sampled].reset_index(drop=True)
    print(f"combined sample rows {len(samp)} "
          f"(non-overlap {(~samp['clinvar_overlap_gene']).sum()}, "
          f"overlap {samp['clinvar_overlap_gene'].sum()})", flush=True)

    mut_keys = samp.drop_duplicates(["seq_sha1", "position", "mut_aa"])[
        ["seq_sha1", "position", "mut_aa"]].reset_index(drop=True)
    mut_tasks = [{"accession": r.seq_sha1, "position": int(r.position),
                  "mut_aa": r.mut_aa} for r in mut_keys.itertuples()]
    print(f"mutant tasks {len(mut_tasks)}", flush=True)
    t0 = time.time()
    mut_hidden, _, _ = esm_features.run_chunked(
        mut_tasks, sequences, session, tok, CACHE, f"dms_mut_cap{CAP}")
    print(f"mutant done {time.time()-t0:.0f}s", flush=True)
    mkey_to_i = {(r.seq_sha1, int(r.position), r.mut_aa): i
                 for i, r in enumerate(mut_keys.itertuples())}
    mut_idx = np.array([mkey_to_i[(r.seq_sha1, int(r.position), r.mut_aa)]
                        for r in samp.itertuples()])
    samp_wt_idx = np.array([key_to_i[(r.seq_sha1, int(r.position))]
                            for r in samp.itertuples()])

    # ---- train combined model on all ClinVar, predict sample ----
    clin, emb = load_clinvar()
    X_clin = combined_X(clin, emb)
    assert len(clin) == 66133, len(clin)
    print(f"training combined LightGBM on all ClinVar n={len(clin)} "
          f"X={X_clin.shape} prevalence={clin['label'].mean():.4f}", flush=True)
    t0 = time.time()
    model = make_lgbm()
    model.fit(X_clin, clin["label"].to_numpy())
    print(f"training done {time.time()-t0:.0f}s", flush=True)
    del X_clin
    model.booster_.save_model(str(RESULTS / "b_combined_lgbm_all_clinvar.txt"))
    model.booster_.save_model(str(RESULTS / "b_dms_combined_model_all_clinvar.txt"))

    from features import build_feature_matrix
    feat_df = pd.DataFrame({
        "wt_aa": samp["wt_aa"], "mut_aa": samp["mut_aa"],
        "position": samp["canonical_position"].fillna(samp["position"]).astype(int)})
    x1 = build_feature_matrix(feat_df).to_numpy(dtype=np.float32)
    delta = (mut_hidden[mut_idx].astype(np.float32)
             - wt_hidden[samp_wt_idx].astype(np.float32))
    x_esm = np.hstack([delta, wt_mean[samp_wt_idx].astype(np.float32),
                       samp["zeroshot_llr"].to_numpy(dtype=np.float32).reshape(-1, 1)])
    samp_prob = model.predict_proba(np.hstack([x1, x_esm]))[:, 1]
    assert np.isfinite(samp_prob).all() and ((samp_prob >= 0) & (samp_prob <= 1)).all()
    variants["combined_prob"] = np.nan
    variants.loc[sampled, "combined_prob"] = samp_prob

    clin_genes = set(clin["gene"].astype(str))
    variants["gene_seen_in_clinvar_train"] = variants["gene"].isin(clin_genes)
    variants.to_csv(RESULTS / "b_dms_variant_scores.csv.gz", index=False)
    # Sample-only combined scores (the rows actually scored by the combined model).
    variants[sampled].to_csv(RESULTS / "b_dms_combined_scores.csv.gz", index=False)

    # ---- per-assay Spearman ----
    # Primary: capped sample, ClinVar-overlap REMOVED, combined vs zero-shot
    # paired on the identical rows. Sensitivity: overlap included.
    # Fitness-aligned combined rho = -rho(combined_prob, DMS_score), so
    # combined and zero-shot are directly comparable (higher = fitter-ranked).
    assays_meta = pd.read_csv(RESULTS / "b_dms_assays.csv").set_index("assay_id")
    rows = []
    for assay, d in variants.groupby("assay_id"):
        def rho(sub, col):
            sub = sub.dropna(subset=[col])
            if len(sub) < 20 or sub[col].nunique() < 2:
                return np.nan, len(sub)
            return float(spearmanr(sub[col], sub["DMS_score"]).statistic), len(sub)
        non = d[~d["clinvar_overlap_gene"]]
        samp_non = non[non["in_combined_sample"]]
        samp_all = d[d["in_combined_sample"]]
        r = {"assay_id": assay, "gene": d["gene"].iloc[0],
             "selection_type": assays_meta.loc[assay, "selection_type"],
             "coarse_selection_type": assays_meta.loc[assay, "coarse_selection_type"],
             "map_type": d["map_type"].iloc[0],
             "gene_seen_in_clinvar_train": bool(d["gene_seen_in_clinvar_train"].iloc[0]),
             "n_variants": len(d), "n_overlap": int(d["clinvar_overlap_gene"].sum()),
             "n_sample_total": len(samp_all),
             "n_sample_overlap": int(samp_all["clinvar_overlap_gene"].sum())}
        r["rho_zeroshot_all"], _ = rho(d, "zeroshot_llr")
        r["rho_zeroshot_nonoverlap"], r["n_nonoverlap"] = rho(non, "zeroshot_llr")
        r["rho_combined_sample_nonoverlap"], r["n_sample_nonoverlap"] = rho(samp_non, "combined_prob")
        r["rho_combined_sample_incl_overlap"], _ = rho(samp_all, "combined_prob")
        r["rho_zeroshot_same_sample_nonoverlap"], _ = rho(samp_non, "zeroshot_llr")
        r["rho_zeroshot_same_sample_incl_overlap"], _ = rho(samp_all, "zeroshot_llr")
        r["rho_combined_fitness_aligned_nonoverlap"] = -r["rho_combined_sample_nonoverlap"]
        r["rho_combined_fitness_aligned_incl_overlap"] = -r["rho_combined_sample_incl_overlap"]
        r["paired_delta_nonoverlap"] = (r["rho_combined_fitness_aligned_nonoverlap"]
                                        - r["rho_zeroshot_same_sample_nonoverlap"])
        r["paired_delta_incl_overlap"] = (r["rho_combined_fitness_aligned_incl_overlap"]
                                          - r["rho_zeroshot_same_sample_incl_overlap"])
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(RESULTS / "b_dms_per_assay_spearman.csv", index=False)
    per.to_csv(RESULTS / "b_dms_combined_per_assay.csv", index=False)

    def agg(sub, col):
        v = sub[col].dropna()
        if len(v) == 0:
            return {"n_assays": 0}
        return {"n_assays": int(len(v)), "median_rho": float(v.median()),
                "mean_rho": float(v.mean()),
                "iqr_rho": [float(v.quantile(.25)), float(v.quantile(.75))],
                "min_rho": float(v.min()), "max_rho": float(v.max())}

    def paired(sub, delta_col="paired_delta_nonoverlap",
               comb_col="rho_combined_fitness_aligned_nonoverlap",
               zs_col="rho_zeroshot_same_sample_nonoverlap",
               n_col="n_sample_nonoverlap"):
        d = sub.dropna(subset=[delta_col, comb_col, zs_col])
        out = {"n_assays": int(len(d)),
               "n_variants": int(d[n_col].sum()) if n_col in d else None,
               "combined_fitness_aligned": agg(d, comb_col),
               "zeroshot_same_sample": agg(d, zs_col),
               "paired_delta_combined_minus_zeroshot": agg(d, delta_col),
               "n_assays_combined_gt_zeroshot": int((d[delta_col] > 0).sum()),
               "frac_assays_combined_gt_zeroshot": float((d[delta_col] > 0).mean()) if len(d) else None}
        if len(d) >= 8 and (d[delta_col] != 0).any():
            w = wilcoxon(d[comb_col], d[zs_col])
            out["wilcoxon_signed_rank"] = {"statistic": float(w.statistic),
                                           "p_value_two_sided": float(w.pvalue)}
            k = int((d[delta_col] > 0).sum()); n = int((d[delta_col] != 0).sum())
            out["sign_test"] = {"k_combined_gt": k, "n_nonzero": n,
                                "p_value_two_sided": float(binomtest(k, n, 0.5).pvalue)}
            # Assay-level bootstrap (resample assays) for median CIs.
            rngb = np.random.default_rng(SEED)
            comb = d[comb_col].to_numpy(); zs = d[zs_col].to_numpy(); dl = d[delta_col].to_numpy()
            idx = rngb.integers(0, len(d), size=(10000, len(d)))
            for name, arr in [("combined", comb), ("zeroshot", zs), ("delta", dl)]:
                meds = np.median(arr[idx], axis=1)
                out[f"bootstrap_median_{name}_ci95"] = [
                    float(np.quantile(meds, .025)), float(np.quantile(meds, .975))]
        return out

    summary = {
        "cap_per_assay_nonoverlap": CAP, "seed": SEED,
        "model": "combined LightGBM (repo train_phase2 settings) trained on all 66,133 ClinVar variants",
        "n_clinvar_train": int(len(clin)),
        "n_human_assays": int(per.shape[0]),
        "n_variants_total": int(len(variants)),
        "n_overlap_total": int(variants["clinvar_overlap_gene"].sum()),
        "n_combined_sample": int(sampled.sum()),
        "n_combined_sample_nonoverlap": int((sampled & ~variants["clinvar_overlap_gene"].to_numpy()).sum()),
        "n_combined_sample_overlap": int((sampled & variants["clinvar_overlap_gene"].to_numpy()).sum()),
        "n_mutant_embedding_tasks": int(len(mut_tasks)),
        "sign_convention": ("DMS_score higher=fitness. rho(combined_prob, DMS) expected "
                            "negative; fitness-aligned combined rho = -that, directly "
                            "comparable to rho(zeroshot_llr, DMS) (positive expected)."),
        "primary_paired_nonoverlap_identical_sample": paired(per),
        "sensitivity_paired_incl_overlap_identical_sample": paired(
            per, "paired_delta_incl_overlap",
            "rho_combined_fitness_aligned_incl_overlap",
            "rho_zeroshot_same_sample_incl_overlap", "n_sample_total"),
        "combined_sample_nonoverlap_raw_sign": agg(per, "rho_combined_sample_nonoverlap"),
        "combined_sample_incl_overlap_raw_sign": agg(per, "rho_combined_sample_incl_overlap"),
        "zeroshot_all": agg(per, "rho_zeroshot_all"),
        "zeroshot_nonoverlap_all_variants": agg(per, "rho_zeroshot_nonoverlap"),
        "zeroshot_same_sample_nonoverlap": agg(per, "rho_zeroshot_same_sample_nonoverlap"),
        "by_coarse_type_paired_nonoverlap": {
            str(k): paired(g) for k, g in per.groupby("coarse_selection_type")},
        "by_gene_seen_paired_nonoverlap": {
            str(k): paired(g) for k, g in per.groupby("gene_seen_in_clinvar_train")},
        "by_coarse_type_combined_raw_sign": {
            str(k): agg(g, "rho_combined_sample_nonoverlap")
            for k, g in per.groupby("coarse_selection_type")},
        "by_coarse_type_zeroshot_nonoverlap_all_variants": {
            str(k): agg(g, "rho_zeroshot_nonoverlap")
            for k, g in per.groupby("coarse_selection_type")},
        "paired_excl_unmapped_assays": paired(per[per["map_type"] != "no_uniprot_entry"]),
        "caveats": [
            "DMS fitness != clinical pathogenicity (stability/binding/activity/expression/growth contexts; gain-of-function can look fit, loss-of-function can look fit under some selections e.g. TP53).",
            "Combined model trained on all ClinVar incl. these genes (except gene-unseen subset); overlapping variants removed in primary analysis, included only as sensitivity (those rows were in training, so sensitivity is optimistic).",
            "Gene-seen assays: model has seen other ClinVar variants in the same gene; gene-unseen subset is the cleaner transport check.",
            "Fragment/domain assays: ESM window context is the assay target_seq, not full-length protein; position feature uses canonical_position where mapped.",
            "2 TAPBPR assays unmapped to reviewed UniProt: overlap unknown, treated as non-overlap; sensitivity excluding them reported.",
            f"Combined-model Spearman on capped sample (<= {CAP}/assay non-overlap, seed {SEED}, + all overlap); paired zero-shot on identical capped rows; full-variant zero-shot also reported.",
            "Per-assay Spearman distribution is the result; do not pool assays into a single correlation (different scales/contexts, capped sampling)."],
    }
    for fname in ["b_dms_summary.json", "b_dms_combined_summary.json"]:
        with open(RESULTS / fname, "w") as fh:
            json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(per.sort_values("rho_combined_fitness_aligned_nonoverlap").head(10).to_string())
    print(per.sort_values("rho_combined_fitness_aligned_nonoverlap").tail(10).to_string())


if __name__ == "__main__":
    main()
