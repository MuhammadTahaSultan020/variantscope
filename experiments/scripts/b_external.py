"""Block B3: REVEL v1.3 + AlphaMissense hg38 vs VariantScope gene-disjoint OOF.

Genomic keys recovered from frozen ClinVar PositionVCF/ReferenceAlleleVCF/
AlternateAlleleVCF (ref/alt are 'na' in variants_mapped.csv.gz).
Common-intersection evaluation + each predictor on its own coverage.
CAVEAT (training exposure): REVEL was trained on disease/neutral sets
overlapping ClinVar-era variants; AlphaMissense was trained with
population-frequency + structural inputs and calibrated/evaluated on
ClinVar. Neither is an untouched test here, and VariantScope OOF is
gene-disjoint while external scores saw related genes/variants in
training/calibration. This is a reference comparison, not a fair race.
"""
from __future__ import annotations
import gzip, json, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from b_common import REPO, RESULTS, DATA, load_clinvar, full_metrics

AM = DATA / "alphamissense/AlphaMissense_hg38.tsv.gz"
REVEL_ZIP = DATA / "revel/revel-v1.3_all_chromosomes.zip"


def load_keys():
    df, emb = load_clinvar()
    dates = pd.read_csv(RESULTS / "b_temporal_dates_vcf_alleles.csv.gz")
    df = df.merge(dates[["allele_id", "PositionVCF", "ReferenceAlleleVCF",
                         "AlternateAlleleVCF", "LastEvaluated"]],
                  on="allele_id", how="left", validate="one_to_one")
    df["vcf_pos"] = pd.to_numeric(df["PositionVCF"], errors="coerce")
    print("vcf_pos missing", int(df["vcf_pos"].isna().sum()),
          "pos != Start", int((df["vcf_pos"] != df["pos_grch38"]).sum()))
    print("refVCF values", df["ReferenceAlleleVCF"].value_counts().head().to_dict())
    df["key"] = list(zip(df["chrom"].astype(str), df["vcf_pos"].astype("Int64").astype(str),
                         df["ReferenceAlleleVCF"].astype(str),
                         df["AlternateAlleleVCF"].astype(str)))
    oof = np.load(REPO / "results/oof_phase2.npz")
    df["variantscope_oof_gene_disjoint"] = oof["C_combined + LightGBM|gene_disjoint"]
    df["zeroshot_neg_llr"] = -emb["wt_log_odds"].astype(float)
    return df


def alphamissense_scores(keys):
    want = set(keys)
    hits = {}
    cols = ["CHROM", "POS", "REF", "ALT", "am_pathogenicity", "am_class",
            "uniprot_id", "protein_variant"]
    with gzip.open(AM, "rt") as fh:
        header = None
        for line in fh:
            if line.startswith("#CHROM"):
                header = line.lstrip("#").rstrip("\n").split("\t")
                break
        print("AM header", header)
        for chunk in pd.read_csv(fh, sep="\t", names=header, usecols=cols,
                                 dtype=str, chunksize=500_000):
            chunk["chrom"] = chunk["CHROM"].str.replace("^chr", "", regex=True)
            k = list(zip(chunk["chrom"], chunk["POS"], chunk["REF"], chunk["ALT"]))
            m = np.array([x in want for x in k])
            if m.any():
                sub = chunk[m].copy()
                sub["key"] = [x for x, keep in zip(k, m) if keep]
                for row in sub.itertuples():
                    hits[row.key] = (float(row.am_pathogenicity), row.am_class,
                                     row.uniprot_id, row.protein_variant)
    return hits


def revel_scores(df):
    """Prefer transcript row matching ClinVar wt/mut AA; else max score row.
    Returns dict key -> (score, n_rows, aa_match)."""
    want = {}
    for row in df.itertuples():
        want.setdefault(row.key, []).append((row.wt_aa, row.mut_aa))
    hits = {}
    with zipfile.ZipFile(REVEL_ZIP) as z:
        print("REVEL zip contents", z.namelist())
        name = [n for n in z.namelist() if "revel" in n.lower()][0]
        with z.open(name) as fh:
            first = fh.readline().decode().strip()
            print("REVEL header", first)
            fh.seek(0)
            cols = first.split(",")
            # expected: chr,hg19_pos,grch38_pos,ref,alt,ref_aa,alt_aa,REVEL,Ensembl_transcriptid
            for chunk in pd.read_csv(fh, usecols=cols, dtype=str, chunksize=500_000):
                chunk = chunk.rename(columns={cols[0]: "chr", cols[2]: "pos38",
                                              cols[3]: "ref", cols[4]: "alt",
                                              cols[5]: "ref_aa", cols[6]: "alt_aa",
                                              cols[7]: "REVEL"})
                chunk = chunk[chunk["pos38"].notna() & (chunk["pos38"] != ".")]
                k = list(zip(chunk["chr"].astype(str), chunk["pos38"].astype(str),
                             chunk["ref"], chunk["alt"]))
                m = np.array([x in want for x in k])
                if not m.any():
                    continue
                sub = chunk[m].copy()
                sub["key"] = [x for x, keep in zip(k, m) if keep]
                sub["REVEL"] = pd.to_numeric(sub["REVEL"], errors="coerce")
                for row in sub.itertuples():
                    aa_match = (row.ref_aa, row.alt_aa) in want[row.key]
                    cur = hits.get(row.key)
                    cand = (float(row.REVEL), aa_match)
                    if cur is None:
                        hits[row.key] = [cand[0], 1, cand[1]]
                    else:
                        cur[1] += 1
                        # prefer AA-matching row; among same class keep max
                        if (cand[1] and not cur[2]) or (cand[1] == cur[2] and cand[0] > cur[0]):
                            cur[0], cur[2] = cand[0], cand[1]
    return {k: tuple(v) for k, v in hits.items()}


def paired_bootstrap_auroc(y, scores: dict, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); n = len(y)
    boot = {k: [] for k in scores}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        for k, p in scores.items():
            boot[k].append(roc_auc_score(y[idx], np.asarray(p)[idx]))
    out = {}
    for k, v in boot.items():
        v = np.array(v)
        out[k] = {"auroc_ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]}
    keys = list(scores)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = np.array(boot[keys[i]]) - np.array(boot[keys[j]])
            out[f"{keys[i]}_minus_{keys[j]}"] = {
                "delta_auroc_mean": float(d.mean()),
                "delta_ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    return out


def main():
    df = load_keys()
    am = alphamissense_scores(df["key"])
    print(f"AlphaMissense matched keys {len(am)} / {df['key'].nunique()} unique keys")
    df["alphamissense"] = [am.get(k, (np.nan,))[0] for k in df["key"]]
    df["am_class"] = [am.get(k, (np.nan, None))[1] for k in df["key"]]
    rv = revel_scores(df)
    print(f"REVEL matched keys {len(rv)}")
    df["revel"] = [rv.get(k, (np.nan,))[0] for k in df["key"]]
    df["revel_n_rows"] = [rv.get(k, (np.nan, 0))[1] for k in df["key"]]
    df["revel_aa_match"] = [rv.get(k, (np.nan, 0, False))[2] for k in df["key"]]

    out_cols = ["allele_id", "gene", "chrom", "pos_grch38", "vcf_pos",
                "ReferenceAlleleVCF", "AlternateAlleleVCF", "wt_aa", "position",
                "mut_aa", "review_stars", "label", "variantscope_oof_gene_disjoint",
                "zeroshot_neg_llr", "alphamissense", "am_class", "revel",
                "revel_n_rows", "revel_aa_match"]
    df[out_cols].to_csv(RESULTS / "b_external_scores.csv.gz", index=False)

    y = df["label"].to_numpy()
    res = {"n_total": int(len(df)),
           "coverage": {
               "alphamissense": int(df["alphamissense"].notna().sum()),
               "revel": int(df["revel"].notna().sum()),
               "both": int((df["alphamissense"].notna() & df["revel"].notna()).sum()),
               "revel_aa_match_among_matched": int(df.loc[df["revel"].notna(), "revel_aa_match"].sum())},
           "sources": {
               "alphamissense": "Zenodo 10.5281/zenodo.10813168 v2 AlphaMissense_hg38.tsv.gz, "
                                "642,961,469 B, md5 9fd167735f16a1b87da6eb3e4c25fcb5 (matches record), "
                                "sha256 0516cfd71c0767ac8f9c469252d429000e94e02c008b6e3a46d4b4646fcd3475, "
                                "licence CC BY 4.0 per record (file header carries older CC BY-NC-SA notice)",
               "revel": "Zenodo 10.5281/zenodo.7072866 revel-v1.3_all_chromosomes.zip, licence ODbL "
                        "per record; authors state free for non-commercial use",
               "downloaded": "2026-12-27"},
           "caveat": ("Training-exposure: REVEL trained on disease/neutral variant sets overlapping "
                      "ClinVar-era data; AlphaMissense calibrated/evaluated on ClinVar. VariantScope "
                      "scores are gene-disjoint OOF; external scores are not gene-disjoint. Reference "
                      "comparison only - do not claim superiority/inferiority as a fair benchmark."),
           "evaluations": {}}
    score_cols = {"variantscope_oof": "variantscope_oof_gene_disjoint",
                  "alphamissense": "alphamissense", "revel": "revel",
                  "zeroshot_neg_llr": "zeroshot_neg_llr"}
    subsets = {
        "common_intersection_both_external": df["alphamissense"].notna() & df["revel"].notna(),
        "alphamissense_coverage": df["alphamissense"].notna(),
        "revel_coverage": df["revel"].notna(),
        "common_intersection_stars_ge3": (df["alphamissense"].notna() & df["revel"].notna()
                                          & (df["review_stars"] >= 3)),
        "all_66133": pd.Series(True, index=df.index),
    }
    for sname, mask in subsets.items():
        mask = mask.to_numpy()
        entry = {"n": int(mask.sum()), "prevalence": float(y[mask].mean())}
        for mname, col in score_cols.items():
            p = df[col].to_numpy()[mask]
            ok = ~np.isnan(p)
            if ok.sum() and len(np.unique(y[mask][ok])) == 2:
                fm = full_metrics(y[mask][ok], p[ok]) if mname != "zeroshot_neg_llr" else {
                    "n": int(ok.sum()),
                    "auroc": float(roc_auc_score(y[mask][ok], p[ok]))}
                entry[mname] = fm
        res["evaluations"][sname] = entry
        print(sname, entry["n"], {k: round(v["auroc"], 4) for k, v in entry.items()
                                  if isinstance(v, dict) and "auroc" in v})

    common = subsets["common_intersection_both_external"].to_numpy()
    res["paired_bootstrap_common"] = paired_bootstrap_auroc(
        y[common], {k: df[c].to_numpy()[common] for k, c in score_cols.items()
                    if k != "zeroshot_neg_llr"})

    # disagreement / error overlap at 0.5 on common intersection
    d = df[common].copy()
    for name, col in [("vs", "variantscope_oof_gene_disjoint"),
                      ("am", "alphamissense"), ("revel", "revel")]:
        d[f"{name}_pred"] = (d[col] >= 0.5).astype(int)
        d[f"{name}_correct"] = (d[f"{name}_pred"] == d["label"])
    dis = {}
    for a, b in [("vs", "am"), ("vs", "revel"), ("am", "revel")]:
        disagree = d[f"{a}_pred"] != d[f"{b}_pred"]
        dis[f"{a}_vs_{b}"] = {
            "n_disagree_at_0.5": int(disagree.sum()),
            "frac_disagree": float(disagree.mean()),
            "a_correct_when_disagree": int((disagree & d[f"{a}_correct"]).sum()),
            "b_correct_when_disagree": int((disagree & d[f"{b}_correct"]).sum()),
            "spearman_scores": float(spearmanr(d[{"vs": "variantscope_oof_gene_disjoint",
                                                  "am": "alphamissense",
                                                  "revel": "revel"}[a]],
                                               d[{"vs": "variantscope_oof_gene_disjoint",
                                                  "am": "alphamissense",
                                                  "revel": "revel"}[b]]).statistic)}
    dis["all_three_correct"] = int((d["vs_correct"] & d["am_correct"] & d["revel_correct"]).sum())
    dis["all_three_wrong"] = int((~d["vs_correct"] & ~d["am_correct"] & ~d["revel_correct"]).sum())
    dis["vs_wrong_both_external_correct"] = int((~d["vs_correct"] & d["am_correct"] & d["revel_correct"]).sum())
    dis["vs_correct_both_external_wrong"] = int((d["vs_correct"] & ~d["am_correct"] & ~d["revel_correct"]).sum())
    # error rate by label for each
    for name in ["vs", "am", "revel"]:
        dis[f"{name}_fn_rate_pos"] = float((~d.loc[d.label == 1, f"{name}_correct"]).mean())
        dis[f"{name}_fp_rate_neg"] = float((~d.loc[d.label == 0, f"{name}_correct"]).mean())
    res["disagreement_common_at_0.5"] = dis
    print(json.dumps(dis, indent=2))
    with open(RESULTS / "b_external_metrics.json", "w") as fh:
        json.dump(res, fh, indent=2)
    rows = []
    for sname, entry in res["evaluations"].items():
        for mname in score_cols:
            if mname in entry and "auprc" in entry[mname]:
                m = entry[mname]
                rows.append({"subset": sname, "model": mname, "n": m["n"],
                             "prevalence": m["prevalence"], "auroc": m["auroc"],
                             "auprc": m["auprc"], "mcc_at_0.5": m["mcc_at_0.5"],
                             "brier": m["brier"],
                             "sens_spec90": m["sens_at_spec90"]["sens"],
                             "sens_spec95": m["sens_at_spec95"]["sens"],
                             "ece": m["calibration"]["ece_10_equal_width"]})
    pd.DataFrame(rows).to_csv(RESULTS / "b_external_metrics.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
