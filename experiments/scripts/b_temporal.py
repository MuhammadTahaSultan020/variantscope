"""Block B1: temporal validation.

True prospective test: current ClinVar variant_summary downloaded
2026-12-27 is byte-identical (sha256) to the frozen snapshot, so there are
zero new allele_ids. That is recorded, not worked around.

Proxy (within-snapshot): split the 66,133 WT-validated variants by the
frozen file's LastEvaluated date. LIMITATION: labels/review status are the
snapshot-current values, not the values at LastEvaluated; a variant last
evaluated in 2024 may have existed (possibly with another label) earlier,
and train variants may have been reclassified after the train cutoff.
This is a date-stratified transport check, NOT a true prospective test.
"""
from __future__ import annotations
import gzip, hashlib, json
import numpy as np
import pandas as pd
from b_common import PAPER, REPO, RESULTS, DATA, load_clinvar, combined_X, make_lgbm, full_metrics

FROZEN = REPO / "data/raw/variant_summary.txt.gz"
CURRENT = DATA / "clinvar_current/variant_summary.txt.gz"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_dates(allele_ids):
    """LastEvaluated + VCF alleles for mapped alleles, GRCh38 rows only."""
    want = set(int(a) for a in allele_ids)
    cols = ["#AlleleID", "Assembly", "LastEvaluated", "PositionVCF",
            "ReferenceAlleleVCF", "AlternateAlleleVCF", "VariationID",
            "NumberSubmitters", "Chromosome"]
    kept = []
    with gzip.open(FROZEN, "rt") as fh:
        for chunk in pd.read_csv(fh, sep="\t", usecols=cols, dtype=str,
                                 chunksize=300_000, low_memory=False):
            m = (chunk["Assembly"] == "GRCh38") & chunk["#AlleleID"].astype(int).isin(want)
            if m.any():
                kept.append(chunk[m])
    out = pd.concat(kept, ignore_index=True)
    out = out.rename(columns={"#AlleleID": "allele_id"})
    out["allele_id"] = out["allele_id"].astype(int)
    dup = out[out.duplicated("allele_id", keep=False)].sort_values("allele_id")
    print(f"extracted {len(out)} GRCh38 rows for {out['allele_id'].nunique()} alleles; "
          f"{dup['allele_id'].nunique()} alleles have >1 row")
    if len(dup):
        print(dup.head(10).to_string())
        # Only dedupe if date + VCF alleles agree within allele.
        nun = dup.groupby("allele_id")[["LastEvaluated", "PositionVCF",
                                        "ReferenceAlleleVCF",
                                        "AlternateAlleleVCF"]].nunique()
        print("dup alleles with inconsistent date/VCF:",
              int((nun > 1).any(axis=1).sum()))
        dup.to_csv(RESULTS / "b_temporal_duplicate_allele_rows.csv.gz", index=False)
    out = out.drop_duplicates("allele_id", keep="first")
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df, emb = load_clinvar()
    y = df["label"].to_numpy()
    genes = df["gene"].astype(str).to_numpy()

    prov = {
        "frozen_path": str(FROZEN), "frozen_size_bytes": FROZEN.stat().st_size,
        "frozen_sha256": sha256(FROZEN),
        "frozen_release_last_modified_readme": "2026-12-21",
        "current_url": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz",
        "current_downloaded_utc": "2026-12-27T11:56Z",
        "current_path": str(CURRENT), "current_size_bytes": CURRENT.stat().st_size,
        "current_sha256": sha256(CURRENT),
    }
    prov["identical_to_frozen"] = prov["frozen_sha256"] == prov["current_sha256"]
    prov["new_allele_ids_meeting_filters"] = 0 if prov["identical_to_frozen"] else None
    prov["true_temporal_test"] = ("not possible: downloaded current file is byte-identical "
                                  "to frozen snapshot; 0 new variants" if prov["identical_to_frozen"]
                                  else "files differ - parse required")
    print(json.dumps(prov, indent=2))

    dates = extract_dates(df["allele_id"])
    df = df.merge(dates, on="allele_id", how="left", validate="one_to_one")
    assert len(df) == 66133
    df["last_evaluated"] = pd.to_datetime(df["LastEvaluated"], errors="coerce")
    print("LastEvaluated raw examples:", df["LastEvaluated"].value_counts().head(5).to_dict())
    print("missing/unparseable dates:", int(df["last_evaluated"].isna().sum()))
    print(df["last_evaluated"].dt.year.value_counts().sort_index().to_string())
    df[["allele_id", "gene", "label", "LastEvaluated", "last_evaluated",
        "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF",
        "VariationID", "NumberSubmitters"]].to_csv(
        RESULTS / "b_temporal_dates_vcf_alleles.csv.gz", index=False)

    X = combined_X(df, emb)
    print("X", X.shape)
    results = {"provenance": prov,
               "date_field": "LastEvaluated (variant_summary has no DateLastEvaluated column)",
               "n_missing_date": int(df["last_evaluated"].isna().sum()),
               "date_min": str(df["last_evaluated"].min()),
               "date_max": str(df["last_evaluated"].max()),
               "year_counts": {str(k): int(v) for k, v in
                               df["last_evaluated"].dt.year.value_counts().sort_index().items()},
               "limitation": ("Proxy only: labels/review status are snapshot-current, not "
                              "as-of LastEvaluated; reclassification leakage possible both "
                              "ways. Not a prospective test."),
               "splits": {}}
    split_rows = []
    pred_frames = []

    # (name, train_end, test_start) ; gap year(s) excluded from both.
    configs = [("primary_train_le2021_test_ge2023", "2021-12-31", "2023-01-01"),
               ("sensitivity_train_le2020_test_ge2022", "2020-12-31", "2022-01-01"),
               ("sensitivity_train_le2022_test_ge2024", "2022-12-31", "2024-01-01")]
    for name, tr_end, te_start in configs:
        train = (df["last_evaluated"] <= tr_end).to_numpy()
        test = (df["last_evaluated"] >= te_start).to_numpy()
        gap = ~(train | test)
        model = make_lgbm()
        model.fit(X[train], y[train])
        p_test = model.predict_proba(X[test])[:, 1]
        train_genes = set(genes[train])
        unseen = np.array([g not in train_genes for g in genes[test]])
        entry = {
            "train_end": tr_end, "test_start": te_start,
            "n_train": int(train.sum()), "n_train_pos": int(y[train].sum()),
            "train_prevalence": float(y[train].mean()),
            "n_train_genes": int(len(train_genes)),
            "n_gap_excluded": int(gap.sum()),
            "test_all": full_metrics(y[test], p_test),
            "test_unseen_gene": full_metrics(y[test][unseen], p_test[unseen]),
            "test_seen_gene": full_metrics(y[test][~unseen], p_test[~unseen]),
            "n_test_genes": int(len(set(genes[test]))),
            "n_test_unseen_genes": int(len(set(genes[test][unseen]))),
        }
        # zero-shot LLR on same test sets (no training) for reference
        zs = -emb["wt_log_odds"].astype(float)[test]
        from sklearn.metrics import roc_auc_score, average_precision_score
        entry["test_all_zeroshot_llr"] = {
            "auroc": float(roc_auc_score(y[test], zs)),
            "auprc": float(average_precision_score(y[test], zs))}
        entry["test_unseen_gene_zeroshot_llr"] = {
            "auroc": float(roc_auc_score(y[test][unseen], zs[unseen])),
            "auprc": float(average_precision_score(y[test][unseen], zs[unseen]))}
        results["splits"][name] = entry
        print(name, json.dumps({k: entry[k] for k in
              ["n_train", "train_prevalence", "n_gap_excluded"]}, indent=None))
        for k in ["test_all", "test_unseen_gene", "test_seen_gene"]:
            m = entry[k]
            print(f"  {k}: n={m['n']} prev={m['prevalence']:.3f} AUROC={m['auroc']:.4f} "
                  f"AUPRC={m['auprc']:.4f} MCC={m['mcc_at_0.5']:.4f} Brier={m['brier']:.4f} "
                  f"ECE={m['calibration']['ece_10_equal_width']:.4f} "
                  f"slope={m['calibration']['calibration_slope']:.3f}")
        assign = np.where(train, "train", np.where(test, "test", "gap_excluded"))
        split_rows.append(pd.DataFrame({
            "split": name, "allele_id": df["allele_id"], "gene": genes,
            "label": y, "last_evaluated": df["last_evaluated"].dt.date,
            "assignment": assign,
            "test_gene_unseen_in_train": np.where(test, ~np.isin(genes, list(train_genes)), None)}))
        pred_frames.append(pd.DataFrame({
            "split": name, "allele_id": df.loc[test, "allele_id"].to_numpy(),
            "gene": genes[test], "label": y[test],
            "last_evaluated": df.loc[test, "last_evaluated"].dt.date.to_numpy(),
            "unseen_gene": unseen, "prob_combined_lgbm": p_test,
            "zeroshot_neg_wt_log_odds": zs}))

    pd.concat(split_rows).to_csv(RESULTS / "b_temporal_split_allele_ids.csv.gz", index=False)
    pd.concat(pred_frames).to_csv(RESULTS / "b_temporal_test_predictions.csv.gz", index=False)
    with open(RESULTS / "b_temporal_metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    # flat summary csv
    rows = []
    for name, e in results["splits"].items():
        for subset in ["test_all", "test_unseen_gene", "test_seen_gene"]:
            m = e[subset]
            rows.append({"split": name, "subset": subset, "n_train": e["n_train"],
                         "train_prevalence": e["train_prevalence"],
                         "n_gap": e["n_gap_excluded"], "n_test": m["n"],
                         "test_prevalence": m["prevalence"], "auroc": m["auroc"],
                         "auprc": m["auprc"], "mcc": m["mcc_at_0.5"],
                         "brier": m["brier"],
                         "sens_spec90": m["sens_at_spec90"]["sens"],
                         "sens_spec95": m["sens_at_spec95"]["sens"],
                         "ece": m["calibration"]["ece_10_equal_width"],
                         "cal_slope": m["calibration"]["calibration_slope"],
                         "cal_intercept": m["calibration"]["calibration_intercept"],
                         "mean_pred": m["calibration"]["mean_pred"]})
    pd.DataFrame(rows).to_csv(RESULTS / "b_temporal_metrics.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
