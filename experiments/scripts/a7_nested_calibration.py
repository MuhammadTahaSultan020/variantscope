"""A7: Nested gene-disjoint calibration evaluation.

Purpose: an independent estimate of calibration performance in which no
variant or gene used to fit a calibrator is used to evaluate it, and no
outer-test gene influences model training or calibrator fitting in any way.

Protocol (fixed seeds, documented here and in the output JSON):
- Data: combined features (AA 56 + ESM2-8M delta/mean/logodds 641 = 697),
  66,133 WT-validated ClinVar missense variants, 7,422 genes, loaded via
  common.load_all. LightGBM hyper-parameters via common.make_lgbm.
- Outer loop: 5 gene-disjoint folds from common.balanced_group_folds with
  seed OUTER_SEED = 1 (same partition seed as A1 repeat 1). Each variant
  appears in exactly one outer test fold, so pooled outer predictions form
  a complete out-of-fold set with no recurrence across folds.
- Inner loop: for outer fold f, the outer-train genes only are split into
  5 gene-disjoint inner folds with balanced_group_folds seed 1000 + f.
  One LightGBM is trained per inner fold (model seed 7000 + 10*f + inner),
  giving inner out-of-fold raw probabilities for every outer-train variant.
  Platt scaling (logistic regression on the logit of the raw probability,
  C = 1e6, as in A5) and isotonic regression (out_of_bounds = clip, as in
  A5) are fitted on those inner OOF probabilities against outer-train
  labels. Outer-test genes are absent from all of this.
- Outer model: one LightGBM (model seed 7100 + f) trained on all
  outer-train variants, raw probabilities predicted on the outer test
  fold, then the inner-fitted Platt and isotonic calibrators applied.
- Metrics per outer fold and pooled, for uncalibrated / Platt / isotonic:
  ECE with 10 equal-width bins (same definition as A5), Brier score,
  calibration slope and intercept (logistic regression of y on logit(p)),
  AUROC, AUPRC, MCC at 0.5 (plus the rest of common.metrics).
- Uncertainty: gene-cluster bootstrap on the pooled outer predictions.
  Genes (7,422 clusters) are resampled with replacement, all variants of a
  sampled gene enter with that gene multiplicity as weight, 2000
  replicates, seed 20261229. Percentile 95 percent intervals are reported
  for ECE and Brier per method and for the ECE difference Platt minus
  uncalibrated (also Brier differences, as a secondary readout).

Checkpointing: results/blockA/a7_outer{fold}.npz per outer fold stores the
outer fold assignment, train/test indices, inner fold assignment, raw
inner OOF probabilities, raw and calibrated outer-test probabilities and
the fitted Platt coefficients. A rerun reuses a checkpoint only if the
stored outer fold assignment matches the freshly computed one exactly.

Known approximation, stated plainly: inner OOF probabilities come from
models trained on about 64 percent of the data, while the outer model is
trained on about 80 percent. The calibrator is therefore fitted to the
score distribution of slightly smaller training sets than the model it
calibrates. This is the standard nested cross-validation approximation
and, if anything, makes the calibration estimate mildly pessimistic
rather than optimistic.

Outputs: results/blockA/a7_nested_calibration.json,
results/blockA/a7_nested_calibration_per_fold.csv,
results/blockA/a7_pooled_outer_predictions.npz.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from common import RESULTS, balanced_group_folds, load_all, make_lgbm, metrics, save_json

OUTER_SEED = 1
N_OUTER = 5
N_INNER = 5
BOOT_REPS = 2000
BOOT_SEED = 20261229
METHODS = ("uncalibrated", "platt", "isotonic")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece10(y, p, bins=10):
    """ECE with equal-width bins, identical definition to A5."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = len(y)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            out += m.sum() / total * abs(p[m].mean() - y[m].mean())
    return float(out)


def slope_intercept(y, p):
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def cal_metrics(y, p):
    m = metrics(y, p)
    m["ece10"] = ece10(y, p)
    m["cal_slope"], m["cal_intercept"] = slope_intercept(y, p)
    return m


def run_outer_fold(f, X, y, genes, outer_fold_id):
    """Train inner models + calibrators + outer model for one outer fold,
    or resume from its checkpoint. Returns a dict of arrays."""
    cache = RESULTS / f"a7_outer{f}.npz"
    test_idx = np.where(outer_fold_id == f)[0]
    train_idx = np.where(outer_fold_id != f)[0]
    if cache.exists():
        d = np.load(cache)
        if (np.array_equal(d["outer_fold_id"], outer_fold_id)
                and np.array_equal(d["test_idx"], test_idx)
                and np.array_equal(d["train_idx"], train_idx)):
            print(f"outer fold {f}: resumed from checkpoint", flush=True)
            return {k: d[k] for k in d.files}
        print(f"outer fold {f}: checkpoint mismatch, recomputing", flush=True)

    assert not set(genes[train_idx]) & set(genes[test_idx]), "outer gene leak"
    inner_fold_id, _, _ = balanced_group_folds(
        genes[train_idx], y[train_idx], N_INNER, seed=1000 + f)
    inner_oof_raw = np.full(len(train_idx), np.nan)
    for j in range(N_INNER):
        itr = train_idx[inner_fold_id != j]
        ite_local = np.where(inner_fold_id == j)[0]
        ite = train_idx[ite_local]
        assert not set(genes[itr]) & set(genes[ite]), "inner gene leak"
        t0 = time.time()
        model = make_lgbm(7000 + 10 * f + j)
        model.fit(X[itr], y[itr])
        inner_oof_raw[ite_local] = model.predict_proba(X[ite])[:, 1]
        print(f"outer {f} inner {j}: n_train={len(itr)} n_test={len(ite)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    assert not np.isnan(inner_oof_raw).any()

    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(logit(inner_oof_raw).reshape(-1, 1), y[train_idx])
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(inner_oof_raw, y[train_idx])

    t0 = time.time()
    outer_model = make_lgbm(7100 + f)
    outer_model.fit(X[train_idx], y[train_idx])
    raw_test = outer_model.predict_proba(X[test_idx])[:, 1]
    print(f"outer {f} outer model: n_train={len(train_idx)} "
          f"n_test={len(test_idx)} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "outer_fold_id": outer_fold_id,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "inner_fold_id_train": inner_fold_id,
        "inner_oof_raw": inner_oof_raw,
        "outer_raw_test": raw_test,
        "outer_platt_test": platt.predict_proba(
            logit(raw_test).reshape(-1, 1))[:, 1],
        "outer_isotonic_test": iso.predict(raw_test),
        "platt_coef": np.array([platt.coef_[0][0]]),
        "platt_intercept": np.array([platt.intercept_[0]]),
        "outer_fold": np.array([f]),
    }
    np.savez_compressed(cache, **out)
    print(f"outer fold {f}: checkpoint written {cache.name}", flush=True)
    return out


def gene_cluster_bootstrap(y, genes, preds, reps=BOOT_REPS, seed=BOOT_SEED):
    """Resample genes with replacement; variants inherit gene multiplicity
    as weight. ECE and Brier per method via per-gene sufficient statistics
    (per method, per ECE bin: count, sum of y, sum of p; plus per-gene
    Brier sums), so each replicate is a matrix product."""
    uniq, inv = np.unique(genes, return_inverse=True)
    n_genes = len(uniq)
    bins = 10
    edges = np.linspace(0, 1, bins + 1)
    # stats[g, method, bin, 0:3] = count, sum y, sum p ; brier_sums[g, method]
    stats = np.zeros((n_genes, len(METHODS), bins, 3))
    brier_sums = np.zeros((n_genes, len(METHODS)))
    gene_n = np.bincount(inv).astype(np.float64)
    for mi, name in enumerate(METHODS):
        p = preds[name]
        bidx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        flat = inv * bins + bidx
        stats[:, mi, :, 0] = np.bincount(
            flat, minlength=n_genes * bins).reshape(n_genes, bins)
        stats[:, mi, :, 1] = np.bincount(
            flat, weights=y, minlength=n_genes * bins).reshape(n_genes, bins)
        stats[:, mi, :, 2] = np.bincount(
            flat, weights=p, minlength=n_genes * bins).reshape(n_genes, bins)
        brier_sums[:, mi] = np.bincount(inv, weights=(y - p) ** 2,
                                        minlength=n_genes)
    stats_flat = stats.reshape(n_genes, -1)

    rng = np.random.default_rng(seed)
    ece_boot = np.empty((reps, len(METHODS)))
    brier_boot = np.empty((reps, len(METHODS)))
    for r in range(reps):
        counts = np.bincount(rng.integers(0, n_genes, n_genes),
                             minlength=n_genes).astype(np.float64)
        agg = (counts @ stats_flat).reshape(len(METHODS), bins, 3)
        total = counts @ gene_n
        bin_n, bin_y, bin_p = agg[:, :, 0], agg[:, :, 1], agg[:, :, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.where(bin_n > 0,
                           np.abs(bin_p / np.maximum(bin_n, 1)
                                  - bin_y / np.maximum(bin_n, 1)), 0.0)
        ece_boot[r] = (bin_n / total * gap).sum(axis=1)
        brier_boot[r] = (counts @ brier_sums) / total
    return ece_boot, brier_boot, n_genes


def ci(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
            "ci95_lo": float(lo), "ci95_hi": float(hi)}


def main():
    t_start = time.time()
    df, y, Xd, zs, emb = load_all(sets=("combined",))
    X = Xd["combined"]
    genes = df["gene"].to_numpy()
    assert len(y) == 66133 and len(np.unique(genes)) == 7422, (len(y), len(np.unique(genes)))
    print(f"loaded n={len(y)} genes={len(np.unique(genes))} "
          f"features={X.shape[1]} prevalence={y.mean():.4f}", flush=True)

    outer_fold_id, uniq_genes, gene_fold = balanced_group_folds(
        genes, y, N_OUTER, seed=OUTER_SEED)
    for f in range(N_OUTER):
        te = outer_fold_id == f
        print(f"outer fold {f}: n_test={te.sum()} genes_test="
              f"{len(np.unique(genes[te]))} prevalence_test={y[te].mean():.4f}",
              flush=True)

    per_fold_rows = []
    pooled_preds = {name: np.full(len(y), np.nan) for name in METHODS}
    fold_info = []
    for f in range(N_OUTER):
        res = run_outer_fold(f, X, y, genes, outer_fold_id)
        te = res["test_idx"]
        fold_preds = {"uncalibrated": res["outer_raw_test"],
                      "platt": res["outer_platt_test"],
                      "isotonic": res["outer_isotonic_test"]}
        for name, p in fold_preds.items():
            pooled_preds[name][te] = p
            m = cal_metrics(y[te], p)
            m.update(outer_fold=f, method=name,
                     n_test_genes=int(len(np.unique(genes[te]))),
                     n_train=int(len(res["train_idx"])),
                     n_train_genes=int(len(np.unique(genes[res["train_idx"]]))))
            per_fold_rows.append(m)
        fold_info.append({
            "outer_fold": f,
            "n_test": int(len(te)),
            "n_test_genes": int(len(np.unique(genes[te]))),
            "n_train": int(len(res["train_idx"])),
            "n_train_genes": int(len(np.unique(genes[res["train_idx"]]))),
            "test_prevalence": float(y[te].mean()),
            "inner_seed": 1000 + f,
            "platt_coef_on_logit": float(res["platt_coef"][0]),
            "platt_intercept": float(res["platt_intercept"][0]),
            "inner_oof_ece10_raw": ece10(y[res["train_idx"]], res["inner_oof_raw"]),
        })
        print(f"outer fold {f} done: " + ", ".join(
            f"{r['method']} ECE {r['ece10']:.4f} Brier {r['brier']:.4f}"
            for r in per_fold_rows[-3:]), flush=True)

    for name in METHODS:
        assert not np.isnan(pooled_preds[name]).any(), name
    np.savez_compressed(
        RESULTS / "a7_pooled_outer_predictions.npz",
        y=y, gene=genes, outer_fold_id=outer_fold_id,
        uncalibrated=pooled_preds["uncalibrated"],
        platt=pooled_preds["platt"],
        isotonic=pooled_preds["isotonic"])

    pf = pd.DataFrame(per_fold_rows)
    pf.to_csv(RESULTS / "a7_nested_calibration_per_fold.csv", index=False)

    pooled = {}
    for name in METHODS:
        m = cal_metrics(y, pooled_preds[name])
        sub = pf[pf.method == name]
        m["per_fold_mean_sd"] = {
            k: {"mean": float(sub[k].mean()), "sd": float(sub[k].std(ddof=1))}
            for k in ["ece10", "brier", "cal_slope", "cal_intercept",
                      "auroc", "auprc", "mcc_at_0.5"]}
        pooled[name] = m

    t0 = time.time()
    ece_boot, brier_boot, n_genes = gene_cluster_bootstrap(y, genes, pooled_preds)
    boot = {"reps": BOOT_REPS, "seed": BOOT_SEED, "n_gene_clusters": int(n_genes),
            "unit": "gene (all variants of a resampled gene enter with its multiplicity)",
            "interval": "percentile 95 percent",
            "runtime_s": time.time() - t0}
    for mi, name in enumerate(METHODS):
        boot[name] = {"ece10": ci(ece_boot[:, mi]),
                      "brier": ci(brier_boot[:, mi])}
    iu, ip, ii = (METHODS.index(n) for n in ("uncalibrated", "platt", "isotonic"))
    boot["ece10_diff_platt_minus_uncalibrated"] = ci(ece_boot[:, ip] - ece_boot[:, iu])
    boot["ece10_diff_isotonic_minus_uncalibrated"] = ci(ece_boot[:, ii] - ece_boot[:, iu])
    boot["brier_diff_platt_minus_uncalibrated"] = ci(brier_boot[:, ip] - brier_boot[:, iu])
    boot["brier_diff_isotonic_minus_uncalibrated"] = ci(brier_boot[:, ii] - brier_boot[:, iu])
    print("bootstrap done", json.dumps(
        {k: boot[k] for k in boot if "diff" in k}, indent=1), flush=True)

    a5_path = RESULTS / "a5_calibration.json"
    a5 = json.loads(a5_path.read_text())["pooled_summary"] if a5_path.exists() else None
    comparison = None
    if a5:
        comparison = {}
        for name in METHODS:
            comparison[name] = {
                "a5_pooled_ece10": a5[name]["ece10"],
                "a5_pooled_brier": a5[name]["brier"],
                "a5_per_seed_mean_ece10": a5[name]["per_seed_mean_sd"]["ece10"]["mean"],
                "a5_per_seed_sd_ece10": a5[name]["per_seed_mean_sd"]["ece10"]["sd"],
                "a5_per_seed_mean_brier": a5[name]["per_seed_mean_sd"]["brier"]["mean"],
                "a7_pooled_ece10": pooled[name]["ece10"],
                "a7_pooled_brier": pooled[name]["brier"],
                "a7_per_fold_mean_ece10": pooled[name]["per_fold_mean_sd"]["ece10"]["mean"],
                "a7_per_fold_sd_ece10": pooled[name]["per_fold_mean_sd"]["ece10"]["sd"],
                "a7_per_fold_mean_brier": pooled[name]["per_fold_mean_sd"]["brier"]["mean"],
            }

    runtime = time.time() - t_start
    result = {
        "method": __doc__,
        "protocol": {
            "outer_folds": N_OUTER, "outer_seed": OUTER_SEED,
            "outer_partition": "balanced_group_folds(genes, y, 5, seed=1), same seed as A1 repeat 1",
            "inner_folds": N_INNER,
            "inner_seed_rule": "balanced_group_folds on outer-train genes only, seed = 1000 + outer_fold",
            "inner_model_seed_rule": "7000 + 10*outer_fold + inner_fold",
            "outer_model_seed_rule": "7100 + outer_fold",
            "features": "combined AA 56 + ESM2-8M delta/mean/logodds 641 = 697",
            "lightgbm": "common.make_lgbm (n_estimators=500, lr=0.05, num_leaves=63, subsample=0.9 inactive without subsample_freq, colsample_bytree=0.25, class_weight=balanced, n_jobs=4)",
            "platt": "LogisticRegression(C=1e6) on logit of raw probability, fitted on inner OOF",
            "isotonic": "IsotonicRegression(out_of_bounds=clip), fitted on inner OOF",
            "ece": "10 equal-width bins, same definition as A5",
            "n_variants": int(len(y)), "n_genes": int(len(np.unique(genes))),
            "prevalence": float(y.mean()),
        },
        "reviewer_claim_check": {
            "a5": ("A5 fitted Platt and isotonic on the calibration partition "
                   "(20 percent of genes) and evaluated ECE on the disjoint "
                   "test partition (a different 20 percent of genes), over 5 "
                   "seeds. The A5 ECE was therefore not evaluated on the "
                   "observations used to fit the calibrator."),
            "export_demo": ("repo/src/export_demo.py is a deployment fit: the "
                            "final model is trained on all variants and Platt "
                            "is fitted on gene-disjoint OOF probabilities with "
                            "all labels. That is the correct way to build the "
                            "shipped calibrator, but scoring that calibrator "
                            "on the same OOF rows would not be an independent "
                            "calibration estimate. No such ECE claim is made "
                            "from export_demo."),
            "a7": ("This nested run is the independent estimate: calibrators "
                   "are fitted on inner OOF predictions inside outer-train "
                   "genes only and evaluated once on outer-test genes that "
                   "neither the outer model nor the calibrator has seen."),
        },
        "fold_info": fold_info,
        "per_fold": per_fold_rows,
        "pooled_outer_oof": pooled,
        "gene_cluster_bootstrap": boot,
        "comparison_to_a5": comparison,
        "caveats": [
            "Single outer partition (seed 1); per-fold spread across 5 folds is shown, but a repeated nested run would be needed to average over partitions.",
            "Inner OOF scores come from models trained on about 64 percent of variants, the outer model on about 80 percent, so the calibrator is fitted to a slightly different raw-score distribution than the one it calibrates. Standard nested approximation, mildly pessimistic if anything.",
            "Pooled ECE is computed on all 66,133 outer-test predictions at once and is typically lower than the per-fold mean ECE, because signed bin errors cancel across folds and bin counts are larger. The per-fold mean is the closer analogue of a single-split headline; the pooled value is the better estimate for the full population of genes. Both are reported.",
            "Bootstrap intervals resample genes conditional on the fitted models and calibrators. They capture gene-sampling uncertainty of the metrics, not refitting uncertainty.",
            "Prevalence is the ClinVar ascertained prevalence (about 0.39). Calibration at screening prevalences is a separate question, covered by the A5 prevalence-shift reweighting.",
        ],
        "runtime_s_this_invocation": runtime,
    }
    save_json(result, "a7_nested_calibration.json")
    print(f"total runtime this invocation: {runtime:.0f}s", flush=True)
    for name in METHODS:
        m = pooled[name]
        pfms = m["per_fold_mean_sd"]
        print(f"{name}: pooled ECE {m['ece10']:.4f} "
              f"[{boot[name]['ece10']['ci95_lo']:.4f}, {boot[name]['ece10']['ci95_hi']:.4f}] "
              f"Brier {m['brier']:.4f} "
              f"[{boot[name]['brier']['ci95_lo']:.4f}, {boot[name]['brier']['ci95_hi']:.4f}] "
              f"slope {m['cal_slope']:.3f} intercept {m['cal_intercept']:.3f} "
              f"AUROC {m['auroc']:.4f} | per-fold ECE {pfms['ece10']['mean']:.4f} "
              f"+/- {pfms['ece10']['sd']:.4f} Brier {pfms['brier']['mean']:.4f} "
              f"+/- {pfms['brier']['sd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
