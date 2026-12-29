"""A5: Calibration transport. 5 seeds x gene-disjoint 60/20/20 train/cal/test
(balanced greedy gene assignment with proportions). Combined LightGBM trained
on train; Platt (logistic on logit of raw prob) and isotonic fitted on cal;
evaluated on test. Metrics per seed + pooled (test variants may recur across
seeds; pooled is descriptive): ECE (10 equal-width bins), Brier, calibration
slope/intercept (logistic y ~ logit(p)), AUROC/AUPRC/MCC. Reliability table
(pooled, equal-width bins). Prevalence shift: pooled test reweighted to 10%
and 1% prevalence -> weighted Brier/ECE and PPV at thresholds 0.5/0.8/0.9.
Abstention: pooled test (Platt + uncalibrated) and A1 repeat-1 OOF, abstain
inside probability bands, coverage vs accuracy/AUROC on retained.
Resumable per seed (raw cal/test probs cached)."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from common import *

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def ece(y, p, w=None, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    w = np.ones(len(y)) if w is None else w
    total = w.sum(); out = 0.0; rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            rows.append({"bin": b, "lo": edges[b], "hi": edges[b+1], "n": 0,
                         "mean_pred": np.nan, "observed": np.nan}); continue
        mp = np.average(p[m], weights=w[m]); ob = np.average(y[m], weights=w[m])
        out += w[m].sum() / total * abs(mp - ob)
        rows.append({"bin": b, "lo": edges[b], "hi": edges[b+1], "n": int(m.sum()),
                     "mean_pred": float(mp), "observed": float(ob)})
    return float(out), rows

def slope_intercept(y, p):
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])

def cal_metrics(y, p):
    m = metrics(y, p); m["ece10"], _ = ece(y, p)
    m["cal_slope"], m["cal_intercept"] = slope_intercept(y, p)
    return m

def main():
    df, y, X, zs, emb = load_all(sets=('combined',))
    genes = df["gene"].to_numpy()
    per_seed, pooled = [], {"uncalibrated": [], "platt": [], "isotonic": []}
    pooled_y = []
    for seed in [1, 2, 3, 4, 5]:
        cache = RESULTS / f"a5_seed{seed}.npz"
        part, _, _ = balanced_group_folds(genes, y, 3, seed=100 + seed,
                                          proportions=[0.6, 0.2, 0.2])
        if cache.exists():
            d = np.load(cache); part = d["part"]
            raw_cal, raw_test = d["raw_cal"], d["raw_test"]
            print(f"seed {seed} cache", flush=True)
        else:
            tr, cal, te = part == 0, part == 1, part == 2
            model = make_lgbm(6000 + seed)
            model.fit(X["combined"][tr], y[tr])
            raw_cal = model.predict_proba(X["combined"][cal])[:, 1]
            raw_test = model.predict_proba(X["combined"][te])[:, 1]
            np.savez_compressed(cache, part=part, raw_cal=raw_cal, raw_test=raw_test)
            print(f"seed {seed} trained: train/cal/test genes "
                  f"{len(np.unique(genes[tr]))}/{len(np.unique(genes[cal]))}/"
                  f"{len(np.unique(genes[te]))}", flush=True)
        cal_mask, te_mask = part == 1, part == 2
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        platt.fit(logit(raw_cal).reshape(-1, 1), y[cal_mask])
        p_platt = platt.predict_proba(logit(raw_test).reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_cal, y[cal_mask]); p_iso = iso.predict(raw_test)
        for name, p in [("uncalibrated", raw_test), ("platt", p_platt),
                        ("isotonic", p_iso)]:
            m = cal_metrics(y[te_mask], p); m.update(seed=seed, method=name)
            per_seed.append(m); pooled[name].append(p)
        pooled_y.append(y[te_mask])
        print(f"seed {seed}", {r["method"]: (round(r["ece10"], 4), round(r["brier"], 4))
                               for r in per_seed[-3:]}, flush=True)
    y_pool = np.concatenate(pooled_y)
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    np.savez_compressed(RESULTS / "a5_pooled_test.npz", y=y_pool, **pooled)
    ps = pd.DataFrame(per_seed); ps.to_csv(RESULTS / "a5_calibration_per_seed.csv", index=False)
    summary = {}
    for name, p in pooled.items():
        m = cal_metrics(y_pool, p)
        sub = ps[ps.method == name]
        m["per_seed_mean_sd"] = {k: {"mean": float(sub[k].mean()),
                                     "sd": float(sub[k].std(ddof=1))}
                                 for k in ["ece10", "brier", "cal_slope",
                                           "cal_intercept", "auroc", "auprc"]}
        summary[name] = m
    # reliability tables pooled
    rel_rows = []
    for name, p in pooled.items():
        _, rows = ece(y_pool, p)
        rel_rows += [{**r, "method": name} for r in rows]
    pd.DataFrame(rel_rows).to_csv(RESULTS / "a5_reliability.csv", index=False)
    # prevalence shift (reweight pooled test)
    shift_rows = []
    pi = y_pool.mean()
    for target in [pi, 0.10, 0.01]:
        w = np.where(y_pool == 1, target / pi, (1 - target) / (1 - pi))
        for name, p in pooled.items():
            e, _ = ece(y_pool, p, w=w)
            row = {"target_prevalence": float(target), "method": name,
                   "weighted_brier": float(np.average((y_pool - p) ** 2, weights=w)),
                   "weighted_ece10": e}
            for thr in [0.5, 0.8, 0.9]:
                sel = p >= thr
                row[f"ppv_at_{thr}"] = float(np.average(y_pool[sel], weights=w[sel])) \
                    if sel.sum() else np.nan
                row[f"frac_flagged_at_{thr}"] = float(np.average(sel, weights=w))
            shift_rows.append(row)
    pd.DataFrame(shift_rows).to_csv(RESULTS / "a5_prevalence_shift.csv", index=False)
    # abstention
    abst_rows = []
    sources = {"calibration_test_pooled_platt": (y_pool, pooled["platt"]),
               "calibration_test_pooled_uncalibrated": (y_pool, pooled["uncalibrated"])}
    d1 = np.load(RESULTS / "a1_oof_repeat1.npz")
    sources["gene_disjoint_oof_repeat1_uncalibrated"] = (y, d1["prob"])
    for src, (yy, p) in sources.items():
        for lo, hi in [(0.5, 0.5), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]:
            keep = (p <= lo) | (p >= hi) if lo != hi else np.ones(len(yy), bool)
            m = metrics(yy[keep], p[keep])
            abst_rows.append({"source": src, "abstain_band": f"({lo},{hi})",
                              "coverage": float(keep.mean()), **m})
    pd.DataFrame(abst_rows).to_csv(RESULTS / "a5_abstention.csv", index=False)
    save_json({"method": __doc__, "pooled_summary": summary,
               "per_seed": per_seed, "prevalence_shift": shift_rows,
               "abstention": abst_rows}, "a5_calibration.json")
    append_log("\n### A5 Calibration (5 seeds, gene-disjoint 60/20/20; pooled test)\n"
               + "\n".join(f"- {n}: ECE {summary[n]['ece10']:.4f}, Brier "
                           f"{summary[n]['brier']:.4f}, slope {summary[n]['cal_slope']:.3f}, "
                           f"intercept {summary[n]['cal_intercept']:.3f}, AUROC "
                           f"{summary[n]['auroc']:.4f}" for n in pooled)
               + "\n- Prevalence-shift + abstention tables in results/blockA/a5_*.csv.\n"
                 "- Files: scripts/a5_calibration.py, results/blockA/a5_*")

if __name__ == "__main__":
    main()
