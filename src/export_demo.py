"""Export the shipped VariantScope demo model to ONNX.

Trains the final combined LightGBM (phase-1 + ESM2 features, identical
hyperparameters to src/train_phase2.py) on all 66,133 WT-validated
variants, fits Platt calibration on the gene-disjoint out-of-fold
probabilities from results/oof_phase2.npz, and exports the classifier
to ONNX for in-browser inference (ONNX Runtime Web) alongside the
quantized ESM2-8M model used to compute the embeddings.

Outputs (demo/):
  classifier.onnx      LightGBM head, float32 input [1, 697]
  calibration.json     Platt a/b + feature layout + example checks
Gene-disjoint metrics for this exact configuration are in
results/metrics_phase2.json ("C_combined + LightGBM": AUROC 0.896).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
DEMO = ROOT / "demo"
SEED = 42


def main() -> None:
    df = pd.read_csv(DATA / "variants_mapped.csv.gz")
    emb = np.load(DATA / "esm_embeddings.npz")
    assert (emb["allele_id"] == df["allele_id"].to_numpy()).all()
    y = df["label"].to_numpy()

    X_phase1 = build_feature_matrix(df)
    feature_names = list(X_phase1.columns)
    X = np.hstack([
        X_phase1.to_numpy(dtype=np.float32),
        emb["delta_hidden"].astype(np.float32),
        emb["mean_hidden"].astype(np.float32),
        emb["wt_log_odds"].reshape(-1, 1).astype(np.float32),
    ])
    print("X", X.shape, "phase1 features", feature_names)

    model = LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        subsample=0.9, colsample_bytree=0.25, class_weight="balanced",
        random_state=SEED, verbose=-1)
    model.fit(X, y)

    # Platt calibration on gene-disjoint OOF probabilities (honest:
    # calibration parameters never see the rows they calibrate in-fold).
    oof = np.load(ROOT / "results" / "oof_phase2.npz")
    p_oof = oof["C_combined + LightGBM|gene_disjoint"]
    eps = 1e-6
    logit = np.log(np.clip(p_oof, eps, 1 - eps) /
                   (1 - np.clip(p_oof, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, solver="lbfgs").fit(logit, y)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    print(f"Platt a={a:.4f} b={b:.4f}")

    DEMO.mkdir(exist_ok=True)
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    onnx_model = convert_lightgbm(
        model, initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
        target_opset=15, zipmap=False)
    out = DEMO / "classifier.onnx"
    with open(out, "wb") as fh:
        fh.write(onnx_model.SerializeToString())
    print("wrote", out, out.stat().st_size)

    # Verify ONNX vs LightGBM on a sample + curated examples.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    print("onnx inputs", [(i.name, i.shape) for i in sess.get_inputs()],
          "outputs", [(o.name, o.shape) for o in sess.get_outputs()])
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), 2000, replace=False)
    p_lgb = model.predict_proba(X[idx])[:, 1]
    outs = sess.run(None, {"input": X[idx]})
    p_onnx = outs[1][:, 1] if outs[1].ndim == 2 else outs[0]
    print("max |lgb-onnx| on 2000 rows:", float(np.abs(p_lgb - p_onnx).max()))

    def calibrated(p):
        p = np.clip(p, eps, 1 - eps)
        return 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))

    examples = []
    for gene, wt, pos, mut, note in [
            ("TP53", "R", 248, "Q", "known pathogenic"),
            ("TP53", "R", 273, "H", "known pathogenic"),
            ("KRAS", "G", 12, "D", "known pathogenic"),
            ("BRCA1", "C", 61, "G", "known pathogenic"),
            ("APC", "S", 79, "G", "known benign"),
            ("APC", "R", 99, "W", "known benign")]:
        r = df[(df.gene == gene) & (df.wt_aa == wt) &
               (df.position == pos) & (df.mut_aa == mut)]
        if len(r):
            i = r.index[0]
            raw = float(model.predict_proba(X[[i]])[:, 1][0])
            examples.append({
                "gene": gene, "change": f"{wt}{pos}{mut}",
                "label": int(df.loc[i, "label"]), "note": note,
                "raw_prob": round(raw, 4),
                "calibrated_prob": round(float(calibrated(raw)), 4)})
    print(json.dumps(examples, indent=2))

    meta = {
        "model": "LightGBM combined (phase-1 + ESM2-8M embeddings), "
                 "trained on all 66,133 WT-validated ClinVar variants",
        "gene_disjoint_metrics": {"auroc": 0.896, "auprc": 0.8496,
                                  "mcc_at_0.5": 0.6061},
        "platt_a": a, "platt_b": b,
        "n_features": int(X.shape[1]),
        "phase1_feature_names": feature_names,
        "examples": examples,
    }
    with open(DEMO / "calibration.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote", DEMO / "calibration.json")


if __name__ == "__main__":
    main()
