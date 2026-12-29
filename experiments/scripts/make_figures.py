"""Figures from result files. PNG+PDF in experiments/figures/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(name)

# Fig1 split sensitivity (combined + gene null)
splits = ["Random", "Position-\ndisjoint", "Gene-\ndisjoint", "Chromosome\nholdout", "Embedding-cluster-\ndisjoint", "Temporal proxy\n+ unseen gene"]
combined = [0.9463, 0.9411, 0.8956, 0.8926, 0.8760, 0.829]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(splits, combined, color="#0e7490")
ax.axhline(0.5, color="k", ls=":", lw=1)
for i, v in enumerate(combined):
    ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUROC (combined LightGBM)")
ax.set_title("Performance by split strictness (66,133 ClinVar missense variants)")
save(fig, "fig1_split_sensitivity")

# Fig2 baselines random vs gene-disjoint
b = pd.read_csv(RES / "blockA/a3_baselines.csv")
order = ["gene_null", "aa_lgbm", "combined_logreg", "esm_lgbm", "combined_lgbm"]
labels = {"gene_null": "Gene null", "aa_lgbm": "AA only", "combined_logreg": "Combined\nlogistic",
          "esm_lgbm": "Embeddings only", "combined_lgbm": "Combined\nLightGBM"}
x = np.arange(len(order)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 4.2))
for j, (split, col) in enumerate([("random", "#f59e0b"), ("gene_disjoint", "#0e7490")]):
    vals = [b[(b.model == m) & (b.split == split)].auroc.iloc[0] if ((b.model == m) & (b.split == split)).any() else np.nan for m in order]
    ax.bar(x + (j - 0.5) * w, vals, w, label=split.replace("_", " "), color=col)
ax.axhline(0.5, color="k", ls=":", lw=1)
ax.set_xticks(x, [labels[m] for m in order]); ax.set_ylim(0.4, 1.0)
ax.set_ylabel("AUROC"); ax.legend(); ax.set_title("Identical-split baselines: leakage gap by model")
save(fig, "fig2_baselines")

# Fig3 efficiency frontier (n=8000 identical rows)
sizes = [8, 35, 150, 650]; mb = [8.06, 34.75, 151.63, 656.79]
auroc = [0.8796, 0.8960, 0.9189, 0.9366]; zs = [0.6487, 0.7284, 0.8133, 0.8777]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(mb, auroc, "o-", color="#0e7490", label="Combined supervised")
ax.plot(mb, zs, "s--", color="#f59e0b", label="Zero-shot LLR")
for s, m, a in zip(sizes, mb, auroc):
    ax.annotate(f"{s}M", (m, a), textcoords="offset points", xytext=(0, 8), ha="center")
ax.set_xscale("log"); ax.set_xlabel("Quantized ONNX size (MB, log scale)")
ax.set_ylabel("Gene-disjoint AUROC (n=8,000)"); ax.legend()
ax.set_title("ESM2 scaling: accuracy vs deployable size")
save(fig, "fig3_efficiency_frontier")

# Fig4 calibration reliability
r = pd.read_csv(RES / "blockA/a5_reliability.csv")
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot([0, 1], [0, 1], "k:", lw=1, label="Perfect")
for method, col in [("uncalibrated", "#dc2626"), ("platt", "#0e7490"), ("isotonic", "#f59e0b")]:
    d = r[r.method == method]
    if len(d):
        ax.plot(d.mean_pred, d.observed, "o-", color=col, label=method)
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed pathogenic fraction")
ax.legend(); ax.set_title("Calibration, gene-disjoint test (pooled 5 seeds)")
save(fig, "fig4_calibration")

# Fig5 within-gene + DMS paired
wg = pd.read_csv(RES / "blockA/a2_within_gene.csv")
dms = pd.read_csv(RES / "b_dms_combined_per_assay.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
col = [c for c in wg.columns if "auroc" in c.lower()][0]
axes[0].hist(wg[col].dropna(), bins=30, color="#0e7490")
axes[0].axvline(0.5, color="k", ls=":")
axes[0].set_xlabel("Within-gene AUROC"); axes[0].set_ylabel("Genes")
axes[0].set_title("Within-gene AUROC (1,058 genes)")
axes[1].scatter(dms.rho_zeroshot_same_sample_nonoverlap,
                dms.rho_combined_fitness_aligned_nonoverlap, s=18, color="#0e7490", alpha=0.7)
lim = [-0.3, 0.8]; axes[1].plot(lim, lim, "k:", lw=1)
axes[1].set_xlabel("Zero-shot Spearman"); axes[1].set_ylabel("Combined Spearman (fitness-aligned)")
axes[1].set_title("DMS per-assay concordance (96 assays)")
save(fig, "fig5_within_gene_dms")
print("done")
