#!/usr/bin/env python3
"""
EE451 GPU SpGEMM — presentation plots
  fig1_runtime_vs_size.pdf       Runtime vs real layer matrix size
  fig2_gflops_vs_sparsity.pdf    GFLOPS vs sparsity, per layer type
  fig3_heatmap_speedup.pdf       Speedup heatmap (cuSPARSE ms / naive ms)
  fig4_energy_efficiency.pdf     GFLOPS/W vs sparsity, per layer type

Run from gpu/:  python3 make_plots.py
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import scienceplots  # noqa

warnings.filterwarnings("ignore")
os.makedirs("plots", exist_ok=True)
plt.style.use(["science", "no-latex"])

matplotlib.rcParams.update({
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "lines.linewidth":   1.8,
    "lines.markersize":  5,
})

C_NAIVE = "#1565C0"
C_CSP   = "#E65100"
OVF_NOTE = "Missing cuSPARSE point = int32 overflow (nnz exceeds 32-bit index limit)"

# ── Load & parse ──────────────────────────────────────────────────────────────
timing = pd.read_csv("real_data_timing.csv")
perf   = pd.read_csv("power_efficiency.csv")

for df in (timing, perf):
    df["layer_key"] = df["label"].str.extract(r"^(.+?)_l\d+")
    df["sparsity"]  = df["label"].str.extract(r"_s(\d+)$").astype(int)
    df["kernel_ms"] = pd.to_numeric(df["kernel_ms"], errors="coerce")
    df["gflops"]    = pd.to_numeric(df["gflops"], errors="coerce")

perf["gflops_per_W"] = pd.to_numeric(perf["gflops_per_W"], errors="coerce")

# Average across layer indices (l0, l5, l11 …) per (layer_type, sparsity, kernel)
timing_avg = (timing
    .groupby(["layer_key", "sparsity", "kernel"])[["kernel_ms", "gflops"]]
    .mean()
    .reset_index())

# Layers ordered by ascending approximate matrix size (rows × cols of weight A)
# vit_qk  768×768=590K, gpt2_attn 768×2304=1.77M, vit_mlp 768×3072=2.36M,
# gpt2_mlp 768×3072=2.36M, tllm_qo 2048×2048=4.19M, tllm_dg 2048×5632=11.5M
LAYER_ORDER_SIZE = ["vit_qk", "gpt2_attn", "vit_mlp", "gpt2_mlp", "tllm_qo", "tllm_dg"]
LAYER_ORDER_2x3  = ["vit_qk", "vit_mlp", "gpt2_attn", "gpt2_mlp", "tllm_qo", "tllm_dg"]

LAYER_LABEL = {
    "vit_qk":    "ViT QK",
    "vit_mlp":   "ViT MLP",
    "gpt2_attn": "GPT-2 Attn",
    "gpt2_mlp":  "GPT-2 MLP",
    "tllm_qo":   "TinyLlama QO",
    "tllm_dg":   "TinyLlama DG",
}
# Short x-tick labels for fig1 with approximate size annotation
LAYER_SHORT_SIZE = {
    "vit_qk":    "ViT QK\n(0.6M)",
    "gpt2_attn": "GPT-2 Attn\n(1.8M)",
    "vit_mlp":   "ViT MLP\n(2.4M)",
    "gpt2_mlp":  "GPT-2 MLP\n(2.4M)",
    "tllm_qo":   "TLLM QO\n(4.2M)",
    "tllm_dg":   "TLLM DG\n(11.5M)",
}
SPARSITIES = [50, 70, 90]

# ════════════════════════════════════════════════════════════════════════════
# FIG 1 — Runtime vs Real Layer Matrix Size
#   3 subplots (50 / 70 / 90 % sparsity)
#   x-axis: layer types sorted by ascending matrix element count
#   y-axis: mean runtime across sampled layers (ms, log scale)
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")

for ax, sp in zip(axes, SPARSITIES):
    sub = timing_avg[timing_avg["sparsity"] == sp]
    x   = np.arange(len(LAYER_ORDER_SIZE))

    for kernel, color, ls, marker in [
        ("naive",    C_NAIVE, "-",  "o"),
        ("cusparse", C_CSP,   "--", "s"),
    ]:
        ms_vals = []
        for lkey in LAYER_ORDER_SIZE:
            row = sub[(sub["layer_key"] == lkey) & (sub["kernel"] == kernel)]
            ms_vals.append(float(row["kernel_ms"].iloc[0]) if not row.empty and not np.isnan(row["kernel_ms"].iloc[0]) else np.nan)

        arr   = np.array(ms_vals, dtype=float)
        valid = ~np.isnan(arr)
        if valid.any():
            ax.semilogy(x[valid], arr[valid], marker + ls, color=color,
                        label="Naive" if kernel == "naive" else "cuSPARSE")

    ax.set_title(f"Sparsity {sp}%")
    ax.set_xlabel("Layer  (approx. weight matrix elements)")
    ax.set_ylabel("Runtime (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_SHORT_SIZE[k] for k in LAYER_ORDER_SIZE],
                        fontsize=7.5)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle("Runtime vs. Real Transformer Layer Matrix Size — NVIDIA A40",
             fontsize=12, fontweight="bold")
fig.text(0.5, -0.03, OVF_NOTE, ha="center", fontsize=8, color="#555555",
         style="italic")
plt.savefig("plots/fig1_runtime_vs_size.pdf", bbox_inches="tight")
plt.savefig("plots/fig1_runtime_vs_size.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig1_runtime_vs_size.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — GFLOPS vs Sparsity
#   2×3 grid (one subplot per layer type), averaged across layer indices
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
axes = axes.flatten()

for ax, lkey in zip(axes, LAYER_ORDER_2x3):
    sub = timing_avg[timing_avg["layer_key"] == lkey]
    for kernel, color, ls, marker in [
        ("naive",    C_NAIVE, "-",  "o"),
        ("cusparse", C_CSP,   "--", "s"),
    ]:
        d = sub[(sub["kernel"] == kernel) & sub["gflops"].notna()].sort_values("sparsity")
        if not d.empty:
            ax.plot(d["sparsity"], d["gflops"], marker + ls, color=color,
                    label="Naive" if kernel == "naive" else "cuSPARSE")
    ax.set_title(LAYER_LABEL[lkey])
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("GFLOPS")
    ax.set_xticks(SPARSITIES)
    ax.legend()
    ax.grid(True, alpha=0.3)

fig.suptitle("Throughput vs. Sparsity — Averaged Across Sampled Layers",
             fontsize=12, fontweight="bold")
fig.text(0.5, -0.02, OVF_NOTE, ha="center", fontsize=8, color="#555555",
         style="italic")
plt.savefig("plots/fig2_gflops_vs_sparsity.pdf", bbox_inches="tight")
plt.savefig("plots/fig2_gflops_vs_sparsity.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig2_gflops_vs_sparsity.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — Speedup Heatmap
#   Value = cuSPARSE_ms / naive_ms  (>1 = naive wins, <1 = cuSPARSE wins)
#   Uses pcolormesh (filled polygons) — avoids imshow raster artefacts and
#   scienceplots grid-over-image washout.
#   Log2 scale, asymmetric norm: vmin=-1 .. 0 (tie) .. vmax=4
# ════════════════════════════════════════════════════════════════════════════
pivot = timing_avg.pivot_table(
    index="layer_key", columns=["sparsity", "kernel"], values="kernel_ms"
)
pivot.columns = ["_".join(map(str, c)) for c in pivot.columns]

speedup_dict = {}
for sp in SPARSITIES:
    cs_col, nv_col = f"{sp}_cusparse", f"{sp}_naive"
    if cs_col in pivot.columns and nv_col in pivot.columns:
        speedup_dict[sp] = pivot[cs_col] / pivot[nv_col]

speedup_df = pd.DataFrame(speedup_dict).reindex(LAYER_ORDER_2x3)
vals      = speedup_df.values.astype(float)
log2_vals = np.log2(vals)   # NaN stays NaN; 0 (tie) = log2(1)

nr, nc = len(LAYER_ORDER_2x3), len(SPARSITIES)
xe = np.arange(nc + 1, dtype=float) - 0.5   # cell edge coordinates
ye = np.arange(nr + 1, dtype=float) - 0.5

norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=4)
cmap = plt.cm.RdBu.copy()
cmap.set_bad(color="#BBBBBB")

fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")

# pcolormesh draws filled coloured quads — no raster interpolation artefacts
masked = np.ma.masked_invalid(log2_vals)
im = ax.pcolormesh(xe, ye, masked, cmap=cmap, norm=norm,
                   edgecolors="white", linewidth=1.5)

ax.set_ylim(nr - 0.5, -0.5)   # invert so row 0 is at top
ax.grid(False)                 # scienceplots enables grid by default; disable for heatmap

row_labels = [LAYER_LABEL[k] for k in LAYER_ORDER_2x3]
col_labels  = [f"{s}%" for s in SPARSITIES]
ax.set_xticks(np.arange(nc))
ax.set_xticklabels(col_labels)
ax.set_yticks(np.arange(nr))
ax.set_yticklabels(row_labels)
ax.set_xlabel("Sparsity")
ax.set_ylabel("Layer")

# Colorbar with human-readable speedup labels (not raw log2 values)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_ticks([-1, -0.5, 0, 1, 2, 3, 4])
cb.set_ticklabels(["0.5x", "0.7x", "1x\n(tie)", "2x", "4x", "8x", "16x"])
cb.set_label("cuSPARSE / Naive runtime\nBlue: naive faster   Red: cuSPARSE faster",
             fontsize=8)

# Cell annotations
for i in range(nr):
    for j in range(nc):
        v  = float(speedup_df.iloc[i, j])
        lv = float(log2_vals[i, j])
        if np.isnan(v):
            ax.text(j, i, "OVF", ha="center", va="center",
                    fontsize=9, color="#444444")
        else:
            normed = float(norm(lv))
            white_text = abs(normed - 0.5) > 0.25
            ax.text(j, i, f"{v:.1f}x", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if white_text else "black")

fig.suptitle("Speedup Heatmap: cuSPARSE / Naive Runtime\n"
             ">1x = Naive faster   <1x = cuSPARSE faster   Gray = int32 OVF",
             fontsize=11, fontweight="bold")
fig.text(0.5, -0.02, OVF_NOTE, ha="center", fontsize=8, color="#555555",
         style="italic")
plt.savefig("plots/fig3_heatmap_speedup.pdf", bbox_inches="tight")
plt.savefig("plots/fig3_heatmap_speedup.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig3_heatmap_speedup.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — Energy Efficiency (GFLOPS/W) vs Sparsity
#   2×3 grid, source: power_efficiency.csv (representative layers)
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
axes = axes.flatten()

for ax, lkey in zip(axes, LAYER_ORDER_2x3):
    sub = perf[perf["layer_key"] == lkey]
    for kernel, color, ls, marker in [
        ("naive",    C_NAIVE, "-",  "o"),
        ("cusparse", C_CSP,   "--", "s"),
    ]:
        d = sub[(sub["kernel"] == kernel) & sub["gflops_per_W"].notna()].sort_values("sparsity")
        if not d.empty:
            ax.plot(d["sparsity"], d["gflops_per_W"], marker + ls, color=color,
                    label="Naive" if kernel == "naive" else "cuSPARSE")
    ax.set_title(LAYER_LABEL[lkey])
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("GFLOPS/W")
    ax.set_xticks(SPARSITIES)
    ax.legend()
    ax.grid(True, alpha=0.3)

fig.suptitle("Energy Efficiency vs. Sparsity — Real Pruned Transformer Layers",
             fontsize=12, fontweight="bold")
fig.text(0.5, -0.02, OVF_NOTE, ha="center", fontsize=8, color="#555555",
         style="italic")
plt.savefig("plots/fig4_energy_efficiency.pdf", bbox_inches="tight")
plt.savefig("plots/fig4_energy_efficiency.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig4_energy_efficiency.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — Crossover Analysis: cuSPARSE vs. Naive on Synthetic N×N Matrices
#   2×2 grid (one subplot per sparsity level: 90 / 95 / 99 / 99.9%)
#   x-axis: matrix size N, y-axis: runtime (ms, log scale)
#   Vertical dotted line at first N where cuSPARSE beats naive
# ════════════════════════════════════════════════════════════════════════════
crossover = pd.read_csv("crossover_results.csv")
crossover["cusparse_ms"] = pd.to_numeric(crossover["cusparse_ms"], errors="coerce")
crossover["naive_ms"]    = pd.to_numeric(crossover["naive_ms"],    errors="coerce")

SPARSITIES_CO = [90.0, 95.0, 99.0, 99.9]
OOM_NOTE = "Missing cuSPARSE point = GPU OOM (scratch buffer exceeds 512 MB)"

fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
axes = axes.flatten()

for ax, sp in zip(axes, SPARSITIES_CO):
    sub = crossover[crossover["sparsity_pct"] == sp]

    d_naive = sub[sub["naive_ms"].notna()]
    ax.semilogy(d_naive["N"], d_naive["naive_ms"], "o-", color=C_NAIVE, label="Naive")

    d_csp = sub[sub["cusparse_ms"].notna()]
    if not d_csp.empty:
        ax.semilogy(d_csp["N"], d_csp["cusparse_ms"], "s--", color=C_CSP, label="cuSPARSE")

    merged = sub[sub["cusparse_ms"].notna() & sub["naive_ms"].notna()]
    co_rows = merged[merged["cusparse_ms"] < merged["naive_ms"]]
    if not co_rows.empty:
        co_N = int(co_rows["N"].iloc[0])
        ax.axvline(co_N, color="#888888", linestyle=":", linewidth=1.4,
                   label=f"Crossover N={co_N}")

    ax.set_title(f"Sparsity {sp}%")
    ax.set_xlabel("Matrix Size N (N×N)")
    ax.set_ylabel("Runtime (ms)")
    all_N = sorted(sub["N"].unique())
    ax.set_xticks(all_N[::2])
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle("Crossover Analysis: cuSPARSE vs. Naive — Synthetic N×N Square Matrices",
             fontsize=12, fontweight="bold")
fig.text(0.5, -0.02, OOM_NOTE, ha="center", fontsize=8, color="#555555", style="italic")
plt.savefig("plots/fig5_crossover_analysis.pdf", bbox_inches="tight")
plt.savefig("plots/fig5_crossover_analysis.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig5_crossover_analysis.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — Post-Pruning Perplexity Degradation (Wanda, WikiText-2)
#   1×2 grid: GPT-2 (left) and TinyLlama (right)
#   x-axis: sparsity %, y-axis: perplexity (log scale)
#   Dashed horizontal line at baseline (unpruned) perplexity
# ════════════════════════════════════════════════════════════════════════════
eval_df = pd.read_csv("pruned_eval.csv")

EVAL_MODELS = ["gpt2", "tinyllama"]
EVAL_LABELS = {"gpt2": "GPT-2", "tinyllama": "TinyLlama-1.1B-Chat"}

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")

for ax, model in zip(axes, EVAL_MODELS):
    sub = eval_df[eval_df["model"] == model].sort_values("sparsity")
    sp_pct = (sub["sparsity"] * 100).astype(int)
    baseline = float(sub["baseline_ppl"].iloc[0])

    ax.semilogy(sp_pct, sub["pruned_ppl"], "o-", color=C_NAIVE, label="Pruned PPL")
    ax.axhline(baseline, color=C_CSP, linestyle="--", linewidth=1.5,
               label=f"Baseline PPL ({baseline:.1f})")

    ax.set_title(EVAL_LABELS[model])
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("Perplexity (log scale)")
    ax.set_xticks(sp_pct.tolist())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

fig.suptitle("Post-Pruning Perplexity Degradation — Wanda on WikiText-2 Test Split",
             fontsize=12, fontweight="bold")
plt.savefig("plots/fig6_perplexity_degradation.pdf", bbox_inches="tight")
plt.savefig("plots/fig6_perplexity_degradation.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig6_perplexity_degradation.pdf")

print("\nAll 6 figures saved to gpu/plots/")
