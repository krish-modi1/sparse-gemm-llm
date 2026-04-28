#!/usr/bin/env python3
"""
EE451 GPU SpGEMM — presentation plots

Run from gpu/:  python3 make_plots.py
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import scienceplots  # noqa

warnings.filterwarnings("ignore")
os.makedirs("plots", exist_ok=True)
plt.style.use(["science", "no-latex"])

matplotlib.rcParams.update({
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.titleweight": "bold",
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
})

C_NAIVE  = "#1565C0"   # navy blue  — Warp-Row
C_CSP    = "#E65100"   # deep orange — cuSPARSE
C_DENSE  = "#2E7D32"   # dark green — Dense GEMM (no sparsity)
C_OVF    = "#CFD8DC"   # blue-grey  — int32 OVF / OOM placeholder

# All three kernels — used for runtime figure (fig1)
KERNELS = [
    ("warp_row",    C_NAIVE,  "Warp-Row"),
    ("cusparse", C_CSP,    "cuSPARSE"),
    ("dense",    C_DENSE,  "Dense GEMM"),
]
# Sparse-only — used for GFLOPS/energy figures (fig2, fig4) where dense FLOPs
# definition (2*M*K*N) is not comparable to nnz-based sparse FLOPs
KERNELS_SPARSE = [
    ("warp_row",    C_NAIVE, "Warp-Row"),
    ("cusparse", C_CSP,   "cuSPARSE"),
]
BAR_W = 0.25   # narrower to fit 3 bars per group


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def grouped_bars(ax, x, arrays, colors, labels, bar_w=BAR_W,
                 log_scale=False, ovf_label="OVF"):
    """Draw side-by-side bars. NaN entries show as gray hatched OVF placeholder."""
    n = len(arrays)
    offsets = [(i - (n - 1) / 2) * bar_w for i in range(n)]

    flat = np.concatenate([a[~np.isnan(a)] for a in arrays])
    if len(flat) > 0:
        ovf_h = (float(np.nanmin(flat)) * 0.6 if log_scale
                 else float(np.nanmax(flat)) * 0.08)
    else:
        ovf_h = 0.0

    for arr, color, label, offset in zip(arrays, colors, labels, offsets):
        valid = ~np.isnan(arr)
        if valid.any():
            ax.bar(x[valid] + offset, arr[valid], bar_w, color=color, label=label,
                   alpha=0.88, edgecolor="white", linewidth=0.4, zorder=3)
        if (~valid).any() and ovf_h > 0:
            txt_mult = 1.25 if log_scale else 1.12
            for xp in x[~valid]:
                ax.bar(xp + offset, ovf_h, bar_w, color=C_OVF, hatch="///",
                       edgecolor="#90A4AE", linewidth=0.6, zorder=3,
                       label="_nolegend_")
                ax.text(xp + offset, ovf_h * txt_mult, ovf_label,
                        ha="center", va="bottom", fontsize=6.5,
                        color="#546E7A", style="italic")

    return offsets


# ── Load & parse ──────────────────────────────────────────────────────────────
timing = pd.read_csv("real_data_timing.csv")
perf   = pd.read_csv("power_efficiency.csv")

for df in (timing, perf):
    df["layer_key"] = df["label"].str.extract(r"^(.+?)_l\d+")
    df["sparsity"]  = df["label"].str.extract(r"_s(\d+)$").astype(int)
    df["kernel_ms"] = pd.to_numeric(df["kernel_ms"], errors="coerce")
    df["gflops"]    = pd.to_numeric(df["gflops"], errors="coerce")

perf["gflops_per_W"] = pd.to_numeric(perf["gflops_per_W"], errors="coerce")

timing_avg = (timing
    .groupby(["layer_key", "sparsity", "kernel"])[["kernel_ms", "gflops"]]
    .mean()
    .reset_index())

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
#   3 subplots (50 / 70 / 90% sparsity), log-scale y
#   Missing cuSPARSE bars = int32 overflow → gray hatched placeholder
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")

for ax, sp in zip(axes, SPARSITIES):
    sub = timing_avg[timing_avg["sparsity"] == sp]
    x   = np.arange(len(LAYER_ORDER_SIZE))

    arrays = []
    for kernel, _, _ in KERNELS:
        vals = []
        for lkey in LAYER_ORDER_SIZE:
            row = sub[(sub["layer_key"] == lkey) & (sub["kernel"] == kernel)]
            vals.append(float(row["kernel_ms"].iloc[0])
                        if not row.empty and not np.isnan(row["kernel_ms"].iloc[0])
                        else np.nan)
        arrays.append(np.array(vals, dtype=float))

    grouped_bars(ax, x, arrays,
                 [k[1] for k in KERNELS], [k[2] for k in KERNELS],
                 log_scale=True)

    ax.set_yscale("log")
    ax.set_title(f"Sparsity {sp}%")
    ax.set_xlabel("Layer  (approx. weight matrix elements)")
    ax.set_ylabel("Runtime (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_SHORT_SIZE[k] for k in LAYER_ORDER_SIZE], fontsize=8,
                       rotation=20, ha="right")
    ax.yaxis.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    clean_ax(ax)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
           framealpha=0.9, bbox_to_anchor=(0.5, 1.04))
fig.suptitle("Runtime vs. Real Transformer Layer Matrix Size",
             fontsize=12, fontweight="bold", y=1.10)
fig.text(0.5, -0.03,
         "Gray hatched bar = cuSPARSE int32 overflow (intermediate nnz > 2.1B)  |  Dense GEMM: visits all M×K×N elements including zeros",
         ha="center", fontsize=8, color="#546E7A", style="italic")
plt.savefig("plots/fig1_runtime_vs_size.pdf", bbox_inches="tight")
plt.savefig("plots/fig1_runtime_vs_size.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig1_runtime_vs_size.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — GFLOPS vs Sparsity (sparse kernels only)
#   Dense GEMM excluded: its GFLOPS = 2*M*K*N (full FLOPs), not comparable
#   to nnz-based sparse FLOPs reported by warp_row/cuSPARSE.
#   2×3 grid (one subplot per layer type), averaged across layer indices
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
axes = axes.flatten()

for ax, lkey in zip(axes, LAYER_ORDER_2x3):
    sub = timing_avg[timing_avg["layer_key"] == lkey]
    x   = np.arange(len(SPARSITIES))

    arrays = []
    for kernel, _, _ in KERNELS_SPARSE:
        vals = []
        for sp in SPARSITIES:
            row = sub[(sub["kernel"] == kernel) & (sub["sparsity"] == sp)]
            vals.append(float(row["gflops"].iloc[0])
                        if not row.empty and not np.isnan(row["gflops"].iloc[0])
                        else np.nan)
        arrays.append(np.array(vals, dtype=float))

    grouped_bars(ax, x, arrays, [k[1] for k in KERNELS_SPARSE], [k[2] for k in KERNELS_SPARSE],
                 bar_w=0.35)

    ax.set_title(LAYER_LABEL[lkey])
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("GFLOPS")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}%" for s in SPARSITIES])
    ax.legend()
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    clean_ax(ax)

fig.suptitle("Throughput vs. Sparsity — Averaged Across Sampled Layers",
             fontsize=12, fontweight="bold")
fig.text(0.5, -0.02,
         "Gray hatched bar = cuSPARSE int32 overflow (intermediate nnz > 2.1B)  |  Dense GEMM excluded: GFLOPS = 2×M×K×N, not nnz-based",
         ha="center", fontsize=8, color="#546E7A", style="italic")
plt.savefig("plots/fig2_gflops_vs_sparsity.pdf", bbox_inches="tight")
plt.savefig("plots/fig2_gflops_vs_sparsity.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig2_gflops_vs_sparsity.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — Speedup Heatmap
#   Value = cuSPARSE_ms / warp_row_ms  (>1 = warp_row wins, <1 = cuSPARSE wins)
#   Log2 colour scale, asymmetric norm: vmin=-1 .. 0 (tie) .. vmax=4
# ════════════════════════════════════════════════════════════════════════════
pivot = timing_avg.pivot_table(
    index="layer_key", columns=["sparsity", "kernel"], values="kernel_ms"
)
pivot.columns = ["_".join(map(str, c)) for c in pivot.columns]

speedup_dict = {}
for sp in SPARSITIES:
    cs_col, nv_col = f"{sp}_cusparse", f"{sp}_warp_row"
    if cs_col in pivot.columns and nv_col in pivot.columns:
        speedup_dict[sp] = pivot[cs_col] / pivot[nv_col]

speedup_df = pd.DataFrame(speedup_dict).reindex(LAYER_ORDER_2x3)
vals      = speedup_df.values.astype(float)
log2_vals = np.log2(vals)

nr, nc = len(LAYER_ORDER_2x3), len(SPARSITIES)
xe = np.arange(nc + 1, dtype=float) - 0.5
ye = np.arange(nr + 1, dtype=float) - 0.5

norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=4)
cmap = plt.cm.RdBu.copy()
cmap.set_bad(color="#B0BEC5")

fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")

masked = np.ma.masked_invalid(log2_vals)
im = ax.pcolormesh(xe, ye, masked, cmap=cmap, norm=norm,
                   edgecolors="white", linewidth=1.5)

ax.set_ylim(nr - 0.5, -0.5)
ax.grid(False)

row_labels = [LAYER_LABEL[k] for k in LAYER_ORDER_2x3]
col_labels  = [f"{s}%" for s in SPARSITIES]
ax.set_xticks(np.arange(nc))
ax.set_xticklabels(col_labels)
ax.set_yticks(np.arange(nr))
ax.set_yticklabels(row_labels)
ax.set_xlabel("Sparsity")
ax.set_ylabel("Layer")

cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_ticks([-1, -0.5, 0, 1, 2, 3, 4])
cb.set_ticklabels(["0.5×", "0.7×", "1×\n(tie)", "2×", "4×", "8×", "16×"])
cb.set_label("cuSPARSE / Warp-Row runtime\nBlue: warp_row faster   Red: cuSPARSE faster",
             fontsize=8)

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
            ax.text(j, i, f"{v:.1f}×", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if white_text else "black")

fig.suptitle("Speedup Heatmap: cuSPARSE / Warp-Row Runtime\n"
             ">1× = Warp-Row faster   <1× = cuSPARSE faster   Gray = int32 OVF",
             fontsize=11, fontweight="bold")
plt.savefig("plots/fig3_heatmap_speedup.pdf", bbox_inches="tight")
plt.savefig("plots/fig3_heatmap_speedup.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig3_heatmap_speedup.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — Energy Efficiency (GFLOPS/W) vs Sparsity (all 3 kernels, log scale)
#   Log scale required: dense GFLOPS/W (~37–45) is ~100× higher than sparse kernels.
#   2×3 grid, source: power_efficiency.csv
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
axes = axes.flatten()

for ax, lkey in zip(axes, LAYER_ORDER_2x3):
    sub = perf[perf["layer_key"] == lkey]
    x   = np.arange(len(SPARSITIES))

    arrays = []
    for kernel, _, _ in KERNELS:
        vals = []
        for sp in SPARSITIES:
            row = sub[(sub["kernel"] == kernel) & (sub["sparsity"] == sp)]
            vals.append(float(row["gflops_per_W"].iloc[0])
                        if not row.empty and not np.isnan(row["gflops_per_W"].iloc[0])
                        else np.nan)
        arrays.append(np.array(vals, dtype=float))

    grouped_bars(ax, x, arrays, [k[1] for k in KERNELS], [k[2] for k in KERNELS],
                 bar_w=BAR_W, log_scale=True)

    ax.set_yscale("log")
    ax.set_title(LAYER_LABEL[lkey])
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("GFLOPS/W (log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}%" for s in SPARSITIES])
    ax.yaxis.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    clean_ax(ax)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
           framealpha=0.9, bbox_to_anchor=(0.5, 1.04))
fig.suptitle("Energy Efficiency vs. Sparsity — Real Pruned Transformer Layers",
             fontsize=12, fontweight="bold", y=1.10)
fig.text(0.5, -0.02,
         "Gray hatched bar = cuSPARSE int32 overflow (intermediate nnz > 2.1B)  |  Dense GFLOPS/W uses 2×M×K×N FLOPs; sparse uses 2×nnz-based FLOPs",
         ha="center", fontsize=8, color="#546E7A", style="italic")
plt.savefig("plots/fig4_energy_efficiency.pdf", bbox_inches="tight")
plt.savefig("plots/fig4_energy_efficiency.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig4_energy_efficiency.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — Crossover Analysis: cuSPARSE vs. Naive on Synthetic N×N Matrices
#   2×2 grid (one subplot per sparsity: 90 / 95 / 99 / 99.9%)
#   Grouped bar chart, log-scale y, crossover annotated with dotted axvline
#   Missing cuSPARSE bars = GPU OOM → gray hatched placeholder
# ════════════════════════════════════════════════════════════════════════════
crossover = pd.read_csv("crossover_results.csv")
crossover["cusparse_ms"] = pd.to_numeric(crossover["cusparse_ms"], errors="coerce")
crossover["warp_row_ms"]    = pd.to_numeric(crossover["warp_row_ms"],    errors="coerce")
crossover["dense_ms"]    = pd.to_numeric(crossover.get("dense_ms", pd.Series(dtype=float)),
                                          errors="coerce")

SPARSITIES_CO = [90.0, 95.0, 99.0, 99.9]

fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
axes = axes.flatten()

for ax, sp in zip(axes, SPARSITIES_CO):
    sub       = crossover[crossover["sparsity_pct"] == sp].sort_values("N")
    N_vals    = sub["N"].values
    x         = np.arange(len(N_vals))
    warp_row_arr = sub["warp_row_ms"].values.astype(float)
    csp_arr   = sub["cusparse_ms"].values.astype(float)
    dense_arr = sub["dense_ms"].values.astype(float) if "dense_ms" in sub.columns else np.full(len(N_vals), np.nan)

    grouped_bars(ax, x, [warp_row_arr, csp_arr, dense_arr],
                 [C_NAIVE, C_CSP, C_DENSE], ["Warp-Row", "cuSPARSE", "Dense GEMM"],
                 bar_w=0.28, log_scale=True, ovf_label="OOM")

    ax.set_yscale("log")

    # Annotation 1: first N where cuSPARSE beats warp_row (2-way crossover)
    valid_both = ~np.isnan(warp_row_arr) & ~np.isnan(csp_arr)
    co_mask    = valid_both & (csp_arr < warp_row_arr)
    if co_mask.any():
        co_idx = int(np.argmax(co_mask))
        ax.axvline(co_idx - 0.5, color=C_CSP, linestyle=":", linewidth=1.2, alpha=0.6, zorder=2)
        ax.text(co_idx - 0.5, 0.82, f"  cuSP>warp_row\n  N={N_vals[co_idx]}",
                ha="left", va="top", fontsize=7, color=C_CSP, style="italic",
                transform=ax.get_xaxis_transform())

    # Annotation 2: first N where warp_row beats dense (sparse pays off)
    valid_nd = ~np.isnan(warp_row_arr) & ~np.isnan(dense_arr)
    nd_mask  = valid_nd & (warp_row_arr < dense_arr)
    if nd_mask.any():
        nd_idx = int(np.argmax(nd_mask))
        ax.axvline(nd_idx - 0.5, color=C_NAIVE, linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
        ax.text(nd_idx - 0.5, 0.96, f"  warp_row<dense\n  N={N_vals[nd_idx]}",
                ha="left", va="top", fontsize=7, color=C_NAIVE, style="italic",
                transform=ax.get_xaxis_transform())

    ax.set_title(f"Sparsity {sp}%")
    ax.set_xlabel("Matrix Size N  (N×N)")
    ax.set_ylabel("Runtime (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in N_vals], rotation=40, ha="right", fontsize=7.5)
    ax.yaxis.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    clean_ax(ax)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
           framealpha=0.9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Crossover Analysis: cuSPARSE vs. Warp-Row vs. Dense — Synthetic N×N Square Matrices",
             fontsize=12, fontweight="bold", y=1.08)
fig.text(0.5, -0.02,
         "Gray hatched bar = cuSPARSE GPU OOM (scratch buffer > 512 MB)  |  Dashed navy line = first N where warp_row beats dense  |  Orange dotted = first N where cuSPARSE beats warp_row",
         ha="center", fontsize=8, color="#546E7A", style="italic")
plt.savefig("plots/fig5_crossover_analysis.pdf", bbox_inches="tight")
plt.savefig("plots/fig5_crossover_analysis.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig5_crossover_analysis.pdf")


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — Post-Pruning Perplexity Degradation (Wanda, WikiText-2)
#   1×2 grid: GPT-2 (left) and TinyLlama (right)
#   Bar per sparsity level showing pruned PPL (log scale)
#   Dashed line at unpruned baseline
# ════════════════════════════════════════════════════════════════════════════
eval_df = pd.read_csv("pruned_eval.csv")

EVAL_MODELS = ["gpt2", "tinyllama"]
EVAL_LABELS = {"gpt2": "GPT-2", "tinyllama": "TinyLlama-1.1B-Chat"}

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")

for ax, model in zip(axes, EVAL_MODELS):
    sub      = eval_df[eval_df["model"] == model].sort_values("sparsity")
    sp_pct   = (sub["sparsity"] * 100).astype(int).values
    ppl      = sub["pruned_ppl"].values.astype(float)
    baseline = float(sub["baseline_ppl"].iloc[0])
    x        = np.arange(len(sp_pct))

    ax.bar(x, ppl, BAR_W * 2.2, color=C_NAIVE, alpha=0.88,
           edgecolor="white", linewidth=0.4, label="Pruned PPL", zorder=3)
    ax.axhline(baseline, color=C_CSP, linestyle="--", linewidth=1.8, zorder=4,
               label=f"Baseline  ({baseline:.0f})")

    ax.set_yscale("log")
    ax.set_title(EVAL_LABELS[model])
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("Perplexity (log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}%" for s in sp_pct])
    ax.legend()
    ax.yaxis.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    clean_ax(ax)

fig.suptitle("Post-Pruning Perplexity Degradation — Wanda on WikiText-2 Test Split",
             fontsize=12, fontweight="bold")
plt.savefig("plots/fig6_perplexity_degradation.pdf", bbox_inches="tight")
plt.savefig("plots/fig6_perplexity_degradation.png", bbox_inches="tight", dpi=150)
plt.close()
print("fig6_perplexity_degradation.pdf")


print("\nAll 6 figures saved to gpu/plots/")
