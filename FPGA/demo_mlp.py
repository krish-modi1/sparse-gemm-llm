"""
5-layer MLP sparsity sweep: SIGMA vs. systolic array.

Models a forward pass through 5 dense linear layers with varying levels
of weight sparsity (unstructured, random). Activation sparsity is set
to a fixed moderate level to emulate post-ReLU inputs.

Each linear layer y = x @ W maps to a GEMM (M, K, N) where
    M = batch size
    K = input features
    N = output features
so MK is the activation matrix and KN is the weight matrix.

For each (layer, weight_sparsity) pair we run:
  - SIGMA (default config: 128 Flex-DPE-128, 128 BW, 500 MHz)
  - Systolic 128x128, 256x64, 512x32 (matching the paper's rectangular
    variants at equal 16384-PE budget)

Outputs
-------
  mlp_sparsity_sweep.csv   : one row per (layer, weight_sp, systolic_variant)
  console summary          : grouped by (layer, weight_sp), showing
                             SIGMA cycles, systolic cycles, speedup
"""

from __future__ import annotations
import os
import numpy as np

from config import SigmaConfig
from simulator import SigmaSimulator
from compare import (
    compare_gemm, write_csv, print_table, build_default_systolic_sims,
    ComparisonRow,
)


# ------------------------------------------------------------
# MLP specification
# ------------------------------------------------------------
# 5 linear layers. Shapes chosen to mirror Transformer/GNMT FFN proportions
# and to span both "well-aligned" and irregular K/N ratios.
BATCH_SIZE = 64
LAYER_DIMS = [
    # (in_features, out_features)
    (4096, 2048),
    (2048, 2048),
    (2048, 1024),
    (1024, 1024),
    (1024,  512),
]

# Weight sparsity levels to sweep (fraction of zeros in W).
WEIGHT_SPARSITIES = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9]

# Activation sparsity: fixed. ReLU typically produces ~50% zeros in practice.
ACT_SPARSITY = 0.5


def random_sparse(shape, sparsity: float, rng) -> np.ndarray:
    """Dense matrix with `sparsity` fraction of zeros, unstructured."""
    A = rng.standard_normal(shape).astype(np.float32)
    if sparsity > 0.0:
        mask = rng.random(shape) < sparsity
        A[mask] = 0.0
    return A


def main():
    rng = np.random.default_rng(42)

    sigma_cfg = SigmaConfig()
    sigma_sim = SigmaSimulator(sigma_cfg)
    systolic_sims = build_default_systolic_sims(
        clock_freq_mhz=sigma_cfg.clock_freq_mhz)

    print(f"SIGMA : {sigma_cfg.num_flex_dpes} Flex-DPE x "
          f"{sigma_cfg.mults_per_flex_dpe} mults = {sigma_cfg.total_pes} PEs, "
          f"BW={sigma_cfg.total_input_bw} w/cyc")
    print(f"Systolic variants : {', '.join(systolic_sims.keys())} "
          f"(all 16384 PEs)")
    print(f"MLP   : 5 layers, batch={BATCH_SIZE}, act_sparsity={ACT_SPARSITY}")
    print(f"Sweep : weight sparsity in {WEIGHT_SPARSITIES}")
    print()

    all_rows: list[ComparisonRow] = []

    for layer_idx, (in_f, out_f) in enumerate(LAYER_DIMS):
        M, K, N = BATCH_SIZE, in_f, out_f

        # Fresh activation per layer (in practice the output of layer i
        # feeds layer i+1, but for this cycle-count study independent
        # random activations with the same sparsity are representative).
        MK = random_sparse((M, K), ACT_SPARSITY, rng)

        for w_sp in WEIGHT_SPARSITIES:
            KN = random_sparse((K, N), w_sp, rng)
            tag = f"L{layer_idx+1} W{in_f}->{out_f} ws={w_sp:.1f}"
            rows = compare_gemm(
                MK, KN, sigma_sim, systolic_sims,
                tag=tag, mk_sparsity=ACT_SPARSITY, kn_sparsity=w_sp,
            )
            all_rows.extend(rows)

    # --- Output files ---
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, "mlp_sparsity_sweep.csv")
    write_csv(all_rows, csv_path)
    print(f"Wrote CSV: {csv_path}")
    print()

    # --- Grouped summary ---
    print_table(all_rows)

    # --- Aggregate: geomean speedup per systolic variant per sparsity ---
    print()
    print("=" * 80)
    print("Geomean speedup of SIGMA over each systolic variant, per weight sparsity")
    print("=" * 80)
    from math import log, exp
    print(f"{'w_sp':>6}  " + "  ".join(f"{v:>12}" for v in systolic_sims.keys()))
    for w_sp in WEIGHT_SPARSITIES:
        line = f"{w_sp:>6.2f}  "
        for variant in systolic_sims.keys():
            speedups = [r.speedup for r in all_rows
                        if abs(r.kn_sparsity - w_sp) < 1e-6
                        and r.systolic_arch == variant
                        and r.speedup > 0]
            if speedups:
                gm = exp(sum(log(s) for s in speedups) / len(speedups))
                line += f"{gm:>11.2f}x "
            else:
                line += f"{'-':>12}  "
        print(line)


if __name__ == "__main__":
    main()
