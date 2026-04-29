"""
One-command experiment runner for FPGA presentation artifacts.

Generates:
1) Scheduler/contention sweep CSVs on the 5-layer MLP workload.
2) PE-scaling sweep CSV.
3) Proposal-model shape CSVs (ViT/GPT2/TinyLlama proxies).
4) Compact aggregate summary CSV.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import asdict
from statistics import geometric_mean
from typing import Dict, List, Tuple

import numpy as np

from compare import ComparisonRow, build_default_systolic_sims, compare_gemm, write_csv
from config import SigmaConfig
from demo_models import run_model
from simulator import SigmaSimulator


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MLP_WEIGHT_SPARSITIES = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9]
MLP_ACT_SPARSITY = 0.5
MLP_BATCH = 64
MLP_LAYER_DIMS = [(4096, 2048), (2048, 2048), (2048, 1024), (1024, 1024), (1024, 512)]


def random_sparse(shape: Tuple[int, int], sparsity: float, rng: np.random.Generator) -> np.ndarray:
    arr = rng.standard_normal(shape).astype(np.float32)
    if sparsity > 0.0:
        arr[rng.random(shape) < sparsity] = 0.0
    return arr


def run_mlp_with_config(
    sigma_cfg: SigmaConfig,
    seed: int,
) -> List[ComparisonRow]:
    rng = np.random.default_rng(seed)
    sigma_sim = SigmaSimulator(sigma_cfg)
    systolic_sims = build_default_systolic_sims(clock_freq_mhz=sigma_cfg.clock_freq_mhz)
    rows: List[ComparisonRow] = []

    for layer_idx, (in_f, out_f) in enumerate(MLP_LAYER_DIMS):
        M, K, N = MLP_BATCH, in_f, out_f
        MK = random_sparse((M, K), MLP_ACT_SPARSITY, rng)
        for ws in MLP_WEIGHT_SPARSITIES:
            KN = random_sparse((K, N), ws, rng)
            rows.extend(
                compare_gemm(
                    MK,
                    KN,
                    sigma_sim,
                    systolic_sims,
                    tag=f"L{layer_idx+1} W{in_f}->{out_f} ws={ws:.1f}",
                    mk_sparsity=MLP_ACT_SPARSITY,
                    kn_sparsity=ws,
                )
            )
    return rows


def summarize_rows(rows: List[ComparisonRow], experiment_name: str) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    by_sparse_arch: Dict[Tuple[float, str], List[float]] = {}
    for row in rows:
        by_sparse_arch.setdefault((row.kn_sparsity, row.systolic_arch), []).append(row.speedup)

    for (kn_sp, arch), values in sorted(by_sparse_arch.items()):
        positives = [v for v in values if v > 0]
        gm = geometric_mean(positives) if positives else float("nan")
        out.append(
            {
                "experiment": experiment_name,
                "kn_sparsity": kn_sp,
                "systolic_arch": arch,
                "geomean_speedup": gm,
                "num_points": len(values),
            }
        )
    return out


def write_summary(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_scheduler_and_contention_sweeps(summary_rows: List[Dict[str, object]]) -> None:
    experiments = [
        ("mlp_contiguous_c0", SigmaConfig(scheduling_policy="contiguous_n", contention_coeff=0.0)),
        ("mlp_balanced_c0", SigmaConfig(scheduling_policy="balanced_k_density", contention_coeff=0.0)),
        ("mlp_balanced_c01", SigmaConfig(scheduling_policy="balanced_k_density", contention_coeff=0.1)),
        ("mlp_balanced_c03", SigmaConfig(scheduling_policy="balanced_k_density", contention_coeff=0.3)),
        ("mlp_balanced_c05", SigmaConfig(scheduling_policy="balanced_k_density", contention_coeff=0.5)),
    ]
    for name, cfg in experiments:
        rows = run_mlp_with_config(cfg, seed=42)
        out_path = os.path.join(RESULTS_DIR, f"{name}.csv")
        write_csv(rows, out_path)
        print(f"[ok] wrote {out_path}")
        summary_rows.extend(summarize_rows(rows, name))


def run_pe_scaling_sweep(summary_rows: List[Dict[str, object]]) -> None:
    pe_configs = []
    for dpes in [32, 64, 128, 256]:
        cfg = SigmaConfig(
            num_flex_dpes=dpes,
            mults_per_flex_dpe=128,
            scheduling_policy="balanced_k_density",
            contention_coeff=0.1,
        )
        pe_configs.append((f"mlp_pe_{cfg.total_pes}", cfg))
    for name, cfg in pe_configs:
        rows = run_mlp_with_config(cfg, seed=42)
        out_path = os.path.join(RESULTS_DIR, f"{name}.csv")
        write_csv(rows, out_path)
        print(f"[ok] wrote {out_path}")
        summary_rows.extend(summarize_rows(rows, name))


def run_model_shape_sweeps(summary_rows: List[Dict[str, object]]) -> None:
    model_jobs = [
        ("vit_b_shapes", "vit_b", 6, 197),
        ("gpt2_s_shapes", "gpt2_s", 6, 512),
        ("tinyllama_shapes", "tinyllama", 4, 512),
    ]
    for exp_name, model_name, blocks, seq_len in model_jobs:
        rows = run_model(
            model_name=model_name,
            sigma_cfg=SigmaConfig(scheduling_policy="balanced_k_density", contention_coeff=0.1),
            weight_sparsities=[0.5, 0.7, 0.9],
            activation_sparsity=0.5,
            rng_seed=123,
            blocks=blocks,
            seq_len=seq_len,
        )
        out_path = os.path.join(RESULTS_DIR, f"{exp_name}.csv")
        write_csv(rows, out_path)
        print(f"[ok] wrote {out_path}")
        summary_rows.extend(summarize_rows(rows, exp_name))


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_rows: List[Dict[str, object]] = []

    run_scheduler_and_contention_sweeps(summary_rows)
    run_pe_scaling_sweep(summary_rows)
    run_model_shape_sweeps(summary_rows)

    summary_path = os.path.join(RESULTS_DIR, "fpga_experiment_summary.csv")
    write_summary(summary_path, summary_rows)
    print(f"[ok] wrote {summary_path}")


if __name__ == "__main__":
    main()
