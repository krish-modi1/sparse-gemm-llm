"""
Model-shaped FPGA simulation sweep (proposal-aligned).

This script runs SIGMA-vs-systolic comparisons on representative GEMM shapes
for ViT-Base, GPT-2 Small, and TinyLlama-1.1B style blocks. It is intentionally
shape-driven so it can run without heavyweight model dependencies in a short
project timeline while preserving sparsity/parallelism trends.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from compare import ComparisonRow, build_default_systolic_sims, compare_gemm, write_csv
from config import SigmaConfig
from simulator import SigmaSimulator


@dataclass(frozen=True)
class GemmShape:
    tag: str
    M: int
    K: int
    N: int


def random_sparse(shape: Tuple[int, int], sparsity: float, rng: np.random.Generator) -> np.ndarray:
    arr = rng.standard_normal(shape).astype(np.float32)
    if sparsity > 0.0:
        arr[rng.random(shape) < sparsity] = 0.0
    return arr


def build_vit_base_shapes(batch_size: int = 1, blocks: int = 12, seq_len: int = 197) -> List[GemmShape]:
    # ViT-Base/16 proxies: hidden=768, heads=12, head_dim=64, ffn=3072
    shapes: List[GemmShape] = []
    for i in range(blocks):
        p = f"vit_b/block{i+1}"
        shapes.extend(
            [
                GemmShape(f"{p}/qkv_proj", batch_size * seq_len, 768, 2304),
                GemmShape(f"{p}/attn_scores", batch_size * 12 * seq_len, 64, seq_len),
                GemmShape(f"{p}/attn_context", batch_size * 12 * seq_len, seq_len, 64),
                GemmShape(f"{p}/attn_out", batch_size * seq_len, 768, 768),
                GemmShape(f"{p}/ffn_up", batch_size * seq_len, 768, 3072),
                GemmShape(f"{p}/ffn_down", batch_size * seq_len, 3072, 768),
            ]
        )
    return shapes


def build_gpt2_small_shapes(batch_size: int = 1, blocks: int = 12, seq_len: int = 1024) -> List[GemmShape]:
    # GPT-2 small proxies: hidden=768, heads=12, head_dim=64, ffn=3072
    shapes: List[GemmShape] = []
    for i in range(blocks):
        p = f"gpt2_s/block{i+1}"
        shapes.extend(
            [
                GemmShape(f"{p}/qkv_proj", batch_size * seq_len, 768, 2304),
                GemmShape(f"{p}/attn_scores", batch_size * 12 * seq_len, 64, seq_len),
                GemmShape(f"{p}/attn_context", batch_size * 12 * seq_len, seq_len, 64),
                GemmShape(f"{p}/attn_out", batch_size * seq_len, 768, 768),
                GemmShape(f"{p}/ffn_up", batch_size * seq_len, 768, 3072),
                GemmShape(f"{p}/ffn_down", batch_size * seq_len, 3072, 768),
            ]
        )
    return shapes


def build_tinyllama_shapes(batch_size: int = 1, blocks: int = 6, seq_len: int = 1024) -> List[GemmShape]:
    # TinyLlama-style proxies: hidden~2048, heads~32, head_dim=64, ffn~5632
    shapes: List[GemmShape] = []
    for i in range(blocks):
        p = f"tinyllama/block{i+1}"
        shapes.extend(
            [
                GemmShape(f"{p}/qkv_proj", batch_size * seq_len, 2048, 6144),
                GemmShape(f"{p}/attn_scores", batch_size * 32 * seq_len, 64, seq_len),
                GemmShape(f"{p}/attn_context", batch_size * 32 * seq_len, seq_len, 64),
                GemmShape(f"{p}/attn_out", batch_size * seq_len, 2048, 2048),
                GemmShape(f"{p}/ffn_up", batch_size * seq_len, 2048, 5632),
                GemmShape(f"{p}/ffn_down", batch_size * seq_len, 5632, 2048),
            ]
        )
    return shapes


MODEL_BUILDERS = {
    "vit_b": build_vit_base_shapes,
    "gpt2_s": build_gpt2_small_shapes,
    "tinyllama": build_tinyllama_shapes,
}


def run_model(
    model_name: str,
    sigma_cfg: SigmaConfig,
    weight_sparsities: List[float],
    activation_sparsity: float,
    rng_seed: int,
    blocks: int,
    seq_len: int,
) -> List[ComparisonRow]:
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(MODEL_BUILDERS)}.")

    builder = MODEL_BUILDERS[model_name]
    shapes = builder(blocks=blocks, seq_len=seq_len)

    rng = np.random.default_rng(rng_seed)
    sigma_sim = SigmaSimulator(sigma_cfg)
    systolic_sims = build_default_systolic_sims(clock_freq_mhz=sigma_cfg.clock_freq_mhz)
    rows: List[ComparisonRow] = []

    for shape in shapes:
        MK = random_sparse((shape.M, shape.K), activation_sparsity, rng)
        for ws in weight_sparsities:
            KN = random_sparse((shape.K, shape.N), ws, rng)
            rows.extend(
                compare_gemm(
                    MK,
                    KN,
                    sigma_sim,
                    systolic_sims,
                    tag=f"{shape.tag} ws={ws:.1f}",
                    mk_sparsity=activation_sparsity,
                    kn_sparsity=ws,
                )
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run proposal-model FPGA shape sweeps.")
    parser.add_argument("--model", choices=list(MODEL_BUILDERS), default="vit_b")
    parser.add_argument("--blocks", type=int, default=None, help="Override number of transformer blocks.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sequence length.")
    parser.add_argument("--activation-sparsity", type=float, default=0.5)
    parser.add_argument("--weight-sparsities", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--scheduling-policy", type=str, default="balanced_k_density")
    parser.add_argument("--contention-coeff", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    default_blocks = {"vit_b": 12, "gpt2_s": 12, "tinyllama": 6}
    default_seq = {"vit_b": 197, "gpt2_s": 1024, "tinyllama": 1024}
    blocks = args.blocks if args.blocks is not None else default_blocks[args.model]
    seq_len = args.seq_len if args.seq_len is not None else default_seq[args.model]

    sigma_cfg = SigmaConfig(
        scheduling_policy=args.scheduling_policy,
        contention_coeff=args.contention_coeff,
    )
    rows = run_model(
        model_name=args.model,
        sigma_cfg=sigma_cfg,
        weight_sparsities=args.weight_sparsities,
        activation_sparsity=args.activation_sparsity,
        rng_seed=args.seed,
        blocks=blocks,
        seq_len=seq_len,
    )

    out_path = args.out
    if not out_path:
        out_name = (
            f"{args.model}_fpga_shapes_policy-{args.scheduling_policy}"
            f"_c{args.contention_coeff:.2f}.csv"
        )
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", out_name)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} rows to: {out_path}")


if __name__ == "__main__":
    main()
