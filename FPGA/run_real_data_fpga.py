"""
Real-data SpGEMM harness for the FPGA SIGMA simulator.

This script mirrors the GPU team's `EE451-FinalProject/gpu/run_real_data.py`
pair definitions so model/layer/sparsity coverage is consistent across GPU and
FPGA report sections.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from config import SigmaConfig
from simulator import SigmaSimulator


DEFAULT_REAL_DATA_DIR = os.path.join("EE451-FinalProject", "gpu", "data", "real")
DEFAULT_RESULTS_DIR = os.path.join("results", "fpga_real")

VIT_LAYERS = [0, 5, 11]
TLLM_LAYERS = [0, 10, 21]
GPT2_LAYERS = [0, 5, 11]
SPARSITIES = [50, 70, 90]


@dataclass
class FpgaRow:
    label: str
    model: str
    pair: str
    layer: int
    sparsity: int
    matrix_a: str
    matrix_b: str
    status: str
    reason: str
    M: int
    K: int
    N: int
    mk_nnz: int
    kn_nnz: int
    sigma_cycles: int
    useful_macs: int
    overall_efficiency: float
    sched_efficiency: float
    pe_imbalance: float
    num_folds: int


def _vit_path(base: str, layer: int, sparsity: int, part: str) -> str:
    names = {
        "query": f"vit__encoder__layer__{layer}__attention__attention__query.npz",
        "key": f"vit__encoder__layer__{layer}__attention__attention__key.npz",
        "output": f"vit__encoder__layer__{layer}__output__dense.npz",
        "intermediate": f"vit__encoder__layer__{layer}__intermediate__dense.npz",
    }
    return os.path.join(base, "vit", "wanda", f"sparsity_{sparsity}", names[part])


def _tllm_path(base: str, layer: int, sparsity: int, part: str) -> str:
    names = {
        "q_proj": f"model__layers__{layer}__self_attn__q_proj.npz",
        "o_proj": f"model__layers__{layer}__self_attn__o_proj.npz",
        "gate_proj": f"model__layers__{layer}__mlp__gate_proj.npz",
        "down_proj": f"model__layers__{layer}__mlp__down_proj.npz",
    }
    return os.path.join(base, "tinyllama", "wanda", f"sparsity_{sparsity}", names[part])


def _gpt2_path(base: str, layer: int, sparsity: int, part: str) -> str:
    names = {
        "c_attn": f"transformer__h__{layer}__attn__c_attn.npz",
        "c_proj": f"transformer__h__{layer}__attn__c_proj.npz",
        "c_fc": f"transformer__h__{layer}__mlp__c_fc.npz",
        "c_proj_mlp": f"transformer__h__{layer}__mlp__c_proj.npz",
    }
    return os.path.join(base, "gpt2", "wanda", f"sparsity_{sparsity}", names[part])


def build_pairs(base: str) -> List[Tuple[str, str, int, int, str, str, str, str]]:
    # Returns: (label, model, layer, sparsity, a_path, b_path, a_tag, b_tag)
    pairs: List[Tuple[str, str, int, int, str, str, str, str]] = []
    for layer in VIT_LAYERS:
        for s in SPARSITIES:
            pairs.append(
                (
                    f"vit_qk_l{layer}_s{s}",
                    "vit",
                    layer,
                    s,
                    _vit_path(base, layer, s, "query"),
                    _vit_path(base, layer, s, "key"),
                    "query",
                    "key",
                )
            )
            pairs.append(
                (
                    f"vit_mlp_l{layer}_s{s}",
                    "vit",
                    layer,
                    s,
                    _vit_path(base, layer, s, "intermediate"),
                    _vit_path(base, layer, s, "output"),
                    "intermediate",
                    "output",
                )
            )
    for layer in TLLM_LAYERS:
        for s in SPARSITIES:
            pairs.append(
                (
                    f"tllm_qo_l{layer}_s{s}",
                    "tinyllama",
                    layer,
                    s,
                    _tllm_path(base, layer, s, "q_proj"),
                    _tllm_path(base, layer, s, "o_proj"),
                    "q_proj",
                    "o_proj",
                )
            )
            pairs.append(
                (
                    f"tllm_dg_l{layer}_s{s}",
                    "tinyllama",
                    layer,
                    s,
                    _tllm_path(base, layer, s, "down_proj"),
                    _tllm_path(base, layer, s, "gate_proj"),
                    "down_proj",
                    "gate_proj",
                )
            )
    for layer in GPT2_LAYERS:
        for s in SPARSITIES:
            pairs.append(
                (
                    f"gpt2_attn_l{layer}_s{s}",
                    "gpt2",
                    layer,
                    s,
                    _gpt2_path(base, layer, s, "c_attn"),
                    _gpt2_path(base, layer, s, "c_proj"),
                    "c_attn",
                    "c_proj",
                )
            )
            pairs.append(
                (
                    f"gpt2_mlp_l{layer}_s{s}",
                    "gpt2",
                    layer,
                    s,
                    _gpt2_path(base, layer, s, "c_fc"),
                    _gpt2_path(base, layer, s, "c_proj_mlp"),
                    "c_fc",
                    "c_proj_mlp",
                )
            )
    return pairs


def load_csr(path: str) -> sp.csr_matrix:
    d = np.load(path)
    rows, cols = int(d["shape"][0]), int(d["shape"][1])
    return sp.csr_matrix(
        (d["values"].astype(np.float32), d["indices"].astype(np.int32), d["indptr"].astype(np.int32)),
        shape=(rows, cols),
    )


def pair_name(label: str) -> str:
    if "_qk_" in label or "_attn_" in label or "_qo_" in label:
        return "attention"
    return "mlp"


def run_fpga(
    real_data_dir: str,
    scheduling_policy: str,
    contention_coeff: float,
    min_contention_bw_ratio: float,
) -> List[FpgaRow]:
    cfg = SigmaConfig(
        scheduling_policy=scheduling_policy,
        contention_coeff=contention_coeff,
        min_contention_bw_ratio=min_contention_bw_ratio,
    )
    sim = SigmaSimulator(cfg)

    rows: List[FpgaRow] = []
    for label, model, layer, sparsity, a_path, b_path, a_tag, b_tag in build_pairs(real_data_dir):
        if not os.path.exists(a_path) or not os.path.exists(b_path):
            reason = []
            if not os.path.exists(a_path):
                reason.append(f"missing:{a_tag}")
            if not os.path.exists(b_path):
                reason.append(f"missing:{b_tag}")
            rows.append(
                FpgaRow(
                    label=label,
                    model=model,
                    pair=pair_name(label),
                    layer=layer,
                    sparsity=sparsity,
                    matrix_a=a_tag,
                    matrix_b=b_tag,
                    status="MISSING",
                    reason=";".join(reason),
                    M=0,
                    K=0,
                    N=0,
                    mk_nnz=0,
                    kn_nnz=0,
                    sigma_cycles=0,
                    useful_macs=0,
                    overall_efficiency=0.0,
                    sched_efficiency=0.0,
                    pe_imbalance=0.0,
                    num_folds=0,
                )
            )
            continue

        A = load_csr(a_path)
        B = load_csr(b_path)
        if A.shape[1] != B.shape[0]:
            rows.append(
                FpgaRow(
                    label=label,
                    model=model,
                    pair=pair_name(label),
                    layer=layer,
                    sparsity=sparsity,
                    matrix_a=a_tag,
                    matrix_b=b_tag,
                    status="FAIL",
                    reason=f"shape_mismatch:{A.shape}x{B.shape}",
                    M=0,
                    K=0,
                    N=0,
                    mk_nnz=int(A.nnz),
                    kn_nnz=int(B.nnz),
                    sigma_cycles=0,
                    useful_macs=0,
                    overall_efficiency=0.0,
                    sched_efficiency=0.0,
                    pe_imbalance=0.0,
                    num_folds=0,
                )
            )
            continue

        # Simulator accepts dense arrays; process pair-by-pair to limit memory.
        s = sim.run_gemm(A.toarray().astype(np.float32), B.toarray().astype(np.float32))
        rows.append(
            FpgaRow(
                label=label,
                model=model,
                pair=pair_name(label),
                layer=layer,
                sparsity=sparsity,
                matrix_a=a_tag,
                matrix_b=b_tag,
                status="PASS",
                reason="",
                M=s.M,
                K=s.K,
                N=s.N,
                mk_nnz=s.mk_nnz,
                kn_nnz=s.kn_nnz,
                sigma_cycles=s.total_cycles,
                useful_macs=s.useful_macs,
                overall_efficiency=s.overall_efficiency,
                sched_efficiency=s.scheduling_efficiency,
                pe_imbalance=s.pe_work_imbalance,
                num_folds=s.num_folds,
            )
        )
    return rows


def write_rows_csv(path: str, rows: List[FpgaRow]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_summary_csv(path: str, rows: List[FpgaRow]) -> None:
    models = ["vit", "gpt2", "tinyllama"]
    lines = []
    for model in models:
        subset = [r for r in rows if r.model == model]
        lines.append(
            {
                "model": model,
                "pairs": len(subset),
                "pass": sum(1 for r in subset if r.status == "PASS"),
                "missing": sum(1 for r in subset if r.status == "MISSING"),
                "fail": sum(1 for r in subset if r.status == "FAIL"),
            }
        )
    lines.append(
        {
            "model": "total",
            "pairs": len(rows),
            "pass": sum(1 for r in rows if r.status == "PASS"),
            "missing": sum(1 for r in rows if r.status == "MISSING"),
            "fail": sum(1 for r in rows if r.status == "FAIL"),
        }
    )
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "pairs", "pass", "missing", "fail"])
        writer.writeheader()
        writer.writerows(lines)


def print_markdown_summary(rows: List[FpgaRow]) -> None:
    models = ["vit", "gpt2", "tinyllama"]
    print("| Model | FPGA pairs | PASS | MISSING | FAIL |")
    print("|-------|------------|------|---------|------|")
    for model in models:
        subset = [r for r in rows if r.model == model]
        p = sum(1 for r in subset if r.status == "PASS")
        m = sum(1 for r in subset if r.status == "MISSING")
        f = sum(1 for r in subset if r.status == "FAIL")
        print(f"| {model} | {len(subset)} | **{p}** | {m} | {f} |")
    p = sum(1 for r in rows if r.status == "PASS")
    m = sum(1 for r in rows if r.status == "MISSING")
    f = sum(1 for r in rows if r.status == "FAIL")
    print(f"| **Total** | **{len(rows)}** | **{p}** | **{m}** | **{f}** |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FPGA simulator on real-model layer pairs.")
    parser.add_argument("--real-data-dir", default=DEFAULT_REAL_DATA_DIR)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--scheduling-policy", default="balanced_k_density", choices=["contiguous_n", "balanced_k_density"])
    parser.add_argument("--contention-coeff", type=float, default=0.1)
    parser.add_argument("--min-contention-bw-ratio", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    rows = run_fpga(
        real_data_dir=args.real_data_dir,
        scheduling_policy=args.scheduling_policy,
        contention_coeff=args.contention_coeff,
        min_contention_bw_ratio=args.min_contention_bw_ratio,
    )

    detail_csv = os.path.join(args.results_dir, "fpga_real_results.csv")
    summary_csv = os.path.join(args.results_dir, "fpga_real_summary.csv")
    write_rows_csv(detail_csv, rows)
    write_summary_csv(summary_csv, rows)

    print(f"Wrote detail CSV:  {detail_csv}")
    print(f"Wrote summary CSV: {summary_csv}")
    print()
    print_markdown_summary(rows)


if __name__ == "__main__":
    main()
