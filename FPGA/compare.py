"""
Side-by-side comparison of SIGMA vs. systolic array.

Usage:
    from compare import compare_gemm, run_suite, write_csv

    rows = run_suite(gemm_list, sigma_cfg, systolic_cfgs)
    write_csv(rows, "out.csv")
    print_table(rows)
"""

from __future__ import annotations
import csv
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple
import numpy as np

from config import SigmaConfig
from simulator import SigmaSimulator
from systolic import SystolicConfig, SystolicSimulator


@dataclass
class ComparisonRow:
    """One row of the comparison table: one GEMM on one systolic variant vs SIGMA."""
    tag: str
    M: int
    N: int
    K: int
    mk_sparsity: float
    kn_sparsity: float

    sigma_cycles: int
    sigma_useful_macs: int
    sigma_overall_eff: float
    sigma_sched_eff: float
    sigma_pe_imbalance: float
    sigma_sched_policy: str

    systolic_arch: str
    systolic_cycles: int
    systolic_utilization: float

    speedup: float          # systolic_cycles / sigma_cycles


def compare_gemm(
    MK: np.ndarray,
    KN: np.ndarray,
    sigma_sim: SigmaSimulator,
    systolic_sims: Dict[str, SystolicSimulator],
    tag: str = "",
    mk_sparsity: float = None,
    kn_sparsity: float = None,
) -> List[ComparisonRow]:
    """Run one GEMM on SIGMA and each systolic variant; return one row per variant."""
    if mk_sparsity is None:
        mk_sparsity = 1.0 - np.count_nonzero(MK) / MK.size
    if kn_sparsity is None:
        kn_sparsity = 1.0 - np.count_nonzero(KN) / KN.size

    sigma_stats = sigma_sim.run_gemm(MK, KN)

    rows = []
    for name, sys_sim in systolic_sims.items():
        sys_stats = sys_sim.run_gemm(MK, KN)
        speedup = (sys_stats.total_cycles / sigma_stats.total_cycles
                   if sigma_stats.total_cycles > 0 else float("inf"))
        rows.append(ComparisonRow(
            tag=tag,
            M=int(MK.shape[0]), K=int(MK.shape[1]), N=int(KN.shape[1]),
            mk_sparsity=float(mk_sparsity),
            kn_sparsity=float(kn_sparsity),
            sigma_cycles=int(sigma_stats.total_cycles),
            sigma_useful_macs=int(sigma_stats.useful_macs),
            sigma_overall_eff=float(sigma_stats.overall_efficiency),
            sigma_sched_eff=float(sigma_stats.scheduling_efficiency),
            sigma_pe_imbalance=float(sigma_stats.pe_work_imbalance),
            sigma_sched_policy=str(sigma_stats.scheduling_policy),
            systolic_arch=name,
            systolic_cycles=int(sys_stats.total_cycles),
            systolic_utilization=float(sys_stats.utilization),
            speedup=float(speedup),
        ))
    return rows


def write_csv(rows: List[ComparisonRow], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def print_table(rows: List[ComparisonRow]) -> None:
    """Pretty-print a comparison table grouped by tag."""
    if not rows:
        print("(no rows)")
        return

    # Header
    fmt = ("{tag:<28}  {shape:>16}  {mk_sp:>5}  {kn_sp:>5}  "
           "{sigma_cyc:>12}  {sys_arch:<18}  {sys_cyc:>12}  "
           "{speedup:>8}  {sig_eff:>8}  {sys_util:>8}")
    print(fmt.format(
        tag="tag", shape="MxKxN",
        mk_sp="MKsp", kn_sp="KNsp",
        sigma_cyc="sigma_cyc", sys_arch="systolic",
        sys_cyc="sys_cyc", speedup="speedup",
        sig_eff="sig_ovEff", sys_util="sys_util",
    ))
    print("-" * 148)
    for r in rows:
        print(fmt.format(
            tag=r.tag[:28],
            shape=f"{r.M}x{r.K}x{r.N}",
            mk_sp=f"{r.mk_sparsity:.2f}",
            kn_sp=f"{r.kn_sparsity:.2f}",
            sigma_cyc=r.sigma_cycles,
            sys_arch=r.systolic_arch,
            sys_cyc=r.systolic_cycles,
            speedup=f"{r.speedup:>7.2f}x",
            sig_eff=f"{r.sigma_overall_eff:.3f}",
            sys_util=f"{r.systolic_utilization:.3f}",
        ))


def build_default_systolic_sims(clock_freq_mhz: float = 500.0) -> Dict[str, SystolicSimulator]:
    """Three systolic variants with equal 16384-PE budget, matching Fig. 12a."""
    return {
        "128x128": SystolicSimulator(SystolicConfig(128, 128, clock_freq_mhz)),
        "256x64":  SystolicSimulator(SystolicConfig(256,  64, clock_freq_mhz)),
        "512x32":  SystolicSimulator(SystolicConfig(512,  32, clock_freq_mhz)),
    }
