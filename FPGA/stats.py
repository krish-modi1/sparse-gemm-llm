"""
Result containers for SIGMA simulation.

GemmStats mirrors the comparison metrics defined in Table II of the paper,
plus fold-level diagnostics and placeholder energy breakdown.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import math


@dataclass
class FoldStats:
    """Per-fold diagnostics (populated when config.collect_per_fold_trace=True)."""
    fold_id: int
    n_stat_mapped: int          # stationary non-zeros mapped in this fold
    flex_dpes_used: int         # number of Flex-DPEs active in this fold
    loading_cycles: int
    streaming_cycles: int
    add_cycles: int
    useful_macs: int            # non-zero * non-zero multiplications performed
    streaming_elements_sent: int  # MK elements pushed through Benes
    effective_input_bw: int = 0
    k_dispersion: float = 0.0


@dataclass
class GemmStats:
    """
    Aggregate statistics for a full GEMM.

    Latency fields match Table II definitions:
      Total Latency = Loading + Streaming + Add (summed over folds)
      Stat. Utilization = useful stationary non-zeros / mapped PE slots
      Compute Efficiency = useful MAC cycles / streaming cycles
      Overall Efficiency = useful MAC cycles / total cycles
    """
    # Inputs (for reference)
    M: int = 0
    N: int = 0
    K: int = 0
    mk_nnz: int = 0
    kn_nnz: int = 0

    # Mapping
    n_stat_total: int = 0           # useful stationary non-zeros (after filtering)
    num_folds: int = 0
    total_pes: int = 0              # hardware total, for reference

    # Latency (cycles)
    loading_cycles: int = 0
    streaming_cycles: int = 0
    add_cycles: int = 0
    total_cycles: int = 0

    # Efficiency
    useful_macs: int = 0            # total non-zero * non-zero multiplications
    dense_macs: int = 0             # M * N * K (dense equivalent work)
    stationary_utilization: float = 0.0
    compute_efficiency: float = 0.0
    overall_efficiency: float = 0.0
    pe_work_imbalance: float = 0.0   # coefficient of variation (std/mean)
    scheduling_efficiency: float = 0.0

    # Energy (placeholders, pJ unless noted)
    energy_mac_pj: float = 0.0
    energy_sram_pj: float = 0.0
    energy_dram_pj: float = 0.0
    energy_interconnect_pj: float = 0.0
    energy_reduction_pj: float = 0.0
    energy_leakage_pj: float = 0.0
    energy_total_pj: float = 0.0

    # Memory traffic counters (elements). Useful for the next layer of the
    # stack to compute its own DRAM/SRAM energy if it wants a different
    # memory hierarchy model.
    sram_reads: int = 0
    sram_writes: int = 0
    dram_reads: int = 0      # populated by the ML-workload driver (see nextsteps)
    dram_writes: int = 0

    # Per-fold trace (optional)
    per_fold: List[FoldStats] = field(default_factory=list)

    # Meta
    dataflow: str = "N_sta_M_str"
    scheduling_policy: str = "contiguous_n"

    # -----------------------------------------------------------------

    def runtime_us(self, clock_freq_mhz: float) -> float:
        """Wall-clock runtime in microseconds."""
        return self.total_cycles / clock_freq_mhz

    def summary(self, clock_freq_mhz: Optional[float] = None) -> str:
        lines = []
        lines.append(f"GEMM  M={self.M}  N={self.N}  K={self.K}  dataflow={self.dataflow}")
        lines.append(f"  Density : MK nnz={self.mk_nnz} ({self._density(self.mk_nnz, self.M*self.K):.3f}), "
                     f"KN nnz={self.kn_nnz} ({self._density(self.kn_nnz, self.K*self.N):.3f})")
        lines.append(f"  Mapping : N_stat(useful)={self.n_stat_total}  "
                     f"folds={self.num_folds}  total_PEs={self.total_pes}")
        lines.append(f"  Cycles  : load={self.loading_cycles}  "
                     f"stream={self.streaming_cycles}  add={self.add_cycles}  "
                     f"TOTAL={self.total_cycles}")
        lines.append(f"  Work    : useful MACs={self.useful_macs}  "
                     f"dense MACs={self.dense_macs}")
        lines.append(f"  Eff.    : stat util={self.stationary_utilization:.3f}  "
                     f"compute eff={self.compute_efficiency:.3f}  "
                     f"overall eff={self.overall_efficiency:.3f}")
        lines.append(f"  Sched   : policy={self.scheduling_policy}  "
                     f"imbalance(CV)={self.pe_work_imbalance:.3f}  "
                     f"sched_eff={self.scheduling_efficiency:.3f}")
        lines.append(f"  Energy  : MAC={self.energy_mac_pj:.2e} pJ  "
                     f"SRAM={self.energy_sram_pj:.2e} pJ  "
                     f"DRAM={self.energy_dram_pj:.2e} pJ  "
                     f"NoC={self.energy_interconnect_pj:.2e} pJ  "
                     f"Red={self.energy_reduction_pj:.2e} pJ  "
                     f"Leak={self.energy_leakage_pj:.2e} pJ  "
                     f"TOTAL={self.energy_total_pj:.2e} pJ")
        if clock_freq_mhz is not None:
            lines.append(f"  Runtime : {self.runtime_us(clock_freq_mhz):.2f} us "
                         f"@ {clock_freq_mhz} MHz")
        return "\n".join(lines)

    @staticmethod
    def _density(nnz: int, total: int) -> float:
        return nnz / total if total else 0.0

    def to_dict(self) -> Dict:
        """Serialize (excluding per-fold trace) for logging / CSVs."""
        return {
            "M": self.M, "N": self.N, "K": self.K,
            "mk_nnz": self.mk_nnz, "kn_nnz": self.kn_nnz,
            "n_stat_total": self.n_stat_total,
            "num_folds": self.num_folds,
            "total_pes": self.total_pes,
            "loading_cycles": self.loading_cycles,
            "streaming_cycles": self.streaming_cycles,
            "add_cycles": self.add_cycles,
            "total_cycles": self.total_cycles,
            "useful_macs": self.useful_macs,
            "dense_macs": self.dense_macs,
            "stationary_utilization": self.stationary_utilization,
            "compute_efficiency": self.compute_efficiency,
            "overall_efficiency": self.overall_efficiency,
            "pe_work_imbalance": self.pe_work_imbalance,
            "scheduling_efficiency": self.scheduling_efficiency,
            "energy_total_pj": self.energy_total_pj,
            "dataflow": self.dataflow,
            "scheduling_policy": self.scheduling_policy,
        }
