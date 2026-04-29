"""
SIGMA accelerator configuration.

All tunable hardware parameters are exposed here. Defaults match the SIGMA
instance described in the paper (Fig. 8): 128 Flex-DPEs of size 128 each,
for 16384 total PEs, 500 MHz, 128 words/cycle input bandwidth.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EnergyModel:
    """
    Placeholder per-event energy numbers (pJ).

    These are NOT calibrated against the SIGMA paper's post-layout numbers.
    Replace with values from your own synthesis / CACTI / Accelergy runs,
    or from published numbers (e.g. Horowitz ISSCC'14, GDDR6/HBM2 datasheets).

    Typical ballparks at ~28nm for reference (Horowitz, ISSCC'14):
      FP32 mult+add         : ~3-4 pJ
      8KB SRAM read         : ~10 pJ/word
      DRAM (DDR3/LPDDR4)    : ~500-1000 pJ/word (off-chip!)
      HBM2                  : ~50-100 pJ/word
    """
    # Compute
    mac_pj: float = 1.0            # per MAC (FP32 mult + add)

    # On-chip SRAM (Data SRAM / Bitmap SRAM / Accumulation SRAM in Fig. 8)
    sram_read_pj: float = 5.0      # per element read from on-chip SRAM
    sram_write_pj: float = 6.0     # per element written to on-chip SRAM

    # Off-chip DRAM / HBM (main memory). Placeholder - set this to your
    # target technology. DRAM access is typically 1-2 orders of magnitude
    # more expensive than SRAM, so it dominates energy for workloads that
    # don't fit on-chip.
    dram_read_pj: float = 200.0    # per element read from DRAM / HBM
    dram_write_pj: float = 220.0   # per element written to DRAM / HBM

    # Interconnect
    benes_switch_pj: float = 0.05  # per 2x2 switch per element traversing
    noc_hop_pj: float = 0.3        # per Flex-DPE -> Flex-DPE hop on global NoC
    fan_adder_pj: float = 0.8      # per FP32 adder activation in reduction tree

    # Static
    leakage_mw: float = 500.0      # chip-wide static power, milliwatts



@dataclass
class SigmaConfig:
    """
    Top-level SIGMA simulator configuration.

    Hardware geometry
    -----------------
    num_flex_dpes : number of Flex-DPE tiles on the chip
    mults_per_flex_dpe : multipliers (and FAN leaves) inside each Flex-DPE

    Bandwidth
    ---------
    total_input_bw : elements/cycle read from SRAM and driven into the
        distribution network, shared across the whole chip. Matches the
        paper's "128 words/cycle from SRAM" setting by default.

    Timing
    ------
    clock_freq_mhz : nominal clock for converting cycles -> seconds

    Dataflow
    --------
    Only weight-stationary (N-sta, M-str) is supported in this build.
    KN is held stationary in Flex-DPE buffers; MK is streamed row by row.

    Sparsity filtering
    ------------------
    filter_useless_stationary : if True, a KN[k,n] non-zero is only counted
        toward N_stat when MK[:, k] has at least one non-zero. This mirrors
        the stationary' bitmap = stationary_bitmap AND row_OR(streaming)
        step from Fig. 5 of the paper. Recommended: True.
    """
    # --- Compute fabric ---
    num_flex_dpes: int = 128
    mults_per_flex_dpe: int = 128

    # --- Bandwidth ---
    total_input_bw: int = 128   # elements/cycle from SRAM

    # --- Pipeline depths (cycles) ---
    distribution_latency: int = 1   # Benes traversal (pipelined to 1 cycle)
    multiply_latency: int = 1       # FP mult
    # Reduction latency is log2(mults_per_flex_dpe) cycles per fold (FAN depth)

    # --- Clocking ---
    clock_freq_mhz: float = 500.0

    # --- Sparsity handling ---
    filter_useless_stationary: bool = True

    # --- Scheduling / mapping ---
    # contiguous_n: existing behavior (group by output-column order)
    # balanced_k_density: spread heavy-k columns across folds to reduce
    # per-fold streaming variance under irregular sparsity.
    
    #scheduling_policy: str = "contiguous_n" #policy comparison run 1 --- baseline scheduler
    scheduling_policy: str = "balanced_k_density" #policy comparison run 2 --- balanced k density scheduler

    # --- Distribution-network contention model ---
    # When > 0, folds with highly skewed k-distribution get reduced effective BW:
    #   effective_bw = total_input_bw * (1 - coeff * dispersion)
    # dispersion is normalized to [0, 1] from fold-local k histogram.
    
    #contention_coeff: float = 0.0 #no contention
    #contention_coeff: float = 0.1 #added contention for balanced
    #contention_coeff: float = 0.3 #added contention for balanced
    contention_coeff: float = 0.5 #added contention for balanced

    
    min_contention_bw_ratio: float = 0.5

    # --- Energy ---
    energy: EnergyModel = field(default_factory=EnergyModel)

    # --- Debug / reporting ---
    collect_per_fold_trace: bool = False

    # -----------------------------------------------------------------

    @property
    def total_pes(self) -> int:
        return self.num_flex_dpes * self.mults_per_flex_dpe

    @property
    def cycle_time_ns(self) -> float: 
        return 1000.0 / self.clock_freq_mhz

    def validate(self) -> None:
        assert self.num_flex_dpes > 0
        assert self.mults_per_flex_dpe > 0
        # FAN is a binary tree => size must be a power of 2
        n = self.mults_per_flex_dpe
        assert (n & (n - 1)) == 0, (
            f"mults_per_flex_dpe must be a power of 2 for FAN; got {n}"
        )
        assert self.total_input_bw > 0
        assert self.clock_freq_mhz > 0
        assert self.scheduling_policy in {"contiguous_n", "balanced_k_density"}
        assert 0.0 <= self.contention_coeff <= 1.0
        assert 0.0 < self.min_contention_bw_ratio <= 1.0
