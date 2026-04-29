"""
Systolic array cycle-accurate simulator (weight-stationary, TPU-like).

No sparsity support: zero-valued weights still occupy PEs and zero-valued
activations are still streamed. This matches Sec. III-C of the SIGMA paper,
which motivates why sparsity on a systolic array wastes cycles.

Cycle model (per tile)
----------------------
A tile is one (rows x cols) chunk of KN held stationary in the array.
  Weight load latency    : `rows` cycles to fill the array column by column
  Streaming + drain      : M + cols - 1 cycles (pipeline fill + M activation
                           rows + diagonal drain)
  Accumulation drain     : rows - 1 cycles (last partial sum walks the column)

For a GEMM with dimensions (M, K, N):
  num_tiles = ceil(K / rows) * ceil(N / cols)
  total_cycles = num_tiles * (rows + M + cols - 1 + rows - 1)
                = num_tiles * (2*rows + cols + M - 2)

Tiles along K accumulate into the same output via output-stationary
partial-sum buffering, but each tile still pays its own load + drain.
Tiles along N target different output columns and are fully independent.

This is the standard TPU weight-stationary pipeline. A more aggressive
model could overlap the load of tile (i+1) with compute of tile (i) if
there is a double-buffered weight FIFO; we take the conservative (paper-
aligned) view where loads are not overlapped, since that is what the
paper's "loading latency not overlapped with compute" definition implies
(Table II).
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SystolicConfig:
    """
    Weight-stationary 2D systolic array.

    rows : K-direction; one weight-stationary PE per (row, col). Activations
           flow left->right, partial sums flow top->bottom.
    cols : N-direction.
    clock_freq_mhz : for reporting runtime.
    """
    rows: int = 128
    cols: int = 128
    clock_freq_mhz: float = 500.0

    @property
    def total_pes(self) -> int:
        return self.rows * self.cols

    def validate(self) -> None:
        assert self.rows > 0 and self.cols > 0
        assert self.clock_freq_mhz > 0


@dataclass
class SystolicStats:
    """Cycle breakdown for a single GEMM on the systolic array."""
    M: int = 0
    N: int = 0
    K: int = 0

    rows: int = 0
    cols: int = 0
    total_pes: int = 0

    num_tiles: int = 0
    tiles_along_k: int = 0
    tiles_along_n: int = 0

    loading_cycles: int = 0   # sum over tiles of `rows`
    compute_cycles: int = 0   # sum over tiles of `M + cols - 1`
    drain_cycles: int = 0     # sum over tiles of `rows - 1`
    total_cycles: int = 0

    # "Useful" MAC count for apples-to-apples comparison with SIGMA.
    # Systolic still performs all M*N*K MACs, but only the non-zero*non-zero
    # ones are algorithmically meaningful -- reporting both clarifies the
    # utilization story.
    useful_macs: int = 0
    dense_macs: int = 0

    utilization: float = 0.0         # useful_macs / (total_pes * total_cycles)
    dense_utilization: float = 0.0   # dense_macs / (total_pes * total_cycles)

    dataflow: str = "WS_systolic"

    def runtime_us(self, clock_freq_mhz: float) -> float:
        return self.total_cycles / clock_freq_mhz

    def summary(self, clock_freq_mhz: float = None) -> str:
        lines = []
        lines.append(f"Systolic {self.rows}x{self.cols}  M={self.M} N={self.N} K={self.K}")
        lines.append(f"  Tiles   : {self.num_tiles} "
                     f"(K:{self.tiles_along_k} x N:{self.tiles_along_n})")
        lines.append(f"  Cycles  : load={self.loading_cycles}  "
                     f"compute={self.compute_cycles}  drain={self.drain_cycles}  "
                     f"TOTAL={self.total_cycles}")
        lines.append(f"  Util    : useful={self.utilization:.3f}  "
                     f"dense={self.dense_utilization:.3f}")
        if clock_freq_mhz is not None:
            lines.append(f"  Runtime : {self.runtime_us(clock_freq_mhz):.2f} us "
                         f"@ {clock_freq_mhz} MHz")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "arch": f"systolic_{self.rows}x{self.cols}",
            "M": self.M, "N": self.N, "K": self.K,
            "num_tiles": self.num_tiles,
            "loading_cycles": self.loading_cycles,
            "compute_cycles": self.compute_cycles,
            "drain_cycles": self.drain_cycles,
            "total_cycles": self.total_cycles,
            "useful_macs": self.useful_macs,
            "dense_macs": self.dense_macs,
            "utilization": self.utilization,
            "dense_utilization": self.dense_utilization,
        }


class SystolicSimulator:
    def __init__(self, config: SystolicConfig):
        config.validate()
        self.cfg = config

    def run_gemm(self, MK: np.ndarray, KN: np.ndarray) -> SystolicStats:
        assert MK.ndim == 2 and KN.ndim == 2
        M, K = MK.shape
        K2, N = KN.shape
        assert K == K2

        rows, cols = self.cfg.rows, self.cfg.cols

        tiles_k = math.ceil(K / rows)
        tiles_n = math.ceil(N / cols)
        num_tiles = tiles_k * tiles_n

        # Per-tile cycle counts. No sparsity support => every tile pays the
        # same regardless of how many zeros it holds.
        load_per_tile    = rows
        compute_per_tile = M + cols - 1
        drain_per_tile   = rows - 1

        s = SystolicStats(
            M=M, N=N, K=K,
            rows=rows, cols=cols,
            total_pes=self.cfg.total_pes,
            num_tiles=num_tiles,
            tiles_along_k=tiles_k,
            tiles_along_n=tiles_n,
            loading_cycles = num_tiles * load_per_tile,
            compute_cycles = num_tiles * compute_per_tile,
            drain_cycles   = num_tiles * drain_per_tile,
            dense_macs     = M * N * K,
        )
        s.total_cycles = s.loading_cycles + s.compute_cycles + s.drain_cycles

        # Useful MACs: count (m, k, n) triples where MK[m,k] != 0 AND KN[k,n] != 0.
        # Efficient formulation: for each k, (# nonzero in MK col k) *
        # (# nonzero in KN row k).
        mk_col_popcount = (MK != 0).sum(axis=0)     # (K,)
        kn_row_popcount = (KN != 0).sum(axis=1)     # (K,)
        s.useful_macs = int((mk_col_popcount * kn_row_popcount).sum())

        denom = s.total_pes * s.total_cycles
        if denom > 0:
            s.utilization = s.useful_macs / denom
            s.dense_utilization = s.dense_macs / denom

        return s
