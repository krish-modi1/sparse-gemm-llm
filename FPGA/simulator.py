"""
SIGMA cycle-accurate simulator (weight-stationary / N-sta, M-str only).

Mapping model
-------------
KN is the stationary matrix. We gather the positions of all non-zeros in KN,
optionally filtered to only those with at least one matching non-zero in the
corresponding column of MK (the stationary' bitmap step from Sec. IV-E,
Fig. 5 of the paper). These useful stationary non-zeros are packed into
Flex-DPEs up to `mults_per_flex_dpe` per tile; a Flex-DPU is the contiguous
set of Flex-DPEs allocated to this GEMM.

Folding
-------
If the number of useful stationary non-zeros exceeds total_PEs, the KN
matrix is partitioned into multiple folds. Each fold holds up to total_PEs
non-zeros; MK is streamed against each fold independently and partial sums
are accumulated in the output SRAM across folds.

Cycle model (per fold)
----------------------
Loading : ceil(n_stat_in_fold / total_input_bw)            [not overlapped]
Streaming : ceil(useful_streaming_elements / total_input_bw) + pipeline fill
            (approximated as useful_streaming / total_input_bw ; overlaps
             with multiply + FAN reduction)
Add : log2(mults_per_flex_dpe) cycles for the final FAN drain
      [not overlapped with next fold's compute]

Total = sum over folds of (Loading + Streaming + Add)

Useful streaming elements
-------------------------
An element MK[m, k] is "sent" if, within the current fold, there exists at
least one KN[k, n] that is mapped. Zero-valued MK[m, k] may still be sent
when at least one of its columns has a mapped stationary non-zero and the
element itself is non-zero; zeros in MK are skipped (per Sec. III-C, the
stationary side gets 100% utilization but the streaming side may carry
zeros only when *needed for correctness of the row*; we take the more
favorable interpretation and skip zero streaming elements, which matches
the expected behaviour of a bitmap-gated distribution network).
"""

from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np

from config import SigmaConfig
from stats import GemmStats, FoldStats


class SigmaSimulator:
    def __init__(self, config: SigmaConfig):
        config.validate()
        self.cfg = config

    # =====================================================================
    # Public API
    # =====================================================================

    def run_gemm(self, MK: np.ndarray, KN: np.ndarray) -> GemmStats:
        """
        Simulate MK (M x K) * KN (K x N) on SIGMA.

        Inputs are dense numpy arrays; sparsity is detected by != 0.
        Returns a fully populated GemmStats.
        """
        assert MK.ndim == 2 and KN.ndim == 2, "MK and KN must be 2D"
        M, K = MK.shape
        K2, N = KN.shape
        assert K == K2, f"Inner dims must match: MK is {MK.shape}, KN is {KN.shape}"

        stats = GemmStats(
            M=M, N=N, K=K,
            mk_nnz=int(np.count_nonzero(MK)),
            kn_nnz=int(np.count_nonzero(KN)),
            total_pes=self.cfg.total_pes,
            dense_macs=M * N * K,
            dataflow="N_sta_M_str",
            scheduling_policy=self.cfg.scheduling_policy,
        )

        # 1. Determine useful stationary non-zeros (stationary' bitmap).
        useful_kn_mask = self._useful_stationary_mask(MK, KN)
        # Ordering policy controls fold composition (and therefore load balance).
        k_idx, n_idx = np.nonzero(useful_kn_mask)
        order = self._build_stationary_order(k_idx, n_idx, K)
        stat_k = k_idx[order]
        stat_n = n_idx[order]
        stats.n_stat_total = int(stat_k.size)

        if stats.n_stat_total == 0:
            # Degenerate: no work. Still pay nothing.
            self._finalize_efficiencies(stats)
            self._accumulate_energy(stats, streaming_elements=0)
            return stats

        # 2. Partition into folds, each holding up to total_PEs stationary nnz.
        total_pes = self.cfg.total_pes
        fold_slices = self._make_fold_slices(stats.n_stat_total, total_pes)
        stats.num_folds = len(fold_slices)

        # Precompute for efficiency: non-zero mask of MK for each k.
        # For each fold, we need: which (m, k) streaming elements are actually
        # sent. An (m, k) is sent iff MK[m, k] != 0 AND k is referenced by
        # at least one stationary entry in the current fold.
        mk_nonzero = (MK != 0)
        mk_col_popcount = mk_nonzero.sum(axis=0)  # (K,) non-zero count per column

        total_useful_macs = 0
        total_streaming_elements = 0
        pe_assignment_hist = np.zeros(total_pes, dtype=np.int64)

        for fold_id, (start, end) in enumerate(fold_slices):
            fold_k = stat_k[start:end]
            fold_n = stat_n[start:end]
            n_stat_fold = int(fold_k.size)
            # Track work assignment per PE slot in this fold.
            fold_len = end - start
            if fold_len > 0:
                slots = np.arange(fold_len, dtype=np.int64) % total_pes
                pe_assignment_hist += np.bincount(slots, minlength=total_pes)

            # k-indices touched by this fold (unique).
            # Any MK[m, k] with k in this set is potentially streamed.
            fold_k_set = np.unique(fold_k)

            # Useful streaming elements: non-zeros in MK columns indexed by fold_k_set.
            streaming_elements = int(mk_col_popcount[fold_k_set].sum())

            # Useful MACs for this fold: each stationary (k, n) contributes
            # (# non-zeros in MK column k) MACs. Summing over the fold:
            useful_macs_fold = int(mk_col_popcount[fold_k].sum())

            # --- Cycle counts for this fold ---
            load_cyc = math.ceil(n_stat_fold / self.cfg.total_input_bw)

            # Streaming latency. We model it as the bandwidth-limited time to
            # push all useful streaming elements through the distribution
            # network. Pipeline fill = distribution_latency + multiply_latency.
            k_dispersion = self._k_dispersion(fold_k, K)
            eff_bw = self._effective_input_bw(k_dispersion)
            stream_cyc = (
                math.ceil(streaming_elements / eff_bw)
                + self.cfg.distribution_latency
                + self.cfg.multiply_latency
            )
            # FAN reduction drain for the final accumulation of this fold.
            add_cyc = int(math.log2(self.cfg.mults_per_flex_dpe))

            # Active Flex-DPEs this fold = ceil(n_stat_fold / mults_per_dpe)
            flex_dpes_used = math.ceil(n_stat_fold / self.cfg.mults_per_flex_dpe)

            stats.loading_cycles += load_cyc
            stats.streaming_cycles += stream_cyc
            stats.add_cycles += add_cyc

            total_useful_macs += useful_macs_fold
            total_streaming_elements += streaming_elements

            if self.cfg.collect_per_fold_trace:
                stats.per_fold.append(FoldStats(
                    fold_id=fold_id,
                    n_stat_mapped=n_stat_fold,
                    flex_dpes_used=flex_dpes_used,
                    loading_cycles=load_cyc,
                    streaming_cycles=stream_cyc,
                    add_cycles=add_cyc,
                    useful_macs=useful_macs_fold,
                    streaming_elements_sent=streaming_elements,
                    effective_input_bw=eff_bw,
                    k_dispersion=k_dispersion,
                ))

        stats.total_cycles = (
            stats.loading_cycles + stats.streaming_cycles + stats.add_cycles
        )
        stats.useful_macs = total_useful_macs

        self._finalize_efficiencies(stats)
        self._finalize_scheduling_metrics(stats, pe_assignment_hist)
        self._accumulate_energy(stats, streaming_elements=total_streaming_elements)
        return stats

    # =====================================================================
    # Internals
    # =====================================================================

    def _useful_stationary_mask(
        self, MK: np.ndarray, KN: np.ndarray
    ) -> np.ndarray:
        """
        Return a (K, N) boolean mask marking KN non-zeros that are 'useful',
        i.e., their k-row of MK has at least one non-zero.

        This is the `stationary' = stationary_bitmap AND row_OR(streaming)`
        step from Fig. 5. When filter_useless_stationary is False, we simply
        return (KN != 0).
        """
        kn_nonzero = (KN != 0)
        if not self.cfg.filter_useless_stationary:
            return kn_nonzero

        # row_OR over streaming bitmap: for each k, is any MK[m, k] non-zero?
        k_active = (MK != 0).any(axis=0)  # shape (K,)
        # Broadcast: keep KN[k, n] only if k_active[k].
        return kn_nonzero & k_active[:, None]

    @staticmethod
    def _make_fold_slices(n_stat: int, cap: int) -> List[Tuple[int, int]]:
        """Partition n_stat stationary entries into contiguous [start, end)
        ranges of size <= cap."""
        slices = []
        start = 0
        while start < n_stat:
            end = min(start + cap, n_stat)
            slices.append((start, end))
            start = end
        return slices

    def _build_stationary_order(
        self, k_idx: np.ndarray, n_idx: np.ndarray, K: int
    ) -> np.ndarray:
        # Existing mapping used by the teammate: group by output column.
        if self.cfg.scheduling_policy == "contiguous_n":
            return np.lexsort((k_idx, n_idx))  # primary sort = n, secondary = k

        # Balance-by-k-density heuristic:
        # spread heavy-k entries across columns before fold slicing.
        if self.cfg.scheduling_policy == "balanced_k_density":
            k_pop = np.bincount(k_idx, minlength=K)
            return np.lexsort((n_idx, -k_pop[k_idx]))

        # Defensive fallback (should be unreachable due to config.validate()).
        return np.lexsort((k_idx, n_idx))

    def _k_dispersion(self, fold_k: np.ndarray, K: int) -> float:
        if fold_k.size == 0:
            return 0.0
        counts = np.bincount(fold_k, minlength=K).astype(np.float64)
        mean = float(counts.mean())
        if mean == 0.0:
            return 0.0
        cv = float(counts.std() / mean)
        # Normalize to [0, 1) for stable contention scaling.
        return cv / (1.0 + cv)

    def _effective_input_bw(self, k_dispersion: float) -> int:
        bw = float(self.cfg.total_input_bw)
        if self.cfg.contention_coeff <= 0.0:
            return max(1, int(round(bw)))
        penalty = self.cfg.contention_coeff * k_dispersion
        penalty = min(max(penalty, 0.0), 1.0)
        ratio = max(self.cfg.min_contention_bw_ratio, 1.0 - penalty)
        return max(1, int(math.floor(bw * ratio)))

    def _finalize_efficiencies(self, s: GemmStats) -> None:
        mapped_slots = max(s.num_folds * self.cfg.total_pes, 1)
        # stat_util: useful stationary nnz / PE slots that held stationary data
        # (summed across folds). Fully packed folds + possibly one partial fold.
        # For fair comparison to the paper's definition we use:
        #   (n_stat_total) / (sum of fold capacities actually used)
        used_capacity = 0
        remaining = s.n_stat_total
        while remaining > 0:
            chunk = min(remaining, self.cfg.total_pes)
            used_capacity += self.cfg.total_pes  # full tile allocated
            remaining -= chunk
        s.stationary_utilization = (
            s.n_stat_total / used_capacity if used_capacity else 0.0
        )

        if s.streaming_cycles > 0:
            s.compute_efficiency = s.useful_macs / (
                s.streaming_cycles * self.cfg.total_pes
            )
        if s.total_cycles > 0:
            s.overall_efficiency = s.useful_macs / (
                s.total_cycles * self.cfg.total_pes
            )

    def _finalize_scheduling_metrics(self, s: GemmStats, pe_assignment_hist: np.ndarray) -> None:
        total_assigned = int(pe_assignment_hist.sum())
        if total_assigned <= 0:
            s.pe_work_imbalance = 0.0
            s.scheduling_efficiency = 0.0
            return
        mean = float(pe_assignment_hist.mean())
        if mean > 0.0:
            s.pe_work_imbalance = float(pe_assignment_hist.std() / mean)
        # Convert imbalance to an intuitive [0,1] efficiency proxy.
        s.scheduling_efficiency = 1.0 / (1.0 + s.pe_work_imbalance)

    def _accumulate_energy(self, s: GemmStats, streaming_elements: int) -> None:
        """Placeholder energy accounting. Numbers are NOT calibrated.

        DRAM traffic (s.dram_reads / s.dram_writes) is expected to be filled
        in by the outer ML-workload driver (per-layer tiling, weight reload,
        activation spill, etc.). This function honors whatever is already
        there and just adds the pJ contribution.
        """
        e = self.cfg.energy

        # MAC energy
        s.energy_mac_pj = s.useful_macs * e.mac_pj

        # SRAM traffic: read streaming MK elements + read stationary KN nnz
        #               + write final outputs (M*N). Accumulate counters so
        #               callers / the ML layer can inspect them.
        s.sram_reads += streaming_elements + s.n_stat_total
        s.sram_writes += s.M * s.N
        s.energy_sram_pj = (
            s.sram_reads * e.sram_read_pj
            + s.sram_writes * e.sram_write_pj
        )

        # DRAM energy: driven by externally-set counters (see nextsteps.md).
        s.energy_dram_pj = (
            s.dram_reads * e.dram_read_pj
            + s.dram_writes * e.dram_write_pj
        )

        # Interconnect: Benes traversal ~ 2*log2(N)+1 stages, one switch
        # activation per stage per element. Approximate with total_input_bw
        # pipe width.
        benes_stages = 2 * int(math.log2(max(self.cfg.total_input_bw, 2))) + 1
        s.energy_interconnect_pj = (
            (streaming_elements + s.n_stat_total) * benes_stages * e.benes_switch_pj
            + s.num_folds * e.noc_hop_pj * self.cfg.num_flex_dpes
        )

        # Reduction: each useful MAC feeds through log2(mults_per_flex_dpe)
        # adder stages on average.
        fan_depth = int(math.log2(self.cfg.mults_per_flex_dpe))
        s.energy_reduction_pj = s.useful_macs * fan_depth * e.fan_adder_pj

        # Leakage proportional to runtime.
        runtime_s = s.total_cycles / (self.cfg.clock_freq_mhz * 1e6)
        s.energy_leakage_pj = (e.leakage_mw * 1e-3) * runtime_s * 1e12

        s.energy_total_pj = (
            s.energy_mac_pj
            + s.energy_sram_pj
            + s.energy_dram_pj
            + s.energy_interconnect_pj
            + s.energy_reduction_pj
            + s.energy_leakage_pj
        )
