"""
Hand-computed sanity tests for the SIGMA simulator.

These cases are small enough to reason about on paper so we can verify
the cycle accounting is internally consistent.
"""

import math
import numpy as np
from config import SigmaConfig
from simulator import SigmaSimulator


def test_tiny_dense_single_fold():
    """
    4x4x4 dense GEMM on a tiny SIGMA: 2 Flex-DPEs of size 4 (8 PEs total).
    BW = 4 elements/cycle.

    N_stat = nnz(KN) = 16  -> 2 folds of 8 each.
    Per fold:
      load_cyc = ceil(8/4) = 2
      streaming_elements = 4*4 = 16 (all MK non-zeros, since fold touches all k's)
      stream_cyc = 16/4 + 1 + 1 = 6
      add_cyc = log2(4) = 2
    Total = 2 * (2 + 6 + 2) = 20 cycles.
    Useful MACs = 4*4*4 = 64.
    """
    cfg = SigmaConfig(
        num_flex_dpes=2,
        mults_per_flex_dpe=4,
        total_input_bw=4,
        filter_useless_stationary=True,
    )
    sim = SigmaSimulator(cfg)

    MK = np.ones((4, 4), dtype=np.float32)
    KN = np.ones((4, 4), dtype=np.float32)
    s = sim.run_gemm(MK, KN)

    assert s.n_stat_total == 16, s.n_stat_total
    assert s.num_folds == 2, s.num_folds
    assert s.loading_cycles == 4, s.loading_cycles        # 2 folds * 2 cyc
    assert s.streaming_cycles == 12, s.streaming_cycles    # 2 folds * 6 cyc
    assert s.add_cycles == 4, s.add_cycles                 # 2 folds * 2 cyc
    assert s.total_cycles == 20, s.total_cycles
    assert s.useful_macs == 64, s.useful_macs
    print("PASS test_tiny_dense_single_fold")


def test_sparsity_filtering():
    """
    If a column of MK is all-zero, the corresponding row of KN non-zeros
    should be excluded from N_stat when filter_useless_stationary=True.

    MK:  row 0 nonzero, MK[:, 2] all zero
    KN:  KN[2, :] = all ones (but these are useless; no MK[m, 2] is nonzero)

    Expected: KN[2, :] contributes 0 to n_stat_total.
    """
    cfg = SigmaConfig(
        num_flex_dpes=4,
        mults_per_flex_dpe=4,
        total_input_bw=4,
        filter_useless_stationary=True,
    )
    sim = SigmaSimulator(cfg)

    MK = np.ones((2, 4), dtype=np.float32)
    MK[:, 2] = 0.0          # zero out column k=2
    KN = np.ones((4, 4), dtype=np.float32)

    s = sim.run_gemm(MK, KN)
    # KN had 16 nonzeros; 4 of them (row k=2) are filtered out.
    assert s.n_stat_total == 12, s.n_stat_total
    # Useful MACs: every (k,n) in KN except k=2 contributes (# nonzero MK[:, k])
    # = 2 per column. 12 * 2 = 24.
    assert s.useful_macs == 24, s.useful_macs
    print("PASS test_sparsity_filtering")


def test_no_filtering_matches_nnz():
    """With filter_useless_stationary=False, n_stat_total == nnz(KN)."""
    cfg = SigmaConfig(
        num_flex_dpes=4, mults_per_flex_dpe=4, total_input_bw=4,
        filter_useless_stationary=False,
    )
    sim = SigmaSimulator(cfg)

    MK = np.ones((2, 4), dtype=np.float32)
    MK[:, 2] = 0.0
    KN = np.ones((4, 4), dtype=np.float32)

    s = sim.run_gemm(MK, KN)
    assert s.n_stat_total == 16
    print("PASS test_no_filtering_matches_nnz")


def test_single_fold_fits():
    """
    Small enough to fit in one fold: M=N=K=4, 16 PEs in one Flex-DPE-16.
    N_stat = 16, total_PEs = 16 -> exactly 1 fold, no folding overhead.
    """
    cfg = SigmaConfig(
        num_flex_dpes=1, mults_per_flex_dpe=16, total_input_bw=4,
    )
    sim = SigmaSimulator(cfg)
    MK = np.ones((4, 4), dtype=np.float32)
    KN = np.ones((4, 4), dtype=np.float32)
    s = sim.run_gemm(MK, KN)
    assert s.num_folds == 1
    # load = ceil(16/4) = 4
    # stream = ceil(16/4) + 1 + 1 = 6
    # add = log2(16) = 4
    # total = 14
    assert s.loading_cycles == 4
    assert s.streaming_cycles == 6
    assert s.add_cycles == 4
    assert s.total_cycles == 14
    print("PASS test_single_fold_fits")


def test_zero_kn():
    """If KN is entirely zero, no work."""
    cfg = SigmaConfig(num_flex_dpes=2, mults_per_flex_dpe=4, total_input_bw=4)
    sim = SigmaSimulator(cfg)
    MK = np.ones((4, 4), dtype=np.float32)
    KN = np.zeros((4, 4), dtype=np.float32)
    s = sim.run_gemm(MK, KN)
    assert s.n_stat_total == 0
    assert s.total_cycles == 0
    assert s.useful_macs == 0
    print("PASS test_zero_kn")


def test_power_of_two_assertion():
    """mults_per_flex_dpe must be power of 2 for FAN."""
    cfg = SigmaConfig(num_flex_dpes=2, mults_per_flex_dpe=3, total_input_bw=4)
    try:
        SigmaSimulator(cfg)
    except AssertionError:
        print("PASS test_power_of_two_assertion")
        return
    raise RuntimeError("Expected assertion for non-power-of-2 mults_per_flex_dpe")


def test_systolic_tile_count():
    """
    Systolic 4x4, GEMM M=8, K=8, N=8.
    tiles_k = ceil(8/4) = 2, tiles_n = ceil(8/4) = 2, num_tiles = 4.
    Per tile: load=4, compute=8+4-1=11, drain=4-1=3. Total per tile=18.
    Total = 4 * 18 = 72.
    """
    from systolic import SystolicConfig, SystolicSimulator
    cfg = SystolicConfig(rows=4, cols=4)
    sim = SystolicSimulator(cfg)
    MK = np.ones((8, 8), dtype=np.float32)
    KN = np.ones((8, 8), dtype=np.float32)
    s = sim.run_gemm(MK, KN)
    assert s.num_tiles == 4, s.num_tiles
    assert s.loading_cycles == 16, s.loading_cycles
    assert s.compute_cycles == 44, s.compute_cycles
    assert s.drain_cycles == 12, s.drain_cycles
    assert s.total_cycles == 72, s.total_cycles
    assert s.useful_macs == 8 * 8 * 8
    print("PASS test_systolic_tile_count")


def test_systolic_zero_weights_still_cost_cycles():
    """No sparsity support: zero weights still take the same cycles as ones."""
    from systolic import SystolicConfig, SystolicSimulator
    cfg = SystolicConfig(rows=4, cols=4)
    sim = SystolicSimulator(cfg)
    MK = np.ones((4, 4), dtype=np.float32)
    KN_dense = np.ones((4, 4), dtype=np.float32)
    KN_sparse = np.zeros((4, 4), dtype=np.float32)
    KN_sparse[0, 0] = 1.0  # only one non-zero

    s_dense  = sim.run_gemm(MK, KN_dense)
    s_sparse = sim.run_gemm(MK, KN_sparse)
    assert s_dense.total_cycles == s_sparse.total_cycles, (
        "Systolic must pay the same cycles regardless of weight sparsity."
    )
    assert s_sparse.useful_macs < s_dense.useful_macs
    print("PASS test_systolic_zero_weights_still_cost_cycles")


if __name__ == "__main__":
    test_tiny_dense_single_fold()
    test_sparsity_filtering()
    test_no_filtering_matches_nnz()
    test_single_fold_fits()
    test_zero_kn()
    test_power_of_two_assertion()
    test_systolic_tile_count()
    test_systolic_zero_weights_still_cost_cycles()
    print("\nAll tests passed.")
