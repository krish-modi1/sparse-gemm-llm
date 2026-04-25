#!/usr/bin/env bash
# Profile naive_kernel with Nsight Compute.
# Run on CARC where ncu profiling permissions are enabled.
# If ncu fails with ERR_NVGPUCTRPERM, email hpc@usc.edu:
#   "Please set NVreg_RestrictProfilingToAdminUsers=0 for job <jobid>"
# Usage: ./profile_naive.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-data}"
OUT_DIR="profile"
mkdir -p "$OUT_DIR"

METRICS="sm__warps_active.avg.pct_of_peak_sustained_active,\
smsp__thread_inst_executed_per_inst_executed.ratio,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_sector_hit_rate.pct,\
smsp__pcsamp_warps_issue_stalled_long_scoreboard.ratio,\
gpu__time_duration.sum"

for S in 50 70 90; do
    for PATTERN in uniform powerlaw; do
        # T2 (1024×1024) synthetic data — same files as master_check.py --prepare --tier 2
        A="${DATA_DIR}/T2-${PATTERN}-s${S}_A.npz"
        B="${DATA_DIR}/T2-${PATTERN}-s${S}_B.npz"
        if [ ! -f "$A" ] || [ ! -f "$B" ]; then
            echo "WARNING: T2-${PATTERN}-s${S} not found, skipping (run: python3 master_check.py --prepare --tier 2)"
            continue
        fi
        echo "Profiling naive kernel: pattern=${PATTERN} sparsity=${S}%..."
        ncu --metrics "$METRICS" \
            --section WarpStateStats \
            --section SourceCounters \
            --csv \
            --log-file "${OUT_DIR}/naive_${PATTERN}_s${S}.csv" \
            --target-processes all \
            ./naive_kernel "$A" "$B" /tmp/naive_out_${PATTERN}_s${S}.npz \
        || { echo "ERROR: ncu failed for ${PATTERN}-s${S} (check ERR_NVGPUCTRPERM above)"; }
    done
done

echo "Naive kernel profiles written to ${OUT_DIR}/"
