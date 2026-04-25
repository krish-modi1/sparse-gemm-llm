#!/usr/bin/env bash
# Profile gpu_baseline (cuSPARSE) with Nsight Compute.
# Run on CARC where ncu profiling permissions are enabled.
# If ncu fails with ERR_NVGPUCTRPERM, email hpc@usc.edu:
#   "Please set NVreg_RestrictProfilingToAdminUsers=0 for job <jobid>"
# Usage: ./profile_cusparse.sh [data_dir]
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
        A="${DATA_DIR}/T2-${PATTERN}-s${S}_A.npz"
        B="${DATA_DIR}/T2-${PATTERN}-s${S}_B.npz"
        if [ ! -f "$A" ] || [ ! -f "$B" ]; then
            echo "WARNING: T2-${PATTERN}-s${S} not found, skipping (run: python3 master_check.py --prepare --tier 2)"
            continue
        fi
        echo "Profiling cuSPARSE: pattern=${PATTERN} sparsity=${S}%..."
        ncu --metrics "$METRICS" \
            --csv \
            --log-file "${OUT_DIR}/cusparse_${PATTERN}_s${S}.csv" \
            --target-processes all \
            ./gpu_baseline "$A" "$B" /tmp/cusparse_out_${PATTERN}_s${S}.npz \
        || { echo "ERROR: ncu failed for ${PATTERN}-s${S} (check ERR_NVGPUCTRPERM above)"; }
    done
done

echo "cuSPARSE profiles written to ${OUT_DIR}/"
