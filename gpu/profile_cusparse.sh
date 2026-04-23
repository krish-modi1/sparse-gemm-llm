#!/usr/bin/env bash
# Profile gpu_baseline (cuSPARSE) with Nsight Compute.
# Run on CARC where ncu profiling permissions are enabled.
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
        # Prefer real model data from Person 5 (768×768 ViT); fall back to T2 synthetic.
        A=$(ls "${DATA_DIR}/vit_base_"*"_s${S}.npz" 2>/dev/null | head -1)
        if [ -z "$A" ]; then
            A="${DATA_DIR}/T2-${PATTERN}-s${S}_A.npz"
        fi
        if [ ! -f "$A" ]; then
            echo "WARNING: no matrix for pattern=${PATTERN} s=${S}, skipping (run: python3 master_check.py --prepare --tier 2)"
            continue
        fi
        echo "Profiling cuSPARSE: pattern=${PATTERN} sparsity=${S}% (${A})..."
        ncu --metrics "$METRICS" \
            --csv \
            --log-file "${OUT_DIR}/cusparse_${PATTERN}_s${S}.csv" \
            --target-processes all \
            ./gpu_baseline "$A" "$A" /tmp/cusparse_out_${PATTERN}_s${S}.npz
    done
done

echo "cuSPARSE profiles written to ${OUT_DIR}/"
