#!/usr/bin/env bash
# Measure energy efficiency (GFLOPS/W) for both kernels across T2 synthetic matrices.
# Requires nvidia-smi and a GPU. Run in a standalone terminal (not VS Code / Claude Bash).
# Usage: ./measure_power.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-data}"
RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"
OUTPUT_CSV="${RESULTS_DIR}/power_efficiency.csv"

# Repeat each kernel run N_REPS times under a single nvidia-smi session.
# This extends the measurement window so 10ms samples capture the kernel
# in steady-state rather than catching only 1-3 samples per run.
N_REPS=10

echo "kernel,pattern,sparsity,kernel_ms,gflops,avg_power_W,gflops_per_W" > "$OUTPUT_CSV"

run_and_measure() {
    local kernel="$1"
    local a_file="$2"
    local b_file="$3"
    local pattern="$4"
    local sparsity="$5"
    local out_file="${RESULTS_DIR}/pwr_${kernel}_${pattern}_s${sparsity}.npz"
    local power_log="${RESULTS_DIR}/power_raw_${kernel}_${pattern}_s${sparsity}.log"
    local kernel_log="${RESULTS_DIR}/power_kern_${kernel}_${pattern}_s${sparsity}.log"
    local tmp_out="/tmp/pwr_discard_$$.npz"

    # Sample GPU power every 10 ms (was 100 ms — too coarse for sub-100ms kernels).
    nvidia-smi --query-gpu=power.draw --format=csv,noheader --loop-ms=10 > "$power_log" &
    local NSMI_PID=$!

    # First run: output saved to $out_file for correctness archiving.
    local exit_code=0
    ./"$kernel" "$a_file" "$b_file" "$out_file" > "$kernel_log" 2>&1 || exit_code=$?

    # Repeat N_REPS-1 more times to keep the GPU active long enough for stable
    # power sampling. Output discarded; errors tolerated (already confirmed above).
    if [ $exit_code -eq 0 ]; then
        for rep in $(seq 2 $N_REPS); do
            ./"$kernel" "$a_file" "$b_file" "$tmp_out" >> "$kernel_log" 2>&1 || true
        done
    fi

    # Stop power sampling immediately after all runs complete.
    kill "$NSMI_PID" 2>/dev/null
    wait "$NSMI_PID" 2>/dev/null
    rm -f "$tmp_out"

    if [ $exit_code -ne 0 ]; then
        printf "SKIP  %-16s %s s%s (kernel exited %d)\n" "$kernel" "$pattern" "$sparsity" "$exit_code"
        return
    fi

    # Parse kernel_ms and GFLOPS from the last run (fully warmed-up, no driver init).
    local kernel_ms gflops
    kernel_ms=$(grep -o 'kernel=[0-9.]*ms' "$kernel_log" | tail -1 | grep -o '[0-9.]*' || echo "")
    gflops=$(grep -o '[0-9.]* GFLOPS' "$kernel_log" | tail -1 | awk '{print $1}' || echo "")

    # Compute mean power over all samples, stripping " W" suffix and discarding empty lines.
    local avg_power
    avg_power=$(sed 's/ W//' "$power_log" \
        | grep -E '^[0-9]' \
        | awk '{s+=$1; n++} END {if(n>0) printf "%.2f", s/n; else print "N/A"}')

    # GFLOPS/W.
    local gflops_per_w="N/A"
    if [ -n "$gflops" ] && [ "$avg_power" != "N/A" ] && [ "$avg_power" != "0.00" ]; then
        gflops_per_w=$(awk "BEGIN {printf \"%.4f\", ${gflops} / ${avg_power}}")
    fi

    printf "POWER %-16s %s s%s: %.2f GFLOPS / %s W = %s GFLOPS/W\n" \
        "$kernel" "$pattern" "$sparsity" "${gflops:-0}" "$avg_power" "$gflops_per_w"

    echo "${kernel},${pattern},${sparsity},${kernel_ms:-},${gflops:-},${avg_power},${gflops_per_w}" \
        >> "$OUTPUT_CSV"
}

# Warm up GPU before measurements so power is at steady-state.
echo "Warming up GPU..."
./env_check > /dev/null

echo ""
for S in 50 70 90; do
    A="${DATA_DIR}/T2-uniform-s${S}_A.npz"
    B="${DATA_DIR}/T2-uniform-s${S}_B.npz"
    if [ ! -f "$A" ] || [ ! -f "$B" ]; then
        echo "SKIP: T2-uniform-s${S} not found (run: python3 master_check.py --prepare --tier 2)"
        continue
    fi
    for KERNEL in gpu_baseline naive_kernel; do
        run_and_measure "$KERNEL" "$A" "$B" "uniform" "$S"
    done
done

for S in 70 90; do
    A="${DATA_DIR}/T2-powerlaw-s${S}_A.npz"
    B="${DATA_DIR}/T2-powerlaw-s${S}_B.npz"
    if [ ! -f "$A" ] || [ ! -f "$B" ]; then
        echo "SKIP: T2-powerlaw-s${S} not found (run: python3 master_check.py --prepare --tier 2)"
        continue
    fi
    for KERNEL in gpu_baseline naive_kernel; do
        run_and_measure "$KERNEL" "$A" "$B" "powerlaw" "$S"
    done
done

echo ""
echo "Results written to $OUTPUT_CSV"
