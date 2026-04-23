#!/usr/bin/env bash
# Measure energy efficiency (GFLOPS/W) for both kernels across T2 synthetic matrices.
# Requires nvidia-smi and a GPU. Run in a standalone terminal (not VS Code / Claude Bash).
# Usage: ./measure_power.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-data}"
RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"
OUTPUT_CSV="${RESULTS_DIR}/power_efficiency.csv"

echo "kernel,pattern,sparsity,kernel_ms,gflops,avg_power_W,gflops_per_W" > "$OUTPUT_CSV"

run_and_measure() {
    local kernel="$1"
    local a_file="$2"
    local pattern="$3"
    local sparsity="$4"
    local out_file="${RESULTS_DIR}/pwr_${kernel}_${pattern}_s${sparsity}.npz"
    local power_log="${RESULTS_DIR}/power_raw_${kernel}_${pattern}_s${sparsity}.log"
    local kernel_log="${RESULTS_DIR}/power_kern_${kernel}_${pattern}_s${sparsity}.log"

    # Sample GPU power every 100 ms in the background.
    nvidia-smi --query-gpu=power.draw --format=csv,noheader --loop-ms=100 > "$power_log" &
    local NSMI_PID=$!

    # Run the kernel; tolerate failure (SKIP instead of abort).
    local exit_code=0
    ./"$kernel" "$a_file" "$a_file" "$out_file" > "$kernel_log" 2>&1 || exit_code=$?

    # Stop sampling immediately after kernel exits.
    kill "$NSMI_PID" 2>/dev/null
    wait "$NSMI_PID" 2>/dev/null

    if [ $exit_code -ne 0 ]; then
        printf "SKIP  %-16s %s s%s (kernel exited %d)\n" "$kernel" "$pattern" "$sparsity" "$exit_code"
        return
    fi

    # Parse kernel_ms and GFLOPS from kernel stdout.
    local kernel_ms gflops
    kernel_ms=$(grep -o 'kernel=[0-9.]*ms' "$kernel_log" | grep -o '[0-9.]*' || echo "")
    gflops=$(grep -o '[0-9.]* GFLOPS' "$kernel_log" | awk '{print $1}' || echo "")

    # Compute mean power, stripping " W" suffix and discarding empty lines.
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
    if [ ! -f "$A" ]; then
        echo "SKIP: $A not found (run: python3 master_check.py --prepare --tier 2)"
        continue
    fi
    for KERNEL in gpu_baseline naive_kernel; do
        run_and_measure "$KERNEL" "$A" "uniform" "$S"
    done
done

for S in 70 90; do
    A="${DATA_DIR}/T2-powerlaw-s${S}_A.npz"
    if [ ! -f "$A" ]; then
        echo "SKIP: $A not found (run: python3 master_check.py --prepare --tier 2)"
        continue
    fi
    for KERNEL in gpu_baseline naive_kernel; do
        run_and_measure "$KERNEL" "$A" "powerlaw" "$S"
    done
done

echo ""
echo "Results written to $OUTPUT_CSV"
