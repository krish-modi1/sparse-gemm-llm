#!/usr/bin/env bash
# Batch runner: runs both kernels over all (model, layer, sparsity) combos.
# Expects matrices in DATA_DIR following Person 5 / gen_synthetic_csr.py naming.
# Usage: ./run_all.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-data}"
RESULTS_DIR="results"
LOG="$RESULTS_DIR/validation.log"
mkdir -p "$RESULTS_DIR"
> "$LOG"

MODELS=(vit_base gpt2_small)        # tinyllama: CARC only
LAYERS=(0 6 11)
SPARSITIES=(50 70 90)
KERNELS=(gpu_baseline naive_kernel)

PASS=0; FAIL=0; SKIP=0

for MODEL in "${MODELS[@]}"; do
    for LAYER in "${LAYERS[@]}"; do
        for S in "${SPARSITIES[@]}"; do
            # Find the .npz file; naming: <model>_<tag>_layer<N>_s<S>.npz
            A=$(ls "${DATA_DIR}/${MODEL}_"*"_layer${LAYER}_s${S}.npz" 2>/dev/null | head -1)
            if [ -z "$A" ]; then
                echo "SKIP  ${MODEL} layer${LAYER} s${S}: file not found" | tee -a "$LOG"
                SKIP=$((SKIP+1))
                continue
            fi

            # Generate reference once per (model, layer, sparsity)
            REF="${RESULTS_DIR}/ref_${MODEL}_l${LAYER}_s${S}.npz"
            if [ ! -f "$REF" ]; then
                python3 correctness_check.py ref "$A" "$A" "$REF" 2>/dev/null
            fi

            for K in "${KERNELS[@]}"; do
                OUT="${RESULTS_DIR}/${K}_${MODEL}_l${LAYER}_s${S}.npz"
                KLOG="${RESULTS_DIR}/${K}_${MODEL}_l${LAYER}_s${S}.log"

                if ./"$K" "$A" "$A" "$OUT" > "$KLOG" 2>&1; then
                    CHECK=$(python3 correctness_check.py check "$OUT" "$REF" 2>&1)
                    STATUS=$(echo "$CHECK" | grep -o 'PASS\|FAIL' | tail -1)
                    echo "$STATUS  $K  ${MODEL} layer${LAYER} s${S}  $CHECK" | tee -a "$LOG"
                    [ "$STATUS" = "PASS" ] && PASS=$((PASS+1)) || FAIL=$((FAIL+1))
                else
                    echo "CRASH $K  ${MODEL} layer${LAYER} s${S}" | tee -a "$LOG"
                    FAIL=$((FAIL+1))
                fi
            done
        done
    done
done

echo ""
echo "────────────────────────────────────"
echo "PASS=$PASS  FAIL=$FAIL  SKIP=$SKIP"
echo "Full log: $LOG"

[ "$FAIL" -eq 0 ]
