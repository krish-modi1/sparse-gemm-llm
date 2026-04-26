#!/usr/bin/env bash
# Batch runner: runs both kernels over all (model, layer_pair, sparsity) combos.
# Uses paired layers for SpGEMM so A and B are distinct weight matrices.
# Expects matrices in DATA_DIR: {model}_{tag}_layer{N}_s{S}.npz  (Person 5 naming).
# Usage: ./run_all.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-data}"
RESULTS_DIR="results"
LOG="$RESULTS_DIR/validation.log"
mkdir -p "$RESULTS_DIR"
> "$LOG"

MODELS=(vit_base gpt2_small)        # tinyllama: CARC only

# Layer pairs: LAYERS_A[i] × LAYERS_B[i].  Consecutive layers within the same
# model tend to have matching inner dimensions for a valid SpGEMM.
LAYERS_A=(0  6)
LAYERS_B=(6 11)

SPARSITIES=(50 70 90)
KERNELS=(gpu_baseline naive_kernel)

PASS=0; FAIL=0; SKIP=0

for MODEL in "${MODELS[@]}"; do
    for i in "${!LAYERS_A[@]}"; do
        LA="${LAYERS_A[$i]}"
        LB="${LAYERS_B[$i]}"
        for S in "${SPARSITIES[@]}"; do
            # Find the .npz files for both layers; naming: <model>_<tag>_layer<N>_s<S>.npz
            A=$(ls "${DATA_DIR}/${MODEL}_"*"_layer${LA}_s${S}.npz" 2>/dev/null | head -1)
            B=$(ls "${DATA_DIR}/${MODEL}_"*"_layer${LB}_s${S}.npz" 2>/dev/null | head -1)

            if [ -z "$A" ] || [ -z "$B" ]; then
                echo "SKIP  ${MODEL} layer${LA}×layer${LB} s${S}: file(s) not found" | tee -a "$LOG"
                SKIP=$((SKIP+1))
                continue
            fi

            # Generate reference once per (model, layer pair, sparsity)
            REF="${RESULTS_DIR}/ref_${MODEL}_l${LA}xl${LB}_s${S}.npz"
            if [ ! -f "$REF" ]; then
                python3 correctness_check.py ref "$A" "$B" "$REF" 2>/dev/null
            fi

            for K in "${KERNELS[@]}"; do
                OUT="${RESULTS_DIR}/${K}_${MODEL}_l${LA}xl${LB}_s${S}.npz"
                KLOG="${RESULTS_DIR}/${K}_${MODEL}_l${LA}xl${LB}_s${S}.log"

                if ./"$K" "$A" "$B" "$OUT" > "$KLOG" 2>&1; then
                    CHECK=$(python3 correctness_check.py check "$OUT" "$REF" 2>&1)
                    STATUS=$(echo "$CHECK" | grep -o 'PASS\|FAIL' | tail -1)
                    echo "$STATUS  $K  ${MODEL} layer${LA}×layer${LB} s${S}  $CHECK" | tee -a "$LOG"
                    [ "$STATUS" = "PASS" ] && PASS=$((PASS+1)) || FAIL=$((FAIL+1))
                else
                    echo "CRASH $K  ${MODEL} layer${LA}×layer${LB} s${S}" | tee -a "$LOG"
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
