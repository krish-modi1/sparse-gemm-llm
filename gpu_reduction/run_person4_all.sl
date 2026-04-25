#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=person4_all.out
#SBATCH --error=person4_all.err

module load cuda/12.4.0
mkdir -p results refs

CSV="results/person4_results.csv"
echo "test,status,max_abs_err,mean_abs_err,balanced_time_sec,notes" > "$CSV"

TESTS=(
"T0-near-dense"
"T0-near-empty"
"T0-uniform-s50"
"T0-uniform-s70"
"T0-uniform-s90"
"T1-powerlaw-s70"
"T1-powerlaw-s90"
"T1-uniform-s50"
"T1-uniform-s70"
"T1-uniform-s90"
"T2-powerlaw-s70"
"T2-powerlaw-s90"
"T2-uniform-s50"
"T2-uniform-s70"
"T2-uniform-s90"
)

for TEST in "${TESTS[@]}"; do
    A="${TEST}_A.npz"
    B="${TEST}_B.npz"
    OUT="results/${TEST}_out.npz"
    REF="refs/${TEST}_ref.npz"
    TIMEFILE="results/${TEST}_time.txt"
    CHECKFILE="results/${TEST}_check.txt"

    echo "=============================="
    echo "Running $TEST"

    if [[ ! -f "$A" || ! -f "$B" ]]; then
        echo "$TEST,MISSING_INPUT,,,,A or B file missing" >> "$CSV"
        continue
    fi

    { time ./balanced_kernel "$A" "$B" "$OUT"; } 2> "$TIMEFILE"
    EXIT_CODE=$?

    if [[ $EXIT_CODE -ne 0 || ! -f "$OUT" ]]; then
        echo "$TEST,FAILED_OR_OOM,,,,$EXIT_CODE or output missing" >> "$CSV"
        continue
    fi

    python3 correctness_check.py ref "$A" "$B" "$REF"

    python3 correctness_check.py check "$OUT" "$REF" 2e-4 > "$CHECKFILE"
    CHECK_EXIT=$?

    REAL_TIME=$(grep "^real" "$TIMEFILE" | awk '{print $2}')
    MAX_ERR=$(grep -o "max_abs_err=[^ ]*" "$CHECKFILE" | cut -d= -f2)
    MEAN_ERR=$(grep -o "mean_abs_err=[^ ]*" "$CHECKFILE" | cut -d= -f2)

    if [[ $CHECK_EXIT -eq 0 ]]; then
        STATUS="PASS"
    else
        STATUS="FAIL"
    fi

    echo "$TEST,$STATUS,$MAX_ERR,$MEAN_ERR,$REAL_TIME," >> "$CSV"
done

echo "Done. Results saved to $CSV"
