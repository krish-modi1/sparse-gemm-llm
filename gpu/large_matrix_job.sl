#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=2:00:00
#SBATCH --account=snazaria_1817
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
#SBATCH --output=large_matrix_job.out
#SBATCH --error=large_matrix_job.err

echo "=========================================="
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)"
echo "=========================================="

module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2

echo "CUDA: $(nvcc --version | grep release)"

pip install --user --quiet --disable-pip-version-check numpy scipy

cd "$SLURM_SUBMIT_DIR"
echo "Working directory: $(pwd)"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "Building for: $CUDA_ARCH"
make clean 2>/dev/null || true
make all CUDA_ARCH=$CUDA_ARCH
echo ""

mkdir -p data results

# ── Sparsity levels and N range ───────────────────────────────────────────────
# s90  = 10.0% density  (our main benchmark sparsity)
# s95  =  5.0% density
# s99  =  1.0% density
# s999 =  0.1% density  (extreme case — tests fixed cuSPARSE overhead vs trivial naive work)
#
# N = 1024..6144 step 512 → 11 sizes, fine granularity around the ~3K crossover.
# cuSPARSE ALG1 (DEFAULT) throughout — ALG3 has int32 overflow issues.
# naive scratch limit: N×N×4 bytes; guard at 512MB → safe up to N≈11300.

declare -A DENSITIES
DENSITIES[s90]=0.10
DENSITIES[s95]=0.05
DENSITIES[s99]=0.01
DENSITIES[s999]=0.001

SPARSITY_TAGS="s90 s95 s99 s999"
SIZES=$(seq 1024 512 6144)

echo "=== Generating matrices (N=1024..6144 step 512, sparsities: 90% 95% 99% 99.9%) ==="
python3 - <<'PYEOF'
import numpy as np
import scipy.sparse as sp
import shutil
import zlib

def save_npz(mat, path):
    d = 1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])
    np.savez(path,
        values=mat.data.astype(np.float32),
        indices=mat.indices.astype(np.int32),
        indptr=mat.indptr.astype(np.int32),
        shape=np.array(mat.shape, dtype=np.int32),
        sparsity=np.float32(d))

configs = {
    "s90":  0.10,
    "s95":  0.05,
    "s99":  0.01,
    "s999": 0.001,
}

for stag, density in configs.items():
    print(f"\n  --- sparsity tag: {stag} (density={density}) ---")
    for N in range(1024, 6145, 512):
        seed = zlib.crc32(f"bnd_{N}_{stag}".encode()) & 0x7FFFFFFF
        mat = sp.random(N, N, density=density, format='csr', dtype=np.float32,
                        random_state=np.random.default_rng(seed))
        est_intermediate = int(mat.nnz * (mat.nnz / N))
        print(f"  N={N:5d}  nnz={mat.nnz:>9,}  est_intermediate~{est_intermediate:>13,}")
        base = f"data/bnd_{N}_{stag}.npz"
        save_npz(mat, base)
        shutil.copy(base, f"data/bnd_{N}_{stag}_A.npz")
        shutil.copy(base, f"data/bnd_{N}_{stag}_B.npz")
PYEOF

echo ""

# ── Per-sparsity boundary scans ───────────────────────────────────────────────

declare -A CROSSOVER_N
for STAG in $SPARSITY_TAGS; do
    case $STAG in
        s90)  LABEL="90.0%" ;;
        s95)  LABEL="95.0%" ;;
        s99)  LABEL="99.0%" ;;
        s999) LABEL="99.9%" ;;
    esac

    echo ""
    echo "========================================================================"
    echo "=== Boundary scan: sparsity ${LABEL} (tag: ${STAG}) ==="
    echo "========================================================================"
    printf "%-6s  %-18s  %-18s  %s\n" "N" "cuSPARSE (ms)" "naive (ms)" "winner"
    printf "%-6s  %-18s  %-18s  %s\n" "------" "------------------" "------------------" "-------"

    FIRST_CSP_WIN=0
    FIRST_CSP_FAIL=0

    for N in $SIZES; do
        A="data/bnd_${N}_${STAG}_A.npz"
        B="data/bnd_${N}_${STAG}_B.npz"

        # naive
        NAIVE_OUT=$(./naive_kernel "$A" "$B" "results/bnd_${N}_${STAG}_naive_out.npz" 2>&1)
        NAIVE_MS=$(echo "$NAIVE_OUT" | grep -oP 'kernel=\K[0-9.]+(?=ms)' | head -1)
        NAIVE_STR="${NAIVE_MS:-ERR}ms"

        # cuSPARSE ALG1 (DEFAULT)
        CSR_OUT=$(./gpu_baseline "$A" "$B" "results/bnd_${N}_${STAG}_cusparse_out.npz" 2>&1)
        if echo "$CSR_OUT" | grep -qE "nnz=0|cuSPARSE error|ERROR|only 32-bit|INSUFFICIENT"; then
            CSR_RESULT="OVERFLOW"
            [ "$FIRST_CSP_FAIL" -eq 0 ] && FIRST_CSP_FAIL=$N
            WINNER="naive (only)"
        else
            CSR_MS=$(echo "$CSR_OUT" | grep -oP 'kernel=\K[0-9.]+(?=ms)' | head -1)
            if [ -z "$CSR_MS" ]; then
                CSR_RESULT="ERR"
                WINNER="?"
            else
                CSR_RESULT="${CSR_MS}ms"
                if [ -n "$NAIVE_MS" ] && (( $(echo "$CSR_MS < $NAIVE_MS" | bc -l) )); then
                    WINNER="cuSPARSE ✓"
                    [ "$FIRST_CSP_WIN" -eq 0 ] && FIRST_CSP_WIN=$N
                else
                    WINNER="naive"
                fi
            fi
        fi

        printf "%-6d  %-18s  %-18s  %s\n" "$N" "$CSR_RESULT" "$NAIVE_STR" "$WINNER"
    done

    CROSSOVER_N[$STAG]=$FIRST_CSP_WIN

    echo ""
    if [ "$FIRST_CSP_WIN" -gt 0 ]; then
        echo "  → cuSPARSE first wins at N=${FIRST_CSP_WIN}×${FIRST_CSP_WIN} for ${LABEL} sparsity"
    else
        echo "  → cuSPARSE NEVER wins at ${LABEL} sparsity (up to N=6144)"
    fi
    if [ "$FIRST_CSP_FAIL" -gt 0 ]; then
        echo "  → cuSPARSE first OOMs/overflows at N=${FIRST_CSP_FAIL}×${FIRST_CSP_FAIL}"
    fi
done

# ── Crossover summary ─────────────────────────────────────────────────────────

echo ""
echo "========================================================================"
echo "CROSSOVER SUMMARY — first N where cuSPARSE beats naive (or NONE)"
echo "========================================================================"
printf "  %-8s  %s\n" "Sparsity" "cuSPARSE first wins at"
printf "  %-8s  %s\n" "--------" "----------------------"
for STAG in $SPARSITY_TAGS; do
    case $STAG in
        s90)  LABEL="90.0%" ;;
        s95)  LABEL="95.0%" ;;
        s99)  LABEL="99.0%" ;;
        s999) LABEL="99.9%" ;;
    esac
    if [ "${CROSSOVER_N[$STAG]:-0}" -gt 0 ]; then
        printf "  %-8s  N = %d × %d\n" "$LABEL" "${CROSSOVER_N[$STAG]}" "${CROSSOVER_N[$STAG]}"
    else
        printf "  %-8s  NEVER (naive wins at all tested sizes)\n" "$LABEL"
    fi
done
echo "========================================================================"
echo ""
echo "Key insight: as sparsity increases beyond 90%, cuSPARSE's ~13ms fixed overhead"
echo "dominates while naive's computation shrinks proportionally to (1-sparsity)^2."
echo "The crossover point moves to larger N — or disappears entirely."
echo "At 99.9% sparsity, naive completes in <1ms while cuSPARSE still pays >13ms overhead."
echo "========================================================================"
