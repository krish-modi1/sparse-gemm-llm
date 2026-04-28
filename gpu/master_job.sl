#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=5:00:00
#SBATCH --account=snazaria_1817
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
#SBATCH --output=master_job.out
#SBATCH --error=master_job.err

# ── Environment ────────────────────────────────────────────────────────────────
echo "=========================================="
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "Node:  $(hostname)"
echo "GPU:   $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)"
echo "CUDA:  $(nvcc --version | grep release)"
echo "Start: $(date)"
echo "=========================================="
echo ""

module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2

pip install --user --quiet --disable-pip-version-check numpy scipy
pip install --user --quiet --disable-pip-version-check \
    torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --user --quiet --disable-pip-version-check \
    transformers datasets accelerate tqdm pillow
echo ""

cd "$SLURM_SUBMIT_DIR"
mkdir -p results

# ── Detect GPU arch ────────────────────────────────────────────────────────────
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "GPU compute capability: ${CC} → ${CUDA_ARCH}"
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# PHASE 1 — Build
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  PHASE 1: Build                          ║"
echo "╚══════════════════════════════════════════╝"
make clean
make all CUDA_ARCH=${CUDA_ARCH}
make gpu_baseline_alg3 CUDA_ARCH=${CUDA_ARCH}
echo ""

echo "=== Smoke test ==="
./env_check
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# PHASE 2 — Crossover analysis  (N=1024..6144 step 512, four sparsity levels)
# Justifies cuSPARSE limitations and motivates warp_row kernel for high-sparsity real data.
# Outputs: results/crossover_results.csv
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  PHASE 2: Crossover analysis             ║"
echo "╚══════════════════════════════════════════╝"

mkdir -p data/crossover results/crossover

echo "=== Generating crossover matrices ==="
python3 - <<'PYEOF'
import numpy as np, scipy.sparse as sp, zlib

def save_npz(mat, path):
    d = 1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])
    np.savez(path,
        values=mat.data.astype(np.float32),
        indices=mat.indices.astype(np.int32),
        indptr=mat.indptr.astype(np.int32),
        shape=np.array(mat.shape, dtype=np.int32),
        sparsity=np.float32(d))

configs = {"s90": 0.10, "s95": 0.05, "s99": 0.01, "s999": 0.001}
for stag, density in configs.items():
    for N in range(1024, 6145, 512):
        seed = zlib.crc32(f"xover_{N}_{stag}".encode()) & 0x7FFFFFFF
        rng  = np.random.default_rng(seed)
        mat  = sp.random(N, N, density=density, format='csr', dtype=np.float32,
                         random_state=rng)
        save_npz(mat, f"data/crossover/bnd_{N}_{stag}.npz")
        print(f"  {stag}  N={N:5d}  nnz={mat.nnz:>9,}")
PYEOF
echo ""

echo "=== Running crossover benchmark ==="
echo "sparsity_pct,density,N,cusparse_ms,warp_row_ms,dense_ms,winner,cusparse_status" \
    > results/crossover_results.csv

for STAG in s90 s95 s99 s999; do
    case $STAG in
        s90)  SPCT="90.0"; DENS="0.10" ;;
        s95)  SPCT="95.0"; DENS="0.05" ;;
        s99)  SPCT="99.0"; DENS="0.01" ;;
        s999) SPCT="99.9"; DENS="0.001" ;;
    esac

    echo ""
    echo "--- sparsity ${SPCT}% (density ${DENS}) ---"
    printf "  %-6s  %-20s  %-20s  %-20s  %s\n" "N" "cuSPARSE (ms)" "warp_row (ms)" "dense (ms)" "winner"

    for N in $(seq 1024 512 6144); do
        MAT="data/crossover/bnd_${N}_${STAG}.npz"
        WARP_ROW_LOG="results/crossover/warp_row_${N}_${STAG}.log"
        CSP_LOG="results/crossover/cusparse_${N}_${STAG}.log"
        DENSE_LOG="results/crossover/dense_${N}_${STAG}.log"

        # warp_row (uses dense scratch; guard in kernel kills job if >512 MB)
        ./warp_row_kernel "$MAT" "$MAT" "results/crossover/warp_row_${N}_${STAG}_out.npz" \
            > "$WARP_ROW_LOG" 2>&1 || true
        WARP_ROW_MS=$(grep -oP 'kernel=\K[\d.e+\-]+(?=ms)' "$WARP_ROW_LOG" | head -1 || echo "")

        # cuSPARSE ALG1 (DEFAULT — avoids ALG3 int32 overflow)
        ./gpu_baseline "$MAT" "$MAT" "results/crossover/cusparse_${N}_${STAG}_out.npz" \
            > "$CSP_LOG" 2>&1 || true

        if grep -qE "nnz=0|cuSPARSE error|INSUFFICIENT|only 32" "$CSP_LOG" 2>/dev/null; then
            CSP_MS=""
            CSP_STATUS="OOM"
        else
            CSP_MS=$(grep -oP 'kernel=\K[\d.e+\-]+(?=ms)' "$CSP_LOG" | head -1 || echo "")
            CSP_STATUS="OK"
        fi

        # dense GEMM (OOM guard inside binary exits non-zero if >8192 MiB)
        ./dense_kernel "$MAT" "$MAT" "results/crossover/dense_${N}_${STAG}_out.npz" \
            > "$DENSE_LOG" 2>&1 || true
        if grep -qE "ERROR: dense buffers" "$DENSE_LOG" 2>/dev/null; then
            DENSE_MS=""
        else
            DENSE_MS=$(grep -oP 'kernel=\K[\d.e+\-]+(?=ms)' "$DENSE_LOG" | head -1 || echo "")
        fi

        # 3-way winner: lowest ms among available timings
        WINNER=$(awk -v csp="${CSP_MS:-}" -v nv="${WARP_ROW_MS:-}" -v dn="${DENSE_MS:-}" '
        BEGIN {
            best = 1e18; winner = "unknown"
            if (nv  != "" && nv+0  < best) { best = nv+0;  winner = "warp_row"    }
            if (csp != "" && csp+0 < best) { best = csp+0; winner = "cusparse" }
            if (dn  != "" && dn+0  < best) { best = dn+0;  winner = "dense"    }
            print winner
        }')

        printf "  %-6d  %-20s  %-20s  %-20s  %s\n" \
            "$N" "${CSP_MS:-OOM}ms" "${WARP_ROW_MS:-ERR}ms" "${DENSE_MS:-ERR}ms" "$WINNER"

        echo "${SPCT},${DENS},${N},${CSP_MS},${WARP_ROW_MS},${DENSE_MS},${WINNER},${CSP_STATUS}" \
            >> results/crossover_results.csv
    done
done

echo ""
echo "Crossover CSV → results/crossover_results.csv"
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# PHASE 3 — Real model weight extraction (ViT, TinyLlama, GPT-2)
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  PHASE 3: Model extraction               ║"
echo "╚══════════════════════════════════════════╝"
PREPROC="$SLURM_SUBMIT_DIR/../preprocessing/src"

# Always start from a clean slate so weights are guaranteed fresh
rm -rf data/real/
mkdir -p data/real

echo "=== ViT (cifar100, wanda) ==="
python3 "$PREPROC/main_extract_sparse.py" \
    --model vit --dataset cifar100 --pruning wanda \
    --output_dir "$SLURM_SUBMIT_DIR/data/real" \
    --num_calib_batches 4 --batch_size 4
echo ""

echo "=== TinyLlama (wikitext2, wanda) + perplexity eval ==="
python3 "$PREPROC/main_extract_sparse.py" \
    --model tinyllama --dataset wikitext2 --pruning wanda \
    --output_dir "$SLURM_SUBMIT_DIR/data/real" \
    --num_calib_batches 4 --batch_size 4 \
    --eval --num_eval_batches 32 \
    --eval_output_dir "$SLURM_SUBMIT_DIR/results"
echo ""

echo "=== GPT-2 (wikitext2, wanda) + perplexity eval ==="
python3 "$PREPROC/main_extract_sparse.py" \
    --model gpt2 --dataset wikitext2 --pruning wanda \
    --output_dir "$SLURM_SUBMIT_DIR/data/real" \
    --num_calib_batches 4 --batch_size 4 \
    --eval --num_eval_batches 32 \
    --eval_output_dir "$SLURM_SUBMIT_DIR/results"
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# PHASE 4 — Real data kernel comparison (162 invocations: 54 pairs × 3 kernels)
#   cusparse  — cuSPARSE SpGEMM (library, exploits sparsity)
#   warp_row     — warp-per-row SpGEMM (custom, exploits sparsity)
#   dense     — non-tiled dense GEMM (no sparsity exploitation, full M×K×N FLOPs)
# Outputs: results/real_data_results.csv  results/real_data_timing.csv
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  PHASE 4: Real data kernel comparison    ║"
echo "╚══════════════════════════════════════════╝"
cd "$SLURM_SUBMIT_DIR"

# Wipe stale refs and outputs so nothing carries over from previous runs
rm -rf data/refs/real/
rm -f results/vit_*_out.npz  results/vit_*.log \
       results/tllm_*_out.npz results/tllm_*.log \
       results/gpt2_*_out.npz results/gpt2_*.log

echo "=== Preparing layer-pair references (cusparse + warp_row + dense) ==="
python3 run_real_data.py --prepare --kernel cusparse warp_row dense
echo ""

echo "=== Running real data GPU tests (162 invocations: 54 pairs × 3 kernels) ==="
bash results/run_real_tests.sh
echo ""

echo "=== Real data correctness + timing check ==="
python3 run_real_data.py --check --kernel cusparse warp_row dense
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# PHASE 5 — Real data power / energy efficiency
# Outputs: results/power_efficiency.csv
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  PHASE 5: Power efficiency (real data)   ║"
echo "╚══════════════════════════════════════════╝"
echo "=== Measuring GFLOPS/W across real layer pairs ==="
bash measure_power.sh
echo ""

# ════════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════╗"
echo "║  ALL PHASES COMPLETE                     ║"
echo "╚══════════════════════════════════════════╝"
echo ""
echo "Results written to gpu/results/:"
for CSV in \
    results/crossover_results.csv \
    results/real_data_results.csv \
    results/real_data_timing.csv \
    results/power_efficiency.csv \
    results/pruned_eval.csv; do
    if [ -f "$CSV" ]; then
        ROWS=$(wc -l < "$CSV")
        echo "  ✓  $CSV  ($((ROWS-1)) data rows)"
    else
        echo "  ✗  $CSV  MISSING"
    fi
done
echo ""
echo "Finished: $(date)"
echo "Job wall time: $((SECONDS / 60))m $((SECONDS % 60))s"
