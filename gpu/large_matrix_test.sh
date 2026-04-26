#!/bin/bash
# Test naive vs cuSPARSE at 10K×10K to find the crossover point.
#
# Expected outcomes:
#   s90  → cuSPARSE ALG3 overflows (~100M output entries, limit ~11.5M)
#   s99  → cuSPARSE ALG3 overflows (~63M output entries)
#   s999 → cuSPARSE runs (~1M output entries); both kernels very fast
#
# Run from gpu/ on a CARC compute node (not login node):
#   bash large_matrix_test.sh

set -e
cd "$(dirname "$0")"
mkdir -p data results

echo "=== Generating 10Kx10K test matrices (sparse generator — no dense intermediate) ==="
python3 - <<'PYEOF'
import numpy as np
import scipy.sparse as sp
import os

def save_npz(mat, path):
    d = 1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])
    np.savez(path,
        values=mat.data.astype(np.float32),
        indices=mat.indices.astype(np.int32),
        indptr=mat.indptr.astype(np.int32),
        shape=np.array(mat.shape, dtype=np.int32),
        sparsity=np.float32(d))

N = 10000
cases = [("s90", 0.10), ("s99", 0.01), ("s999", 0.001)]

for tag, density in cases:
    p_out = 1.0 - (1.0 - density**2)**N
    est_nnz_out = int(p_out * N * N)
    rng = np.random.default_rng(42)
    # scipy.sparse.random generates sparse directly — no dense intermediate
    mat = sp.random(N, N, density=density, format='csr', dtype=np.float32, random_state=rng)
    print(f"  10k_{tag}: nnz={mat.nnz:,}  est_output_nnz={est_nnz_out:,}")
    save_npz(mat, f"data/large_10k_{tag}.npz")
    # reuse same matrix as both A and B (A@A, square so dims match)
    import shutil
    shutil.copy(f"data/large_10k_{tag}.npz", f"data/large_10k_{tag}_A.npz")
    shutil.copy(f"data/large_10k_{tag}.npz", f"data/large_10k_{tag}_B.npz")
PYEOF

echo ""
echo "=== Running kernels (cuSPARSE expected to overflow at s90 and s99) ==="

for tag in s90 s99 s999; do
    A="data/large_10k_${tag}_A.npz"
    B="data/large_10k_${tag}_B.npz"

    echo ""
    echo "──── 10k_${tag} ────"

    printf "  naive:    "
    ./naive_kernel "$A" "$B" "results/large_10k_${tag}_naive_out.npz" 2>&1 \
        | grep -E "\[3/4\]" | sed 's/^  //'

    printf "  cusparse: "
    ./gpu_baseline_alg3 "$A" "$B" "results/large_10k_${tag}_cusparse_out.npz" 2>&1 \
        | grep -E "\[3/4\]|nnz=0|cuSPARSE error" | head -1 | sed 's/^  //'
done

echo ""
echo "=== Done ==="
