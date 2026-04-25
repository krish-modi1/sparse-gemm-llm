#!/bin/bash
#SBATCH --job-name=spgemm_profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=1:00:00
#SBATCH --account=snazaria_1817
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
#SBATCH --output=spgemm_profile.out
#SBATCH --error=spgemm_profile.err

# Nsight Compute profiling job — measures warp efficiency counters for the
# divergence analysis (uniform vs power-law row distributions).
#
# PREREQUISITE: ncu profiling requires NVreg_RestrictProfilingToAdminUsers=0.
# If this job fails with ERR_NVGPUCTRPERM, email hpc@usc.edu:
#   Subject: "NVreg_RestrictProfilingToAdminUsers request"
#   Body: "Please enable ncu profiling for account snazaria_1817, job <jobid>"

module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2

pip install --user --quiet --disable-pip-version-check numpy scipy
pip install --user --quiet --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu

echo "=========================================="
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)"
echo "CUDA: $(nvcc --version | grep release)"
echo "ncu:  $(ncu --version 2>&1 | head -1)"
echo "=========================================="
echo ""

cd "$SLURM_SUBMIT_DIR"

# Detect GPU and build
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "Building for: $CUDA_ARCH"
make clean
make all CUDA_ARCH=${CUDA_ARCH}
echo ""

# Smoke test
./env_check
echo ""

# Generate T2 synthetic data if not already present
echo "=== Preparing T2 data ==="
python3 master_check.py --prepare --tier 2
echo ""

# Check ncu permissions with a quick probe before running the full suite
echo "=== Checking ncu profiling permissions ==="
if ! ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active \
         --target-processes all \
         ./naive_kernel data/T2-uniform-s70_A.npz data/T2-uniform-s70_B.npz \
         /tmp/ncu_probe.npz > /dev/null 2>&1; then
    echo ""
    echo "ERROR: ncu profiling blocked."
    echo "  This is usually NVreg_RestrictProfilingToAdminUsers=1 on this node."
    echo "  Email hpc@usc.edu with subject:"
    echo "    'NVreg_RestrictProfilingToAdminUsers request — job $SLURM_JOB_ID'"
    echo ""
    echo "  Falling back: running kernels without profiling to confirm binaries work."
    bash results/run_gpu_tests.sh 2>/dev/null || true
    exit 1
fi
echo "ncu permissions OK."
echo ""

# Profile naive kernel — all T2 patterns and sparsities
echo "=== Profiling naive_kernel ==="
bash profile_naive.sh data/
echo ""

# Profile cuSPARSE baseline — same test matrix set
echo "=== Profiling gpu_baseline (cuSPARSE) ==="
bash profile_cusparse.sh data/
echo ""

echo "=========================================="
echo "Profile CSVs written to profile/"
echo "Key comparison: naive uniform-s70 vs powerlaw-s70"
echo "  Look for sm__warps_active and smsp__thread_inst_executed_per_inst_executed"
echo "  in profile/naive_uniform_s70.csv vs profile/naive_powerlaw_s70.csv"
echo "=========================================="
