#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=1:00:00
#SBATCH --account=snazaria_1817
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
#SBATCH --output=spgemm_job.out
#SBATCH --error=spgemm_job.err

module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2

pip install --user --quiet --disable-pip-version-check numpy scipy
pip install --user --quiet --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu

echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)"
echo "CUDA: $(nvcc --version | grep release)"
echo ""

cd "$SLURM_SUBMIT_DIR"

# Detect compute capability and map to sm_XX
# Supported: V100=sm_70, A100=sm_80, A40=sm_86, L40S=sm_89 (P100 excluded via constraint)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "Detected GPU compute capability: ${CC} → ${CUDA_ARCH}"
echo ""

echo "=== Build (${CUDA_ARCH}) ==="
make clean
make all CUDA_ARCH=${CUDA_ARCH}
make gpu_baseline_alg3 CUDA_ARCH=${CUDA_ARCH}
echo ""

echo "=== Smoke test ==="
./env_check
echo ""

echo "=== Prepare test data (T0-T3) ==="
python3 master_check.py --prepare --tier 0 1 2 3
echo ""

echo "=== Run GPU kernels ==="
bash results/run_gpu_tests.sh
echo ""

echo "=== Correctness check ==="
python3 master_check.py --check --tier 0 1 2 3
echo ""

echo "=== Energy efficiency ==="
bash measure_power.sh data/
echo ""

echo "Job complete. Results in results/ — check spgemm_job.out for full log."
