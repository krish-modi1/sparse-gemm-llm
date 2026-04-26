#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=3:00:00
#SBATCH --account=snazaria_1817
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
#SBATCH --output=real_data_job.out
#SBATCH --error=real_data_job.err

module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2

echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)"
echo "CUDA: $(nvcc --version | grep release)"
echo ""

cd "$SLURM_SUBMIT_DIR"

# ── Python deps ────────────────────────────────────────────────────────────────
echo "=== Installing Python dependencies ==="
pip install --user --quiet --disable-pip-version-check \
    numpy scipy torch torchvision transformers datasets accelerate tqdm pillow
echo ""

# ── Extract all models fresh (no skips — always start from clean slate) ────────
echo "=== Extracting ViT sparse weights (cifar100, wanda, 4x4 batches) ==="
cd "$SLURM_SUBMIT_DIR"/../preprocessing/src
python3 main_extract_sparse.py \
    --model vit \
    --dataset cifar100 \
    --pruning wanda \
    --output_dir ../../gpu/data/real \
    --num_calib_batches 4 \
    --batch_size 4
echo ""

echo "=== Extracting TinyLlama sparse weights (wikitext2, wanda, 4x4 batches) ==="
cd "$SLURM_SUBMIT_DIR"/../preprocessing/src
python3 main_extract_sparse.py \
    --model tinyllama \
    --dataset wikitext2 \
    --pruning wanda \
    --output_dir ../../gpu/data/real \
    --num_calib_batches 4 \
    --batch_size 4
echo ""

echo "=== Extracting GPT-2 sparse weights (wikitext2, wanda, 4x4 batches) ==="
cd "$SLURM_SUBMIT_DIR"/../preprocessing/src
python3 main_extract_sparse.py \
    --model gpt2 \
    --dataset wikitext2 \
    --pruning wanda \
    --output_dir ../../gpu/data/real \
    --num_calib_batches 4 \
    --batch_size 4
echo ""

# ── Build GPU kernels ──────────────────────────────────────────────────────────
cd "$SLURM_SUBMIT_DIR"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "=== Build (${CUDA_ARCH}) ==="
make clean
make all CUDA_ARCH=${CUDA_ARCH}
echo ""

echo "=== Smoke test ==="
./env_check
echo ""

# ── Wipe stale refs and kernel outputs so nothing carries over between runs ────
echo "=== Clearing stale refs and prior kernel outputs ==="
rm -rf data/refs/real/
rm -f results/vit_*_out.npz results/tllm_*_out.npz results/gpt2_*_out.npz
echo ""

# ── Real-data SpGEMM benchmark ─────────────────────────────────────────────────
echo "=== Preparing layer-pair references ==="
python3 run_real_data.py --prepare
echo ""

echo "=== Running GPU kernels on real data (108 invocations) ==="
bash results/run_real_tests.sh
echo ""

echo "=== Correctness check + CSV ==="
python3 run_real_data.py --check
echo ""

echo "Job complete. Results in gpu/results/real_data_results.csv"
