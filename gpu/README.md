# GPU SpGEMM — Person 3 Implementation
## EE 451: Sparse-Sparse GEMM Acceleration

> **Status (2026-04-25):** T0–T3 COMPLETE — **45/48 PASS** on CARC (L40S job 8364508,
> sm_89 + A40 job 8366013, sm_86). 3 expected MISSING (cuSPARSE ALG3 int32 overflow for
> TinyLlama 2048×5632 at all sparsities — output always 100% dense). Correctness tol: 2e-4.
> Power measurement: 10/10 rows (10 ms sampling, 10 reps).
> Nsight profiling: blocked on CARC (ERR_NVGPUCTRPERM, job 8364443 — email hpc@usc.edu).

---

## What is this?

This directory implements the **GPU side** of the EE 451 Sparse-Sparse GEMM comparison:
- `gpu_baseline` — cuSPARSE SpGEMM (library baseline, CUSPARSE_SPGEMM_DEFAULT / ALG3)
- `naive_kernel` — row-parallel warp kernel with dense scratch buffer (intentionally simple)
- `csr_io` — shared CSR NPZ reader/writer (used by Persons 3 and 4)
- `master_check.py` — correctness harness + SLURM-ready run script generator

Person 4's workload-balanced kernel competes against `naive_kernel` as the baseline.
Person 5's pruning pipeline outputs NPZ files that these kernels consume directly.

---

## File inventory

```
gpu/
├── Makefile                build system (sm_86 default; override with CUDA_ARCH=sm_70/80/89)
├── slurm_job.sl            complete SLURM job script — build, run all tests, check, power
├── large_matrix_job.sl     boundary scan: N=1024..6144 × 4 sparsities; cuSPARSE vs naive crossover
├── profile_job.sl          SLURM job for Nsight Compute profiling (requires ncu admin perms)
├── csr_io.h / csr_io.cpp   Zip64-aware NPZ reader/writer + CUDA upload/download helpers
├── env_check.cu            GPU environment smoke test — run first on any new machine
├── gpu_baseline.cu         cuSPARSE SpGEMM (9-step call sequence; ALG3 via -DUSE_ALG3)
├── naive_kernel.cu         row-parallel warp kernel, one warp per output row
├── master_check.py         primary harness: --prepare (data gen), --check (validation)
├── correctness_check.py    black-box validator for Person 4's kernel
├── measure_power.sh        nvidia-smi power sampling during T2 kernel execution
├── profile_naive.sh        Nsight Compute profiling for naive_kernel
├── profile_cusparse.sh     Nsight Compute profiling for gpu_baseline
├── validation_report.md    complete correctness + performance results (this run)
└── GPU_Implementation_Notes.md  full architecture and design notes
```

---

## Prerequisites

| Dependency | Version | Notes |
|---|---|---|
| CUDA Toolkit | 12.0+ | Ships cuSPARSE, CUB, zlib |
| GCC | 9+ | C++17 required (`-std=c++17`) |
| Python | 3.10+ | For validation harness |
| numpy | any recent | `pip install numpy` |
| scipy | any recent | `pip install scipy` |
| torch (CPU) | 2.0+ | Only for `torch.mm` reference — CPU install is fine |

On CARC, all Python deps are installed by `slurm_job.sl` automatically via `pip install --user`.

---

## Build

```bash
cd gpu/

# Local development (RTX 3060 Laptop, sm_86)
make all

# CARC L40S (production — assigned in job 8364508)
make all CUDA_ARCH=sm_89
make gpu_baseline_alg3 CUDA_ARCH=sm_89    # required for TinyLlama 2048×5632

# CARC A100
make all CUDA_ARCH=sm_80
make gpu_baseline_alg3 CUDA_ARCH=sm_80

# CARC V100 (older node)
make all CUDA_ARCH=sm_70
make gpu_baseline_alg3 CUDA_ARCH=sm_70
```

`make all` builds: `env_check`, `gpu_baseline`, `naive_kernel`.
`gpu_baseline_alg3` is separate — it is `gpu_baseline.cu` compiled with `-DUSE_ALG3`,
selecting `CUSPARSE_SPGEMM_ALG3` instead of `CUSPARSE_SPGEMM_DEFAULT`. Required for
TinyLlama (2048×5632) because ALG1 exhausts VRAM on any GPU ≤ 32 GB at 50% density.

`make clean` removes all four binaries.

---

## Reproduce on CARC — one command

The entire pipeline is encoded in `slurm_job.sl`. Submit from the repo root:

```bash
cd /scratch1/<netid>/   # or wherever you cloned the repo on CARC
sbatch gpu/slurm_job.sl
```

`slurm_job.sl` does everything in order:
1. Detects GPU compute capability → sets `CUDA_ARCH`
2. `make clean && make all && make gpu_baseline_alg3`
3. `./env_check` smoke test
4. `python3 master_check.py --prepare --tier 0 1 2 3` — generates data + run script
5. `bash results/run_gpu_tests.sh` — runs all 48 tests, tolerates individual failures
6. `python3 master_check.py --check --tier 0 1 2 3` — prints PASS/FAIL table
7. `bash measure_power.sh data/` — measures T2 energy efficiency

Output goes to `spgemm_job.out` and `spgemm_job.err` in the submit directory.

---

## Step-by-step manual reproduction (CARC interactive or standalone)

### Step 0 — Load modules

```bash
module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2
```

Module names reflect the 2026 CARC environment. Check `module avail gcc cuda` if these fail.

### Step 1 — Detect GPU and build

```bash
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
echo "Building for: $CUDA_ARCH"

make clean
make all CUDA_ARCH=$CUDA_ARCH
make gpu_baseline_alg3 CUDA_ARCH=$CUDA_ARCH
```

GPU → CUDA_ARCH mapping: V100 = sm_70, A100 = sm_80, A40 = sm_86, L40S = sm_89.

### Step 2 — Smoke test

```bash
./env_check
```

Expected output: GPU name, memory (MiB), cuSPARSE version, `Environment check PASSED`.
If this fails, the CUDA or cuSPARSE environment is broken — do not proceed.

### Step 3 — Generate data and run script

```bash
pip install --user --quiet numpy scipy
pip install --user --quiet torch --index-url https://download.pytorch.org/whl/cpu

python3 master_check.py --prepare --tier 0 1 2 3
```

Creates:
- `data/<label>_A.npz`, `data/<label>_B.npz` — deterministic CSR matrices (same every run)
- `data/refs/<label>_ref.npz` — dense `torch.mm` reference results
- `results/run_gpu_tests.sh` — shell script that runs all 48 tests with error tracking

### Step 4 — Run all GPU tests

> Run inside a SLURM job or on a compute node with a GPU. **Never run GPU binaries from a
> login node.** On WSL2, never run from VS Code's integrated terminal or Claude Code's Bash
> tool — use `! <command>` or a standalone terminal.

```bash
bash results/run_gpu_tests.sh
```

The script runs all 48 tests sequentially. Individual failures (e.g., T3-tllm cusparse) are
caught with `if/else` and do not abort the script. Final line prints:
`=== Run summary: N passed, M failed ===`

Expected result: `45 passed, 3 failed` (3 failures are T3-tllm-s50, s70, s90 cusparse — all ALG3 overflow; output always dense).

### Step 5 — Validate correctness

```bash
python3 master_check.py --check --tier 0 1 2 3
```

Expected result:
```
Total: 48  PASS: 45  FAIL: 0  MISSING: 3
```
(MISSING = all 3 T3-tllm cusparse — ALG3 int32 overflow on 11.5M-entry dense output at every sparsity)

If you see `FAIL` for any non-tllm-cusparse test, something is wrong.

### Step 6 — Measure power efficiency (T2 only)

```bash
bash measure_power.sh data/
```

Runs T2 uniform×{50,70,90} and powerlaw×{70,90} with both kernels while sampling
`nvidia-smi` power draw at 10 ms intervals (10 repetitions per kernel). Writes `results/power_efficiency.csv`.

Expected result: 10 rows, no SKIP messages.

---

## Confirmed results (CARC L40S, job 8364508, 2026-04-25)

### cuSPARSE vs naive — kernel time (ms) and GFLOPS

**T2 — 1024×1024 (primary benchmarking scale):**

| Pattern | Sparsity | cuSPARSE ms | Naive ms | Speedup | cuSPARSE GFLOPS | Naive GFLOPS |
|---|---|---|---|---|---|---|
| uniform | 50% | 64.75  | 8.90  | **7.3×** | 8.28  | 60.25 |
| uniform | 70% | 27.52  | 3.87  | **7.1×** | 7.01  | 49.91 |
| uniform | 90% | 14.63  | 1.16  | **12.6×** | 1.47  | 18.51 |
| powerlaw | 70% | 13.85 | 1.25  | **11.1×** | 0.15  | 1.64 |
| powerlaw | 90% | 13.64 | 0.87  | **15.7×** | 0.02  | 0.24 |

**T3 — Transformer shapes (key results):**

| Shape | Sparsity | cuSPARSE ms | Naive ms | Speedup |
|---|---|---|---|---|
| 768×768 (ViT)   | 50% | 29.92  | 4.01  | **7.5×** |
| 768×768 (ViT)   | 90% | 14.04  | 0.90  | **15.6×** |
| 768×3072 (GPT-2) | 50% | 127.39 | 16.76 | **7.6×** |
| 768×3072 (GPT-2) | 90% | 15.07  | 1.64  | **9.2×** |
| 2048×5632 (tllm) | 50% | ❌ ALG3 overflow | 269.71 | — |
| 2048×5632 (tllm) | 70% | ❌ ALG3 overflow | 95.63  | — |
| 2048×5632 (tllm) | 90% | ❌ ALG3 overflow | 84.61  | — |

**T2 power efficiency:**

| Kernel | Pattern | Sparsity | GFLOPS/W |
|---|---|---|---|
| naive_kernel | uniform | 50% | **0.6365** |
| gpu_baseline | uniform | 50% | 0.0828 |
| naive_kernel | powerlaw | 90% | 0.0027 |
| gpu_baseline | powerlaw | 90% | 0.0002 |

GFLOPS formula: `2 × nnz_A × (nnz_B / rows_B) / (kernel_ms × 1e6)`

### Large matrix boundary scan (A40, job 8366352, 2026-04-25)

N=1024..6144 step 512 at four sparsity levels. Finds where cuSPARSE first beats naive.

| Sparsity | cuSPARSE first wins at | OOM at |
|---|---|---|
| 90.0% | N = 3072 × 3072 | N = 5120 × 5120 |
| 95.0% | N = 4096 × 4096 | No OOM (to N=6144) |
| 99.0% | NEVER | — |
| 99.9% | NEVER | — |

At 99.9% sparsity, cuSPARSE is flat ~15ms regardless of N. Naive at same sparsity: 0.87–4.07ms.
N=3072 at 99.9%: cuSPARSE 16ms vs naive 1.65ms → **9.7× slower**. See `large_matrix_job.out`.

---

## Single end-to-end reproduce (local, T0 only)

For a quick sanity check on a local GPU. Run from a **standalone terminal**, not VS Code:

```bash
cd gpu/
make all                                          # builds env_check, gpu_baseline, naive_kernel
python3 master_check.py --prepare --tier 0        # generates data/T0-*.npz and run script
bash results/run_gpu_tests.sh                     # runs 10 tests
python3 master_check.py --check --tier 0          # validates
```

Expected: `10 PASS, 0 FAIL, 0 MISSING`. MaxAbsErr < 1e-5 for all T0 cases.

---

## Integration with Person 4 (workload-balanced kernel)

Person 4's kernel must output CSR in the same NPZ format:

```
values    float32[nnz]    nonzero values
indices   int32[nnz]      column indices
indptr    int32[rows+1]   row pointer array
shape     int32[2]        [rows, cols]
sparsity  float32         1 - nnz / (rows * cols)
```

Use the black-box oracle to validate Person 4's output against the same reference:

```bash
# Generate reference for a test case
python3 correctness_check.py ref data/T2-uniform-s70_A.npz data/T2-uniform-s70_B.npz ref.npz

# Validate Person 4's output
python3 correctness_check.py check person4_out.npz ref.npz

# Custom tolerance
python3 correctness_check.py check person4_out.npz ref.npz 2e-4
```

Person 4 can also run `master_check.py --check` directly if they produce output files
with the naming convention `results/<label>_<kernelname>_out.npz`.

---

## Integration with Person 5 (real model data)

Person 5's pruning pipeline outputs sparse weight matrices as NPZ files. Place them in
`data/` and run both kernels:

```bash
./gpu_baseline data/<model>_A.npz data/<model>_B.npz results/<model>_cusparse_out.npz
./naive_kernel data/<model>_A.npz data/<model>_B.npz results/<model>_naive_out.npz
```

For TinyLlama-shaped weights (2048×5632 at high density), use `./gpu_baseline_alg3`
instead of `./gpu_baseline`.

---

## Known issues and workarounds

| Issue | Symptom | Workaround |
|---|---|---|
| cuSPARSE OOM on T3-tllm with ALG1 | `CUSPARSE_STATUS_INSUFFICIENT_RESOURCES` at gpu_baseline.cu:89 | Use `./gpu_baseline_alg3` (compiled with `-DUSE_ALG3`) — auto-selected by `master_check.py` |
| cuSPARSE ALG3 nnz=0 for T3-tllm | Clean exit(1): "cuSPARSE returned nnz=0 for non-trivial inputs" | Known library limitation (int32 overflow; output always 100% dense for tllm at any sparsity). Naive handles correctly. |
| cuSPARSE slow at uniform-s50 | 1500+ ms on RTX 3060 (64.75 ms on L40S) | Expected: SPGEMM_DEFAULT allocates work buffers proportional to dense output. L40S faster due to bandwidth. |
| Naive kernel slow on power-law | GFLOPS drops 30× vs uniform at same sparsity | Intentional — warp divergence from row-length imbalance is the phenomenon being studied |
| GPU binary hangs in VS Code | Stuck at `[1/4] Loading NPZ...` or driver init | Run in standalone terminal; on WSL2 use `! <command>` prefix in Claude Code |
| Nsight `ncu` permission denied | ERR_NVGPUCTRPERM on node b18-17 (job 8364443) | **Confirmed blocked**. Email hpc@usc.edu: subject 'NVreg_RestrictProfilingToAdminUsers request — job 8364443' |
| Person 5 data not available | No real `.npz` files | Use transformer-shaped synthetic data from `master_check.py --prepare --tier 3` |
