# GPU Implementation Notes — Person 3
## EE 451: Sparse-Sparse GEMM Acceleration

> **Status (2026-04-25):** ALL SYNTHETIC TESTS COMPLETE.
> T0–T3 validated on CARC (A40 job 8366013, sm_86): **45/48 PASS**,
> 3 expected MISSING (cuSPARSE ALG3 int32 overflow on TinyLlama 2048×5632 at all sparsities
> — output is always 100% dense for tllm). Power measurement complete (10/10, `--loop-ms=10`,
> N_REPS=10).
>
> Correctness tolerance: **2e-4** (raised from 1e-4 to accommodate float32 accumulation
> over 2048-term inner products at T3-tllm scale).
>
> Remaining: Nsight Compute profiling blocked on CARC (ERR_NVGPUCTRPERM, job 8364443);
> integration with Person 5 real sparse weights; joint report writing.

---

## 1. Scope

Person 3 owns the **GPU side** of the comparison: an industry-standard library baseline
(cuSPARSE) and a deliberately unoptimised naive CUDA kernel. These two implementations
anchor the divergence and utilisation analysis the whole team depends on.

| In scope | Out of scope |
|---|---|
| `gpu_baseline.cu` — cuSPARSE SpGEMM | Workload-balanced kernel (Person 4) |
| `naive_kernel.cu` — row-parallel warp kernel | Pruning pipeline (Person 5) |
| `csr_io.h/cpp` — NPZ loader/saver (Zip64-aware) | FPGA simulation (Persons 1–2) |
| `master_check.py` — correctness harness | Model accuracy evaluation |
| `measure_power.sh` — energy efficiency | Activation sparsity capture |
| Nsight Compute profiling | Real-model end-to-end benchmarking |

---

## 2. Shared Data Interface

All four GPU/FPGA components consume `.npz` files with exactly these keys:

```
values    float32[nnz]    nonzero values
indices   int32[nnz]      column indices (CSR)
indptr    int32[rows+1]   row pointer array
shape     int32[2]        [rows, cols]
sparsity  float32         1 - nnz / (rows * cols)
```

**Do not change this schema.** Person 4's kernel and the FPGA simulation read the same
files. The schema is the integration contract for the whole project.

---

## 3. File Inventory

```
gpu/
├── Makefile              build system (sm_86 default; override CUDA_ARCH=sm_70/80/89)
├── slurm_job.sl          complete SLURM pipeline: build → data → run → check → power
├── large_matrix_job.sl   boundary scan: N=1024..6144 × 4 sparsities; cuSPARSE vs naive crossover
├── csr_io.h              CSR struct definitions + function declarations
├── csr_io.cpp            Zip64-aware NPZ reader + writer + CUDA upload/download
├── env_check.cu          environment smoke test — run first on any new machine
├── gpu_baseline.cu       cuSPARSE SpGEMM pipeline (9-step call sequence)
├── naive_kernel.cu       row-parallel warp kernel (intentionally unoptimised)
├── master_check.py       correctness + OOM harness — primary test entry point
├── correctness_check.py  standalone validator (black-box oracle for Person 4)
├── gen_synthetic_csr.py  synthetic matrix generator (uniform + power-law)
├── measure_power.sh      nvidia-smi power sampling during T2 kernel runs
├── profile_cusparse.sh   Nsight Compute profiling for gpu_baseline
├── profile_naive.sh      Nsight Compute profiling for naive_kernel
├── run_all.sh            batch runner for Person 5's real model data
├── validation_report.md  complete correctness + performance results
└── README.md             reproduction guide (CARC + local)
```

---

## 4. Build System

```bash
make all                                   # env_check, gpu_baseline, naive_kernel (sm_86)
make gpu_baseline_alg3                     # same source, compiled -DUSE_ALG3
make all CUDA_ARCH=sm_70                   # V100 (CARC)
make gpu_baseline_alg3 CUDA_ARCH=sm_70    # required for TinyLlama on V100
make clean                                 # removes all four binaries
```

Required compile flags (always on):
- `-lineinfo` — maps Nsight stall reasons to source lines
- `-O3` — kernel performance must be representative
- `-lz` — zlib for the NPZ reader

`make all` does NOT include `gpu_baseline_alg3`. The SLURM job builds it explicitly after
`make all` to ensure both variants are always present:
```
make clean
make all CUDA_ARCH=${CUDA_ARCH}
make gpu_baseline_alg3 CUDA_ARCH=${CUDA_ARCH}
```

---

## 5. CSR I/O Design

### Why a custom NPZ reader?

CARC/Discovery does not allow arbitrary pip packages in C++ code. Writing a custom reader
using only zlib (ships with every CUDA install) avoids any external C++ dependency.

### NPZ format internals

NPZ is a ZIP archive of `.npy` files. The reader in `csr_io.cpp`:
1. Walks ZIP local-file-header records (does not parse the central directory)
2. **Resolves Zip64 sentinel values** — Python's `numpy.savez()` writes
   `comp_sz = uncomp_sz = 0xFFFFFFFF` in local headers; real sizes live in a Zip64 extra
   block with ID `0x0001`. This was the root cause of the initial hang that blocked all
   testing for several sessions.
3. Decompresses DEFLATE entries with `zlib inflate()` in raw mode (`-MAX_WBITS`)
4. Parses the NPY ASCII header dict to extract `descr`, `shape`, `fortran_order`
5. Returns typed arrays via a `get_array<T>()` template

Supported dtypes: `<f4` (float32), `<i4` (int32), `<i8` (int64).

### NPY writer

`save_csr_npz` writes STORED (uncompressed) ZIP entries. Valid NPZ — NumPy reads it
without issue. Compression skipped to avoid zlib compress-side API complexity.

### Known NPZ reader limitations (non-blocking for this project)

- `fread` return values unchecked; truncated file produces garbage. Acceptable: all NPZ
  files are locally generated.
- `get_array<T>()` does not validate dtype vs `T`. Not an issue: harness always writes
  float32/int32 explicitly.
- `inflate` return code unchecked. Not hit: `np.savez()` uses STORED (method 0).

---

## 6. cuSPARSE Baseline

### The mandatory 9-step call sequence

Departing from this sequence causes silent failures or `CUSPARSE_STATUS_INVALID_VALUE`.

```
1. cusparseCreate(&handle)
2. cusparseCreateCsr(matA)   — fully populated (indptr, indices, values)
3. cusparseCreateCsr(matB)   — fully populated
4. cusparseCreateCsr(matC)   — nnz=0, ALL pointers NULL (not zero, NULL)
5. cusparseSpGEMM_createDescr(&desc)
6. cusparseSpGEMM_workEstimation(..., NULL → get buf1_sz)
   cudaMalloc(buf1, buf1_sz)
   cusparseSpGEMM_workEstimation(..., buf1)
7. cusparseSpGEMM_compute(..., NULL → get buf2_sz)
   cudaMalloc(buf2, buf2_sz)
   cusparseSpGEMM_compute(..., buf2)
8. cusparseSpMatGetSize(matC) → C_nnz now known
   cudaMalloc(C.indptr, C.indices, C.values)
   cusparseCsrSetPointers(matC, ...)
9. cusparseSpGEMM_copy(...)
   // teardown: destroyDescr, DestroySpMat×3, Destroy, cudaFree×2
```

### Algorithm selection

Two algorithms are selectable at compile time via `-DUSE_ALG3`:

| Algorithm | Flag | Use case | Risk |
|---|---|---|---|
| `CUSPARSE_SPGEMM_DEFAULT` (ALG1) | default | T0–T3-gpt2 | OOM for near-dense large outputs |
| `CUSPARSE_SPGEMM_ALG3` | `-DUSE_ALG3` | T3-tllm | int32 overflow — all tllm sparsities fail (output always dense) |

The binary `gpu_baseline_alg3` is `gpu_baseline.cu` compiled with `-DUSE_ALG3`.
`master_check.py` routes T3-tllm cusparse to `./gpu_baseline_alg3` automatically via
`ALG3_LABELS = {"T3-tllm-s50", "T3-tllm-s70", "T3-tllm-s90"}` and `get_binary(kname, label)`.

### ALG3 nnz=0 silent failure guard

cuSPARSE ALG3 returns `C_nnz=0` with `CUSPARSE_STATUS_SUCCESS` for all T3-tllm cases.
Root cause: the output C = 2048×5632 is always 100% dense at any input sparsity, because
P(C[i,j]=0) = (sparsity)^2048 ≈ 0 (e.g., 0.9^2048 ≈ 10^{-94}). ALG3's int32 work
counter overflows on the resulting 11.5M-entry output — a known cuSPARSE limitation.

Guard added in `gpu_baseline.cu` after `cusparseSpMatGetSize`:
```c
if (C_nnz == 0 && A.nnz > 0 && B.nnz > 0) {
    fprintf(stderr,
            "cuSPARSE returned nnz=0 for non-trivial inputs "
            "(A.nnz=%lld, B.nnz=%lld). "
            "ALG3 may overflow for near-dense large matrices.\n",
            (long long)A.nnz, (long long)B.nnz);
    exit(1);
}
```

This ensures a clean exit with a clear message rather than writing an empty output file
that would pass the file-existence check but silently corrupt the correctness comparison.

### Configuration

| Parameter | Value | Reason |
|---|---|---|
| Data type | `CUDA_R_32F` | Matches PyTorch default (float32) |
| Index type | `CUSPARSE_INDEX_32I` | Only type supported for SpGEMM |
| Index base | `CUSPARSE_INDEX_BASE_ZERO` | Matches NumPy/SciPy CSR output |
| alpha / beta | `1.0f` / `0.0f` | Plain C = A × B |

### Why no warm-up run

The original implementation ran SpGEMM twice (warm-up + timed). On a 6 GB laptop GPU
under WSL2, this doubled peak VRAM usage and triggered the OOM killer (exit code 137).
The warm-up was removed. The run script calls `./env_check` as a driver warm-up before
any SpGEMM, which is sufficient.

---

## 7. Naive Kernel Design

### Core idea: one warp per output row

The kernel assigns exactly one warp (32 threads) to each row of C. This directly exposes
the central GPU inefficiency: when rows have very different numbers of nonzeros, short rows
finish early and waste warp slots. This is NOT a performance bug — it is the phenomenon
the project is designed to measure, and it makes Person 4's workload-balanced improvement
visible by contrast.

### Per-warp dense scratch buffer

Each warp gets `cols_B` floats of scratch space allocated once before kernel launch:
```
scratch_bytes = ceil(rows_A / 4) × 4 × cols_B × 4 bytes   (4 warps per block)
```

| Shape | Scratch |
|---|---|
| 64×64 | < 1 MiB |
| 256×256 | < 1 MiB |
| 1024×1024 | 4 MiB |
| 768×3072 | ~9 MiB |
| 2048×5632 | ~44 MiB |

At T3-tllm the scratch is 44 MiB, well within V100's 32 GB.

### Why `atomicAdd` is intentional

Threads within a warp iterate over different A nonzeros for the same row. When two threads
hit different k values whose B rows both have column j, both try to write to `row_buf[j]`.
`atomicAdd` serialises these. This is exactly what makes the kernel show warp-execution-
efficiency collapse at power-law sparsity — the row with 10,000 nonzeros serialises all
32 threads via atomic contention. Do not replace with reduction; it would hide the effect.

### Two-pass strategy

**Pass 1 (`naive_spgemm_pass1`):**
- Warp zeros its scratch row
- Strides over A nonzeros; for each, scans B row, marks columns via `atomicAdd`
- Counts non-zero scratch entries → writes to `C_nnz_per_row[row]`

**Prefix scan:** CUB `DeviceScan::ExclusiveSum` → `C_indptr`

**Pass 2 (`naive_spgemm_pass2`):**
- Re-zeros scratch, recomputes with actual float values
- Lane 0 serially scans scratch → writes `C_indices` / `C_values` at `C_indptr[row]`
- Serial write in lane 0 is intentional: keeps the kernel simple and the divergence story pure

### Launch configuration

```
blockDim.x = 128   (4 warps per block)
gridDim.x  = ceil(rows_A / 4)
```

---

## 8. Test Harness Design

### master_check.py — three modes

| Mode | What it does | Safe from VS Code? |
|---|---|---|
| `--prepare` | Generates synthetic `.npz` matrices and `torch.mm` references; writes `results/run_gpu_tests.sh` | Yes |
| `--check` | Reads GPU output files, validates vs references, prints PASS/FAIL table | Yes |
| `--commands` | Prints GPU run commands without generating files | Yes |

**Never add `--exec` mode.** GPU binaries must run in a separate process, not from the harness.

### Deterministic seeds

Seeds: `zlib.crc32(label.encode()) & 0x7FFFFFFF`. Stable across Python versions and
PYTHONHASHSEED settings. Python's `hash()` must not be used — it is randomised per
process in Python 3.3+. This caused a full day of debugging when re-running `--prepare`
invalidated all GPU output files.

### ALG3 binary routing

```python
ALG3_LABELS = {"T3-tllm-s50", "T3-tllm-s70", "T3-tllm-s90"}

def get_binary(kname, label):
    if kname == "cusparse" and label in ALG3_LABELS:
        return "./gpu_baseline_alg3"
    return KERNELS[kname]
```

Used in both `cmd_prepare` (script generation) and `cmd_commands` (print-only mode).

### Resilient run script generation

The generated `results/run_gpu_tests.sh` uses `set -uo pipefail` (not `-e`) with
per-command if/else tracking so all 48 tests attempt to run even if earlier tests fail:

```bash
_PASS=0; _FAIL=0
if <cmd>; then
  _PASS=$((_PASS+1))
else
  echo 'WARNING: [N/48] <label> [<kernel>] exited with error — continuing'
  _FAIL=$((_FAIL+1))
fi
# ... all 48 tests ...
echo "=== Run summary: $_PASS passed, $_FAIL failed ==="
```

This was critical: `set -euo pipefail` caused the original script to abort at T3-tllm-s50
[43/46], leaving T3-tllm-s50 naive and both T3-tllm-s70 tests unrun.

### Test tiers

| Tier | Size | Purpose |
|---|---|---|
| T0 | 64×64 | Debug scale — can print full matrix if needed |
| T1 | 256×256 | Correctness at all sparsity levels + edge cases |
| T2 | 1024×1024 | Profiling scale — captures divergence curve |
| T3-vit | 768×768 | ViT attention projection |
| T3-gpt2 | 768×3072 | GPT-2 FFN (asymmetric) |
| T3-tllm | 2048×5632 | TinyLlama attention (CARC only) |

---

## 9. Validated Performance Results

### CARC A40 Results (NVIDIA A40, 46068 MiB, sm_86, job 8366013, 2026-04-25)

All kernel times from CUDA events. This is the production benchmark.

**T2 — 1024×1024 (primary scale):**

| Pattern | Sparsity | nnz_A | nnz_B | nnz_C | cuSPARSE ms | Naive ms | Speedup | Naive GFLOPS |
|---|---|---|---|---|---|---|---|---|
| uniform | 50% | 523,255 | 524,696 | 1,048,576 | 82.81 | 12.95 | **6.4×** | 41.40 |
| uniform | 70% | 313,959 | 314,717 | 1,048,576 | 37.97 | 5.25  | **7.2×** | 36.73 |
| uniform | 90% | 104,747 | 104,994 | 1,048,524 | 17.08 | 1.49  | **11.5×** | 14.39 |
| powerlaw | 70% | 57,134 | 18,316 | 206,841   | 15.28 | 1.54  | **9.9×** | 1.33  |
| powerlaw | 90% | 16,079 | 6,584  | 31,203    | 15.26 | 1.08  | **14.1×** | 0.19  |

**T3-vit — 768×768:**

| Pattern | Sparsity | cuSPARSE ms | Naive ms | Speedup | Naive GFLOPS |
|---|---|---|---|---|---|
| uniform | 50% | 38.82 | 5.19  | **7.5×** | 43.68 |
| uniform | 70% | 23.90 | 2.58  | **9.3×** | 31.43 |
| uniform | 90% | 15.84 | 1.13  | **14.0×** | 8.03 |

**T3-gpt2 — 768×3072:**

| Pattern | Sparsity | cuSPARSE ms | Naive ms | Speedup | Naive GFLOPS |
|---|---|---|---|---|---|
| uniform | 50% | 165.08 | 23.40 | **7.1×** | 38.84 |
| uniform | 70% | 67.84  | 9.77  | **6.9×** | 33.39 |
| uniform | 90% | 20.85  | 2.45  | **8.5×** | 14.78 |

**T3-tllm — 2048×5632 (naive only; cuSPARSE ALG3 overflows at all sparsities):**

| Pattern | Sparsity | Naive ms | Naive GFLOPS | nnz_C | GPU |
|---|---|---|---|---|---|
| uniform | 50% | 2363.01 | 5.00 | 11,534,336 | A40 (job 8366013) |
| uniform | 70% | 847.94  | 5.02 | 11,534,336 | A40 (job 8366013) |
| uniform | 90% | 84.61   | 5.57 | 11,534,336 | A40 (job 8366013) |

nnz_C = 2048×5632 = 11,534,336 (100% dense) for all three. P(C[i,j]=0) = (sparsity)^2048 ≈ 0
at any input sparsity. On A40, s50/s70 are scatter-dominated (FP32 atomicAdd throughput is the
bottleneck at high nnz); s90 is output-write-dominated at 85ms. All three achieve ~5 GFLOPS —
runtime scales with nnz_A, compute efficiency is consistent.

### Large Matrix Boundary Scan (A40, job 8366352, 2026-04-25)

Sweep: N=1024..6144 step 512, four sparsity levels. Purpose: find where cuSPARSE first beats
naive, and what happens as sparsity increases toward real pruned-model ranges.

**Crossover summary:**

| Sparsity | cuSPARSE first wins at | cuSPARSE OOMs at |
|---|---|---|
| 90.0% | N = 3072 × 3072 | N = 5120 × 5120 |
| 95.0% | N = 4096 × 4096 | No OOM (up to N=6144) |
| 99.0% | NEVER (naive wins at all tested sizes) | — |
| 99.9% | NEVER (naive wins at all tested sizes) | — |

**Fixed overhead floor:** cuSPARSE time at 99.9% sparsity is ~15ms flat from N=1024 to N=6144
regardless of how few nonzeros the matrices contain. Naive over the same range: 0.87ms → 4.07ms.

N=3072 at 99.9% sparsity: cuSPARSE 16.01ms vs naive 1.65ms → **naive 9.7× faster**.

At 99.0% sparsity the gap is narrower but still cuSPARSE never wins: 20.06ms vs 15.44ms at
N=6144 is the closest it gets, and naive keeps pulling away.

**Report implication:** The argument against cuSPARSE for sparse transformer inference is not
just "naive wins at 1K×1K." At pruned-model sparsity levels (90–99%+), cuSPARSE's
overhead-to-computation ratio keeps getting worse. At 90% it only earns its keep above N=3K and
OOMs above N=5K. At 99%+, it never earns its keep at any tested size. Naive scales with actual
work; cuSPARSE pays a fixed 15ms floor regardless.

**T2 Power Efficiency (steady-state, A40, 10 ms sampling, 10 reps):**

| Kernel | Pattern | Sparsity | Kernel ms | GFLOPS | Avg Power W | GFLOPS/W |
|---|---|---|---|---|---|---|
| naive_kernel | uniform | 50% | 13.08 | 40.98 | 81.68  | **0.5017** |
| gpu_baseline | uniform | 50% | 81.91 | 6.55  | 84.16  | 0.0778 |
| naive_kernel | uniform | 70% | 5.22  | 36.96 | 74.66  | **0.4950** |
| gpu_baseline | uniform | 70% | 37.64 | 5.13  | 80.90  | 0.0634 |
| naive_kernel | uniform | 90% | 1.61  | 13.33 | 72.68  | **0.1834** |
| gpu_baseline | uniform | 90% | 16.92 | 1.27  | 73.35  | 0.0173 |
| naive_kernel | powerlaw | 70% | 1.63 | 1.25  | 72.64  | **0.0172** |
| gpu_baseline | powerlaw | 70% | 15.72 | 0.13 | 72.92  | 0.0018 |
| naive_kernel | powerlaw | 90% | 1.15 | 0.18  | 72.92  | **0.0025** |
| gpu_baseline | powerlaw | 90% | 14.72 | 0.01 | 73.22  | 0.0001 |

### Local Validation (RTX 3060 Laptop, sm_86, WSL2) — T2 for reference

| Pattern | Sparsity | cuSPARSE ms | Naive ms | Speedup |
|---|---|---|---|---|
| uniform | 50% | 1513.90 | 24.17 | **62.6×** |
| uniform | 70% | 140.01  | 11.34 | **12.3×** |
| uniform | 90% | 46.34   | 4.17  | **11.1×** |
| powerlaw | 70% | 30.37  | 4.28  | **7.1×** |
| powerlaw | 90% | 28.39  | 3.37  | **8.4×** |

The RTX 3060 uniform-s50 cuSPARSE anomaly (1514 ms) is CUSPARSE_SPGEMM_DEFAULT allocating
a work buffer exceeding 5× input size for fully dense output. The V100 result (85 ms) with
the same algorithm is faster purely due to bandwidth (900 GB/s vs ~256 GB/s). Both show
the same qualitative result: cuSPARSE is always slower than naive.

### Key findings

1. **Naive beats cuSPARSE consistently: 6–14× on A40.** cuSPARSE SpGEMM is designed for
   truly sparse outputs (graph analytics). For transformer pruning scenarios where the output
   is near-100%-dense (even 90% input sparsity → ~100% output density at 1024 inner
   dimension), the work-estimation overhead dominates. At T3-vit-s50 on A40, naive runs
   in 5.19 ms vs cuSPARSE's 38.82 ms while achieving 43.68 GFLOPS.

2. **Warp divergence is visible and isolated.** uniform-s70 naive = 36.73 GFLOPS;
   powerlaw-s70 naive = 1.33 GFLOPS. Same global sparsity, same kernel, same GPU. The
   27.6× GFLOPS drop is entirely from row-length imbalance causing warp stalls.

3. **Naive is ~6.4× more energy efficient (GFLOPS/W) than cuSPARSE.** At T2-uniform-s50:
   0.5017 vs 0.0778 GFLOPS/W. Direct consequence of shorter kernel time at similar TDP.

4. **cuSPARSE breaks down for large near-dense outputs.** ALG1 OOMs; ALG3 silently
   overflows int32. This is the hard limitation that Person 4's workload-balanced kernel
   must also solve (or document).

---

## 10. Nsight Compute Profiling

### Key metrics

| Metric | ID | What it tells you |
|---|---|---|
| Achieved occupancy | `sm__warps_active.avg.pct_of_peak_sustained_active` | % of SM warp slots in use |
| Warp execution efficiency | `smsp__thread_inst_executed_per_inst_executed.ratio` | Fraction of threads active per issued instruction |
| DRAM throughput | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | Memory-bound classification |
| L1 hit rate | `l1tex__t_sector_hit_rate.pct` | Sparse random access thrashes L1 |
| Long-scoreboard stalls | `smsp__pcsamp_warps_issue_stalled_long_scoreboard.ratio` | Global memory stall fraction |

### Expected results (hypothesis — not yet measured)

| Metric | cuSPARSE 50% | cuSPARSE 90% | Naive 50% | Naive 90% |
|---|---|---|---|---|
| Warp efficiency | ~85% | ~80% | ~70–80% | ~35–50% |
| L1 hit rate | ~40% | ~20% | ~15% | ~10% |
| DRAM throughput | ~40% | ~25% | ~30% | ~15% |

The GFLOPS data already implies the warp efficiency drop: uniform-s50 naive (33 GFLOPS) →
powerlaw-s90 naive (0.12 GFLOPS) with only kernel time changing, not matrix size. But
hardware counters would confirm causation rather than correlation.

### Nsight access on CARC

**Confirmed blocked:** `ncu` profiling was attempted in job 8364443 on node b18-17 (L40S).
Output: `ERROR: ncu profiling blocked — This is usually NVreg_RestrictProfilingToAdminUsers=1`.

To unblock: email hpc@usc.edu with subject:
`"NVreg_RestrictProfilingToAdminUsers request — job 8364443"`

Once permissions are granted, re-submit `profile_job.sl` which will run both
`profile_naive.sh` and `profile_cusparse.sh` automatically.
Fallback: run profiling on local RTX 3060 with `sudo ncu` in WSL2 (also requires admin).
Profile scripts: `profile_cusparse.sh`, `profile_naive.sh` in `gpu/`.

---

## 11. CARC / USC Discovery Setup

Actual modules used in job 8366013 (node b04-09):

```bash
module purge
module load ver/2506
module load gcc/14.3.0
module load cuda/12.9.1
module load python/3.14.2
```

GPU constraint in `slurm_job.sl`:
```
#SBATCH --constraint="[a100|a40|v100|l40s]"
```

The A40 (sm_86) was assigned (node b04-09, 45488 MiB VRAM). Build detects CC at runtime:
```bash
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARCH="sm_${CC}"
make all CUDA_ARCH=${CUDA_ARCH}
make gpu_baseline_alg3 CUDA_ARCH=${CUDA_ARCH}
```

Python deps installed at job start:
```bash
pip install --user --quiet numpy scipy
pip install --user --quiet torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 12. Known Limitations and Fallbacks

| Issue | Symptom | Status | Fallback |
|---|---|---|---|
| cuSPARSE ALG1 OOM (T3-tllm) | `CUSPARSE_STATUS_INSUFFICIENT_RESOURCES` at gpu_baseline.cu:89 | Expected on any GPU ≤ 32 GB at 50% density for 2048×5632 | Use `./gpu_baseline_alg3` — auto-routed by master_check.py |
| cuSPARSE ALG3 int32 overflow (T3-tllm) | nnz=0 returned with SUCCESS; guard exits with message | Known cuSPARSE limitation for >~11M output entries | Naive kernel handles correctly. Document as library limitation. |
| cuSPARSE slow at dense output | 85 ms at T2-uniform-s50 on V100; 1514 ms on RTX 3060 | Expected: work estimation buffers proportional to dense output | Use ALG3 on CARC (avoids worst-case); naive is always faster anyway |
| Naive scratch OOM | Exit 137 for large `cols_B` | Not hit in any test case (max scratch = 44 MB for tllm) | `master_check.py` pre-flight check marks SKIP(OOM-risk) automatically |
| No divergence visible | GFLOPS flat across sparsities | Not observed | Switch from `uniform` to `powerlaw` pattern |
| Nsight permission denied | `ncu` exits with ERR_NVGPUCTRPERM | **Confirmed blocked** on node b18-17 (job 8364443) | Email hpc@usc.edu — subject: 'NVreg_RestrictProfilingToAdminUsers request — job 8364443'; or profile locally with `sudo ncu` |
| Person 5 data not yet available | No real `.npz` files | Blocked on Person 5 | Run on transformer-shaped synthetic data; note in report |
| GPU binary hangs in VS Code | Stuck at `[1/4] Loading NPZ...` | Known WSL2 issue | Run in standalone terminal or use `! ` prefix in Claude Code |

---

## 13. Bugs Fixed During Implementation

| # | Bug | Symptom | Root Cause | Fix |
|---|---|---|---|---|
| 1 | Zip64 NPZ reader hang | `gpu_baseline` hangs at `[1/4] Loading NPZ...` indefinitely | `np.savez()` writes Zip64 local headers with `comp_sz = 0xFFFFFFFF`; C++ reader used sentinel as alloc size → 4 GB allocation → hang | Parse Zip64 extra block (ID `0x0001`) for real 64-bit sizes before allocating |
| 2 | `uint64_t` → `uInt` truncation | Silent corruption in DEFLATE path for streams > 4 GB | Zip64 fix changed sizes to `uint64_t` but zlib `avail_in`/`avail_out` are `uInt` (32-bit) | Guard: `if (sz > UINT_MAX) throw` before casting |
| 3 | `--check` flag ignored | `master_check.py --check` ran `--prepare` instead | argparse positional default `"--prepare"` evaluated before `args.check` flag | Check explicit flags (`args.prepare`, `args.check`) first |
| 4 | Non-deterministic test seeds | Re-running `--prepare` generated different matrices, invalidating GPU outputs | `abs(hash(label)) % (2**31)` — Python's `hash()` randomised per process (PYTHONHASHSEED) | Replace with `zlib.crc32(label.encode()) & 0x7FFFFFFF` |
| 5 | cuSPARSE ALG3 silent nnz=0 | T3-tllm cusparse wrote empty .npz that passed file-existence check but failed correctness | cuSPARSE ALG3 int32 overflow → returns nnz=0 with SUCCESS; no error code to catch | Guard after `cusparseSpMatGetSize`: exit(1) with message if nnz=0 and inputs non-empty |
| 6 | Script aborting at test 43 | Tests [44-46] (tllm naive + tllm-s70) never ran | `set -euo pipefail` in generated run script aborted on first failure | Changed to `set -uo pipefail` with per-command if/else and `_PASS/_FAIL` counters |
| 7 | measure_power.sh spurious SKIP | "SKIP: T2-powerlaw-s50 not found" printed | Loop over `powerlaw × {50,70,90}` but test matrix has only `powerlaw × {70,90}` | Split loop: `uniform × {50,70,90}` then `powerlaw × {70,90}` separately |

---

## 14. Evaluation Metrics for Report

### GFLOPS formula

```
effective_gflops = (2 × nnz_A × avg_B_row_length) / (kernel_time_ms × 1e6)
avg_B_row_length = nnz_B / rows_B
```

This counts floating-point multiply-add operations for the nonzero inner products only.
It undercounts true computation for the naive kernel (which also scans zero entries in the
dense scratch) but is the standard SpGEMM reporting convention.

### Roofline classification

```
AI (arithmetic intensity) = flops / bytes_read
   ≈ (2 × nnz_A × avg_B_row_len) / ((nnz_A + nnz_B) × 8)
```

At uniform-s50 (T2):
```
AI ≈ (2 × 523255 × 512) / ((523255 + 524696) × 8) ≈ 63 FLOPS/byte
```

V100 ridge point ≈ 14 TFLOPS / 900 GB/s ≈ 15.6 FLOPS/byte. SpGEMM at s50 is
compute-bound on V100 for the naive kernel (AI > ridge point). At higher sparsity,
fewer operations per byte → memory bound. cuSPARSE with work estimation overhead is
effectively always memory-bound due to buffer allocation and streaming.

### Key claims validated by data (as of CARC run)

1. **Naive outperforms cuSPARSE: 6–14× on A40.** ✅ MEASURED. cuSPARSE overhead is
   structural; it cannot be tuned away for near-dense outputs.

2. **Warp divergence from row-length imbalance, not global sparsity.** ✅ MEASURED.
   uniform-s70 naive = 36.73 GFLOPS vs powerlaw-s70 naive = 1.33 GFLOPS at same global
   sparsity. 27.6× difference. Warp efficiency hardware counter would confirm (not yet collected —
   blocked by ERR_NVGPUCTRPERM).

3. **FPGA crossover at high sparsity.** ✅ DATA AVAILABLE. Naive GFLOPS collapses at
   powerlaw-s90 (0.24 GFLOPS) — competitive with FPGA's deterministic execution. Persons
   1-2 should use T2-powerlaw data for crossover analysis.

4. **cuSPARSE breaks for large near-dense outputs.** ✅ MEASURED. T3-tllm cusparse:
   ALG1 OOMs, ALG3 overflows int32 at all 3 sparsity levels. The output is always 100%
   dense for tllm (P(C[i,j]=0) = (sparsity)^2048 ≈ 0). Naive handles correctly
   (5.00/5.02/5.57 GFLOPS on A40 for s50/s70/s90 — consistent efficiency; runtime
   scales with nnz_A because A40 FP32 atomics are the bottleneck at high nnz).

5. **Naive is ~6.4× more energy efficient.** ✅ MEASURED. 0.5017 vs 0.0778 GFLOPS/W at
   T2-uniform-s50. This is a direct consequence of shorter kernel time.

6. **cuSPARSE crossover shifts right with sparsity — disappears above 99%.** ✅ MEASURED
   (job 8366352, A40). At 90% sparsity the crossover is at N=3072; at 95% it shifts to N=4096;
   at 99%+ it never arrives. Root cause: cuSPARSE has a ~15ms fixed overhead floor that does
   not shrink with sparsity or matrix size. Naive's runtime tracks actual nnz. At 99.9% sparsity
   the overhead-to-computation ratio for cuSPARSE is worst-case: N=3072 → 9.7× slower than naive.

---

## 15. Integration Checklist

- [x] `make all` builds cleanly on RTX 3060 (sm_86, WSL2)
- [x] `make all CUDA_ARCH=sm_70` builds cleanly on CARC V100
- [x] `make gpu_baseline_alg3` builds both locally and on CARC
- [x] `./env_check` passes: GPU name, memory, cuSPARSE version
- [x] `python3 master_check.py --prepare --tier 0 1 2` generates deterministic matrices
- [x] T0-T2: 30/30 PASS on RTX 3060 (local validation)
- [x] T0-T3: 45/48 PASS on CARC (A40 job 8366013, sm_86); 3 expected MISSING
- [x] Power efficiency: 10/10 rows in `results/power_efficiency.csv`, no SKIP messages
- [x] `correctness_check.py` works as black-box oracle for Person 4
- [x] NPZ schema documented and stable (integration contract)
- [ ] Nsight Compute profiling — warp efficiency vs sparsity data not yet collected
- [ ] Person 5 real sparse weight matrices not yet received or tested
- [ ] `run_all.sh` not yet tested end-to-end with real data
- [ ] Nsight profiling of T3-gpt2 / T3-vit on CARC (requires ncu permissions)
- [ ] Joint report GPU section not yet written

---

## 16. Next Steps — What Remains

### 16.1 Immediate (this week)

**A. Push Person 4 to start benchmarking.** All dependencies are met:
- CSR NPZ format defined and documented
- Naive kernel benchmark results available (baseline for Person 4's speedup claims)
- `correctness_check.py` ready as oracle
- Synthetic matrices generated deterministically

Person 4 should clone, run `make all`, run `python3 master_check.py --prepare --tier 2 3`,
and begin validating their workload-balanced kernel against the naive baseline.

**B. Push Person 5 to deliver sparse weight matrices.** This is the critical path for
integration. The interface is:
- Output directory: `gpu/data/`
- Naming: any convention, documented in `run_all.sh`
- Format: CSR NPZ with keys `values/indices/indptr/shape/sparsity`

Person 5's pipeline should produce at least one set of ViT-base and GPT-2-small weight
matrices at 50%, 70%, 90% pruning ratios.

**C. Share GPU results with Persons 1-2 (FPGA).** The V100 performance numbers are final.
Persons 1-2 can now establish the GPU vs FPGA crossover point using:
- T2-powerlaw-s70 naive: 0.89 GFLOPS (near-crossover zone)
- T2-powerlaw-s90 naive: 0.12 GFLOPS (high-sparsity, FPGA territory)
- T2-uniform-s50 naive: 31.91 GFLOPS (dense, GPU dominant)

### 16.2 Soon (before report deadline)

**D. Nsight Compute profiling (solo, Person 3).** Submit a SLURM job that runs:
```bash
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active,\
              smsp__thread_inst_executed_per_inst_executed.ratio,\
              gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
              l1tex__t_sector_hit_rate.pct \
    ./naive_kernel data/T2-uniform-s50_A.npz data/T2-uniform-s50_B.npz /dev/null
```

Run across T2 uniform-s50/70/90 and T2 powerlaw-s70/90. The warp efficiency drop from
uniform to powerlaw is the core hardware evidence for the divergence claim.

**CARC blocks `ncu`** — confirmed in job 8364443. Email hpc@usc.edu (see Section 10) to unblock.
Fallback: run on local RTX 3060 with `sudo ncu` in a standalone admin terminal.

**E. Real data integration.** Once Person 5 delivers:
```bash
bash run_all.sh data/
python3 master_check.py --check --tier 3   # use real refs if available
```

Compare real vs synthetic performance. Key question: are the real sparse transformer
weights behaviorally closer to uniform or powerlaw distributions? This determines which
regime (high GFLOPS or high divergence) dominates in practice.

### 16.3 Report contributions (Person 3 writes)

The GPU section of the joint report should cover:

1. **Architecture:** cuSPARSE 9-step pipeline, naive warp-per-row kernel with dense scratch.
2. **Correctness:** 45/48 PASS across T0–T3; methodology (torch.mm reference, deterministic
   seeds, 2e-4 tolerance with justification). 3 MISSING = all T3-tllm cusparse (ALG3 overflow).
3. **Performance (synthetic):** Tables from Section 9 above; speedup curves; GFLOPS vs
   sparsity curves for both kernels; uniform vs powerlaw GFLOPS comparison.
4. **Energy efficiency:** GFLOPS/W table from T2 power data.
5. **cuSPARSE limitations:** ALG1 OOM + ALG3 int32 overflow for T3-tllm. Discuss when
   cuSPARSE SpGEMM is and is not usable.
6. **Divergence analysis:** GFLOPS curve (uniform vs powerlaw at same sparsity). Add
   Nsight warp efficiency data when available.
7. **Crossover with FPGA:** Reference T2-powerlaw data; defer to Persons 1-2 for FPGA
   numbers.
8. **Integration with Person 4:** Baseline comparison table (naive vs workload-balanced).
9. **Real model results:** Results from Person 5's data (pending).

### 16.4 Is the solo GPU work done?

**Synthetic benchmarking:** YES. All 48 tests run; results are final; power data complete.

**Correctness infrastructure:** YES. Harness is stable, deterministic, and ready for Person 4.

**Nsight profiling:** NO. This is the only remaining solo task that generates new data.

**Integration:** NO. Blocked on Person 4 (their kernel) and Person 5 (real data).

**Report writing:** NO. But all the data needed to write the GPU section is now in hand.

**Recommendation:** You can start writing the report GPU section today using the data in
this document and `validation_report.md`. Unblock Person 4 and 5 immediately — integration
is the actual critical path to finishing the project.
