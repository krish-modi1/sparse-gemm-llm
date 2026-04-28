# GPU SpGEMM Acceleration: cuSPARSE vs. Warp-Row Kernel vs. Dense GEMM
## EE 451 — Sparse-Sparse GEMM Acceleration (GPU Section)
**Team:** Jeena Mahajan, Anchal Srivastava, Anusha Madapura, Varun Manjunath, Krish Modi  
**Hardware:** NVIDIA Tesla V100-PCIE-32GB (sm_70) — USC CARC  
**Platform:** CUDA 12.9.1, cuSPARSE 12.5.1.0, GCC 14.3.0

---

## 1. Introduction & Motivation

Transformer architectures dominate modern deep learning from vision (ViT) to language models
(GPT-2, TinyLlama). Pruning techniques such as Wanda [Sun et al., ICLR 2024] and SparseGPT
[Frantar & Alistarh, ICML 2023] zero out 50–90% of weight values. When activation sparsity is
also present, the core weight matrix multiplications become Sparse-Sparse GEMM (SpGEMM)
operations — multiplying two sparse CSR matrices to produce a sparse output.

Accelerating SpGEMM on GPU is non-trivial for three reasons. First, standard SIMD execution
requires all 32 threads in a warp to follow the same instruction path; sparse rows of unequal
length force the warp to wait for the longest row, leaving threads idle — **warp divergence**.
Second, CSR access patterns are irregular: column indices arrive in unpredictable order,
preventing the coalesced 128-byte cache-line reads that maximize GPU memory bandwidth.
Third, for moderately sparse matrices, the overhead of a sparse kernel may exceed the savings
from skipping zeros — making a brute-force dense GEMM competitive or even faster.

Two GPU SpGEMM paths exist: (1) NVIDIA's cuSPARSE library (`cusparseSpGEMM` ALG1/ALG3),
which uses sophisticated hash-based workspace scheduling but incurs significant fixed-cost
dispatch overhead; and (2) a custom warp-per-row kernel that is simpler but avoids that
overhead at the cost of warp divergence. A third path — expanding both matrices to dense and
running a standard non-tiled GEMM — serves as the critical baseline that tests whether sparsity
exploitation is worth the overhead at all.

**Contributions of this work:**
- cuSPARSE baseline (`gpu_baseline.cu`) — `cusparseSpGEMM` with ALG1 and ALG3 variant
- Warp-row kernel (`warp_row_kernel.cu`) — two-pass CSR×CSR, one warp per output row
- Dense GEMM baseline (`dense_kernel.cu`) — non-tiled GEMM on expanded dense matrices;
  GFLOPS reported as 2×M×K×N (full FLOPs, not nnz-based), providing an algorithmic apples-to-apples
  comparison with the two sparse kernels (none of the three use shared-memory tiling)
- Crossover analysis: 44 configurations (N=1024–6144, four sparsity levels)
- Real-data SpGEMM on 54 transformer layer pairs from ViT, GPT-2, TinyLlama (162 invocations)
- Power efficiency (GFLOPS/W) on 18 layer-sparsity configurations × 3 kernels
- Post-pruning language model perplexity evaluation (GPT-2, TinyLlama)

**Hypotheses (from final proposal):**

- **H1 (Utilization gap):** FPGA simulation achieves higher compute utilization than GPU at
  70–90% sparsity, where GPU warp divergence causes measurable idle time.
- **H2 (GPU competitive with batching):** GPU is competitive or superior at ~50% sparsity in
  batch-rich settings where SM occupancy improves.
- **H3 (Balanced kernel bridges gap):** The workload-balanced CUDA kernel narrows the GPU–FPGA
  gap by mitigating intra-warp load imbalance.
- **H4 (GPU–FPGA crossover):** A crossover exists: GPUs are preferable for batched, moderately
  sparse inference; FPGAs for latency-sensitive, highly sparse, single-batch inference.

---

## 2. Related Work

**cuSPARSE [NVIDIA, 2025]** provides `cusparseSpGEMM` with ALG1 (hash-based symbolic phase)
and ALG3 (adds memory estimation, handles larger intermediate products). Both use int32
workspace offsets, creating a hard overflow limit at ~2.1B intermediate partial products.

**SIGMA [Qin et al., HPCA 2020]** proposes an FPGA accelerator with a Benes distribution
network and flexible adder trees for irregular SpGEMM — the architectural inspiration for the
FPGA portion of this project. The GPU warp-row kernel is the direct GPU analogue.

**Wanda [Sun et al., ICLR 2024]** prunes by activation×weight magnitude, producing irregular
unstructured sparsity in transformer weights. All real-data matrices in this study use Wanda.

**SparseGPT [Frantar & Alistarh, ICML 2023]** is an alternative one-shot pruning method. Both
Wanda and SparseGPT produce the sparsity regime of interest; Wanda was selected for its
simplicity and reproducibility.

---

## 3. Technical Approach

### 3.1 Sparse Matrix Format

All matrices are stored in Compressed Sparse Row (CSR) format:
- `values[nnz]` — float32 nonzero values
- `indices[nnz]` — column indices of each nonzero
- `indptr[rows+1]` — row start pointers (indptr[i] to indptr[i+1] gives row i's nonzeros)

CSR enables fast row-wise iteration in the warp-row kernel and is natively supported by
cuSPARSE. Files are serialized as NumPy `.npz` with additional `shape` and `sparsity` fields.

### 3.2 cuSPARSE Baseline (`gpu_baseline.cu`)

Three-phase cuSPARSE SpGEMM workflow:

```
1. cusparseSpGEMM_workEstimation()  // estimate workspace size
2. cusparseSpGEMM_compute()         // symbolic + numeric phases
3. cusparseSpGEMM_copy()            // finalize output CSR
```

**ALG1** (default): workspace-optimal, used for all layers except TinyLlama DG.
**ALG3** (`-DUSE_ALG3`): adds memory estimation; required for 2048×5632 inner dimension.

**int32 overflow:** cuSPARSE's symbolic phase counts intermediate partial products as int32.
When total products exceed 2³¹−1 ≈ 2.1B, offsets wrap silently — `compute` returns success
but writes `nnz_C=0`. This affects: ViT/GPT-2 MLP at 50% (~1.81B products), TinyLlama QO
at 50% (~2.1B), and TinyLlama DG at ≤70% (3.5–6B).

**Time complexity:** O(nnz_A × nnz_B / rows_B) for the numeric phase, plus a fixed ~15–21 ms
symbolic workspace overhead regardless of actual nnz.

### 3.3 Warp-Row Kernel (`warp_row_kernel.cu`)

Each output row i is assigned to one warp (32 threads). A dense scratch buffer of size
`cols_B` floats is allocated per row in global memory.

```
for row i (one warp per row):
  scratch[0..cols_B-1] = 0
  for each nonzero (i, k, val_A) in row i of A:     // sequential within-warp
    for each nonzero (k, j, val_B) in row k of B:   // 32-thread warp-parallel
      atomicAdd(&scratch[j], val_A * val_B)          // float32 atomic
  __syncwarp()
  collect nonzeros from scratch into CSR output      // warp-parallel scan
```

**Two-pass design:** Pass 1 counts nnz per output row (fills `indptr_C`). CUB prefix sum
computes the final indptr. Pass 2 fills `values_C` and `indices_C`.

**Space complexity:** O(rows_A × cols_B) for the dense scratch buffer — this becomes the
dominant cost for large non-square matrices. A 512 MB guard exits early if exceeded.

**Time complexity:** O(nnz_A × nnz_B / rows_B) compute, same asymptotic as cuSPARSE but with
no fixed overhead. Warp divergence adds a practical multiplier proportional to row-length
variance.

### 3.4 Dense GEMM Baseline (`dense_kernel.cu`)

Both CSR inputs are expanded to row-major dense format on GPU, then multiplied with a
non-tiled GEMM kernel — visiting every element including zeros:

```
// Phase 1: CSR → dense (not timed, runs before kernel timer starts)
csr_to_dense<<<...>>>(indptr, indices, values, d_dense, rows, cols);

// Phase 2: Non-tiled dense GEMM (timed with cudaEvent)
__global__ void dense_gemm(A, B, C, rows_A, K, cols_B):
    row = blockIdx.y * 16 + threadIdx.y
    col = blockIdx.x * 16 + threadIdx.x
    acc = 0.0f
    for k in 0..K-1:
        acc += A[row * K + k] * B[k * cols_B + col]  // direct global memory reads
    C[row * cols_B + col] = acc
```

No shared memory tiling — threads read A and B directly from global memory. This matches
the same optimization level as the warp-row kernel (no shared memory reuse), enabling a
clean algorithmic comparison where the only variable is how sparsity is exploited.

**GFLOPS definition:** `2 × rows_A × K × cols_B / (kernel_ms × 1e6)` — counts all M×K×N
operations including those on zero elements. Not directly comparable to the nnz-based sparse
GFLOPS; reported separately to show the brute-force compute cost.

**OOM guard:** exits if A_dense + B_dense + C_dense > 8192 MiB.

### 3.5 Effective GFLOPS Metric (Sparse Kernels)

For cuSPARSE and warp_row, GFLOPS counts only operations on nonzeros:

```
effective_GFLOPS = 2 × nnz_A × (nnz_B / rows_B) / (kernel_ms × 1e6)
```

This makes warp_row and cuSPARSE directly comparable. Dense GFLOPS use the full M×K×N
formula and are excluded from sparse-kernel comparisons (Sections 7.3–7.6).

---

## 4. Parallelization Design

### 4.1 Decomposition Strategy

The **warp-row kernel** uses 1D row decomposition: each warp handles one complete output row
independently. For a 768×768 output (ViT QK), 768 warps are active across 24 thread blocks.

The **dense kernel** uses 2D tile decomposition: each 16×16 thread block computes one output
tile. Grid = (⌈cols_B/16⌉ × ⌈rows_A/16⌉) blocks. No shared memory — each thread reads
directly from global memory.

**cuSPARSE** manages its own internal decomposition (tile-based hash buckets in ALG1).

### 4.2 Data Dependencies

- Matrices A and B are read-only throughout; no write hazards on inputs.
- Output CSR arrays (`indptr_C`, `indices_C`, `values_C`) are written by disjoint warps
  with no overlap after the first-pass CUB prefix sum — no inter-row write hazards.
- Within a warp, `atomicAdd` on the dense scratch handles column index collisions from
  multiple threads writing to the same output column simultaneously.
- The dense kernel requires no atomics — each thread owns exactly one output element.

### 4.3 Load Imbalance

The critical parallel challenge is **irregular row lengths**. In the warp-row kernel, all 32
threads in a warp must complete before the warp is released. If one row has 10× more
nonzeros than the average, the warp assigned to it serializes while others wait.

**Measured evidence from synthetic 1024×1024 matrices at 70% sparsity:**

| Pattern | Sparsity | warp_row GFLOPS | warp_row GFLOPS/W |
|---------|----------|-----------------|-------------------|
| Uniform | 50% | 40.98 | 0.501 |
| Uniform | 70% | 36.96 | 0.495 |
| Power-law | 70% | 1.25 | 0.017 |
| Power-law | 90% | 0.18 | 0.002 |

The **30× GFLOPS drop** from uniform to power-law at identical 70% global sparsity directly
confirms warp divergence as the dominant bottleneck under unstructured sparsity distributions.
This motivates Person 4's workload-balanced kernel.

The dense kernel has zero divergence: all threads in every block execute the same instruction
sequence regardless of input sparsity.

### 4.4 Synchronization

- `atomicAdd(float*)` within each warp for scratch-buffer accumulation (warp_row).
- `__syncwarp()` between scatter and gather phases (warp_row).
- No global barriers between rows — rows are fully independent in all kernels.
- cuSPARSE manages its own internal synchronization inside the library calls.

### 4.5 Communication

All data resides on-device (GPU global memory) throughout kernel execution. No host↔device
transfers occur during timed regions. PCIe transfer costs are excluded from all reported
kernel times. Within-warp communication is implicit through the warp execution model.

---

## 5. Implementation Details

### 5.1 Platform

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA Tesla V100-PCIE-32GB, 32 GB HBM2, 5120 CUDA cores (sm_70) |
| Peak FP32 | 14.1 TFLOPS |
| Memory bandwidth | 900 GB/s HBM2 |
| Host | USC CARC HPC cluster |
| CUDA | 12.9.1 |
| cuSPARSE | 12.5.1.0 |
| Compiler | nvcc -O3 -std=c++17 -arch=sm_70 -lineinfo |
| Python | 3.14.2 (data preparation, validation) |

### 5.2 Key Build Targets

```makefile
gpu_baseline      : cuSPARSE ALG1 (default for all layers except tllm_dg)
gpu_baseline_alg3 : cuSPARSE ALG3 (-DUSE_ALG3, for TinyLlama down×gate)
warp_row_kernel   : warp-per-row SpGEMM
dense_kernel      : non-tiled dense GEMM baseline
env_check         : GPU smoke test
```

```bash
make all CUDA_ARCH=sm_70
make gpu_baseline_alg3 CUDA_ARCH=sm_70
```

### 5.3 Kernel Parameters

| Parameter | Value |
|-----------|-------|
| warp_row block size | 1024 threads (32 warps × 32 threads) |
| warp_row warps per row | 1 |
| warp_row grid | ⌈rows_C / 32⌉ blocks |
| warp_row scratch buffer | cols_B × rows_A × 4 bytes (global memory) |
| warp_row scratch guard | 512 MB maximum |
| Dense block dimensions | 16×16 threads (256 per block) |
| Dense grid | (⌈cols_B/16⌉ × ⌈rows_A/16⌉) blocks |
| Dense shared memory | None (non-tiled) |
| Dense OOM guard | 8192 MiB (A + B + C dense buffers) |
| Correctness tolerance | 2×10⁻⁴ |

### 5.4 Data Pipeline

| Model | Pruning | Dataset | Layers | Matrix A | Matrix B |
|-------|---------|---------|--------|----------|----------|
| ViT-B/16 | Wanda | CIFAR-100 | 0, 5, 11 | query (768×768) / intermediate (3072×768) | key (768×768) / output (768×3072) |
| GPT-2 | Wanda | WikiText-2 | 0, 5, 11 | c_attn (2304×768) / c_fc (3072×768) | c_proj (768×768) / c_proj_mlp (768×3072) |
| TinyLlama-1.1B | Wanda | WikiText-2 | 0, 10, 21 | q_proj (2048×2048) / down_proj (2048×5632) | o_proj (2048×2048) / gate_proj (5632×2048) |

---

## 6. Experimental Setup

### 6.1 Hardware

All measurements were taken on a single CARC node:
```
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
```
Assigned: **NVIDIA Tesla V100-PCIE-32GB** (32 GB HBM2, sm_70, 14.1 TFLOPS FP32, 900 GB/s).

### 6.2 Correctness Validation

For each kernel invocation a CPU reference is computed via `torch.mm` and stored as the
ground truth. After the GPU run the output CSR is deserialized and compared element-wise:

```
max_error = max(|C_gpu[i,j] - C_ref[i,j]|) for all (i, j)
PASS if max_error < 2e-4
```

### 6.3 Timing Methodology

Each binary reports the kernel-only elapsed time, excluding host↔device transfers and
workspace allocation. Times are captured from `cudaEvent` pairs wrapping only the compute
calls. Single-run timing after one warm-up pass. For power measurement, 10 consecutive
kernel runs are executed under continuous `nvidia-smi` sampling (10 ms interval).

### 6.4 Power Measurement

`nvidia-smi --query-gpu=power.draw --loop-ms=10` samples board-level power every 10 ms
across 10 repeated runs. Average power is computed over all samples. GFLOPS/W is derived
from the last run's GFLOPS (fully warmed state). Accuracy: ±5 W — acceptable for
order-of-magnitude comparisons.

**Note on dense GFLOPS/W:** Dense GFLOPS use full M×K×N counts, inflating GFLOPS/W relative
to nnz-based sparse GFLOPS/W. Dense values are included in Figure 4 (log scale) and discussed
separately to avoid misleading direct comparisons.

### 6.5 Reproducibility

```bash
cd gpu/
sbatch master_job.sl
```
Reproduces all result CSVs on CARC. Crossover matrix seeds are deterministic (CRC32 of
configuration string). Results are version-controlled as `gpu/crossover_results.csv`,
`gpu/real_data_timing.csv`, `gpu/real_data_results.csv`, and `gpu/power_efficiency.csv`.

### 6.6 Metrics Not Collected Due to CARC Restrictions

| Metric | Proposal source | Substitute used |
|--------|----------------|-----------------|
| Warp execution efficiency (`sm__warps_active`) | Nsight Compute | 30× GFLOPS gap between uniform and power-law sparsity (Section 4.3) |
| Achieved SM occupancy | Nsight Compute | Not available — noted as limitation |
| Cache hit ratio | Nsight Compute | Not available |
| Device memory bandwidth | bandwidthTest | V100 datasheet 900 GB/s — used in roofline (Section 8.5) |

---

## 7. Results

### 7.1 Correctness Summary

| Model | Kernel | PASS | MISSING (int32 OVF) | FAIL |
|-------|--------|------|----------------------|------|
| ViT | cuSPARSE | 6 | 3 (vit_mlp s50, all layers) | 0 |
| ViT | warp_row | 9 | 0 | 0 |
| ViT | Dense | 9 | 0 | 0 |
| GPT-2 | cuSPARSE | 6 | 3 (gpt2_mlp s50, all layers) | 0 |
| GPT-2 | warp_row | 9 | 0 | 0 |
| GPT-2 | Dense | 9 | 0 | 0 |
| TinyLlama | cuSPARSE | 3 | 9 (qo s50×3; dg s50+s70×3 each) | 0 |
| TinyLlama | warp_row | 9 | 0 | 0 |
| TinyLlama | Dense | 9 | 0 | 0 |
| **Total** | **All** | **147** | **15** | **0** |

All 15 MISSING cases are expected cuSPARSE int32 overflow. warp_row and dense produce correct
output for all 54 layer pairs at all sparsities. Max error: warp_row 4.77×10⁻⁶, dense
1.82×10⁻⁶ — well within the 2×10⁻⁴ tolerance.

### 7.2 Crossover Analysis: Three-Kernel Race on Synthetic Matrices

N=1024–6144 (step 512, 11 values per sparsity). Random uniform sparse square matrices.

| Sparsity | Dense wins | warp_row wins | cuSPARSE wins | Notes |
|----------|-----------|---------------|---------------|-------|
| 90% | **11/11** | 0 | 0 (OOM N≥5120) | Dense dominates all sizes |
| 95% | 3/11 | 3/11 (N=1536–2560) | **5/11** (N≥4096) | Three-way crossover |
| 99% | 1/11 (N=1536) | **10/11** | 0 | warp_row wins above N=1024 |
| 99.9% | 0 | **11/11** | 0 | warp_row wins all |

**Key finding — cuSPARSE wins at 95% sparsity for large N (≥4096).** At N=4096, density=5%,
cuSPARSE (66.8 ms) beats both warp_row (107 ms) and dense (72 ms). cuSPARSE's work scheduler
efficiently handles the larger nnz at 5% density once its ~20 ms fixed overhead is amortized
by the larger problem size.

**At 95% sparsity, a genuine three-way crossover exists:**
- N=1024: dense wins (1.10 ms)
- N=1536–2560: warp_row wins (1.99–15.0 ms)
- N=3072–3584: dense wins again (32.9–51.9 ms)
- N≥4096: cuSPARSE wins (66.8–182.6 ms)

**At 90% sparsity, dense wins all 11 configurations.** The non-tiled dense kernel achieves
~1800 GFLOPS on V100 (L2 cache absorbs small matrices), while warp_row reaches only 2–30
GFLOPS due to irregular CSR access. At 10% density, skipping 90% of multiplications cannot
overcome this throughput gap.

Selected timing (crossover transitions):

| Sparsity | N | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Winner |
|----------|---|--------------|--------------|------------|--------|
| 90% | 1024 | 131.5 | 2.46 | **1.24** | dense |
| 90% | 4096 | 215.4 | 420.2 | **71.8** | dense |
| 90% | 6144 | OOM | 1750.6 | **254.8** | dense |
| 95% | 1024 | 21.5 | 1.33 | **1.10** | dense |
| 95% | 1536 | 22.2 | **1.99** | 3.93 | warp_row |
| 95% | 2560 | 32.1 | **15.0** | 18.7 | warp_row |
| 95% | 3072 | 39.2 | 34.6 | **32.9** | dense |
| 95% | 4096 | **66.8** | 107.0 | 72.0 | cuSPARSE |
| 95% | 6144 | **182.6** | 435.8 | 255.3 | cuSPARSE |
| 99% | 1024 | 20.3 | **0.94** | 1.09 | warp_row |
| 99% | 1536 | 20.0 | 5.09 | **3.93** | dense (anomaly) |
| 99% | 6144 | 24.6 | **21.2** | 275.6 | warp_row |
| 99.9% | 1536 | 19.4 | **1.07** | 3.94 | warp_row |
| 99.9% | 6144 | 19.6 | **3.73** | 254.7 | warp_row |

### 7.3 Real-Data Performance: ViT

Averages across layers 0, 5, 11. QK: query(768×768) × key(768×768). MLP: intermediate(3072×768) × output(768×3072).

| Layer | Sparsity | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|--------------|------------|---------|
| QK | 50% | 45.1 | 7.94 | **0.51** | dense **15×** vs warp_row |
| QK | 70% | 27.7 | 3.84 | **0.51** | dense **7.5×** vs warp_row |
| QK | 90% | 22.4 | 2.62 | **0.52** | dense **5.0×** vs warp_row |
| MLP | 50% | INT32 OVF | 750.1 | **8.08** | dense **93×** vs warp_row |
| MLP | 70% | 212.9 | 273.1 | **8.08** | dense **34×** vs warp_row |
| MLP | 90% | 35.6 | 28.3 | **8.09** | dense **3.5×** vs warp_row |

Dense wins all six ViT configurations. At QK 90%, dense (0.52 ms) vs warp_row (2.62 ms)
despite warp_row skipping 90% of multiplications — the 768×768 matrices fit in V100 L2 cache.

### 7.4 Real-Data Performance: GPT-2

Averages across layers 0, 5, 11. Attn: c_attn(2304×768) × c_proj(768×768). MLP: c_fc(3072×768) × c_proj_mlp(768×3072).

| Layer | Sparsity | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|--------------|------------|---------|
| Attn | 50% | 87.0 | 26.8 | **1.41** | dense **19×** vs warp_row |
| Attn | 70% | 41.7 | 11.4 | **1.41** | dense **8.1×** vs warp_row |
| Attn | 90% | 24.8 | 2.27 | **1.40** | dense **1.6×** vs warp_row |
| MLP | 50% | INT32 OVF | 999.1 | **8.09** | dense **123×** vs warp_row |
| MLP | 70% | 214.0 | 365.7 | **8.09** | dense **45×** vs warp_row |
| MLP | 90% | 38.3 | 37.5 | **8.09** | dense **4.6×** vs both |

At GPT-2 Attn 90%, warp_row (2.27 ms) is only 1.6× slower than dense (1.40 ms) — the
closest any sparse kernel gets to dense in the real-data results.

### 7.5 Real-Data Performance: TinyLlama

Averages across layers 0, 10, 21. QO: q_proj(2048×2048) × o_proj(2048×2048). DG: down_proj(2048×5632) × gate_proj(5632×2048).

| Layer | Sparsity | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|--------------|------------|---------|
| QO | 50% | INT32 OVF | 740.4 | **8.87** | dense **83×** vs warp_row |
| QO | 70% | 215.2 | 213.3 | **8.86** | dense **24×** vs warp_row |
| QO | 90% | 41.2 | 24.3 | **9.16** | dense **2.7×** vs warp_row |
| DG | 50% | INT32 OVF | 3228.6 | **25.98** | dense **124×** vs warp_row |
| DG | 70% | INT32 OVF | 1111.2 | **26.06** | dense **43×** vs warp_row |
| DG | 90% | **82.2** | 121.8 | 26.06 | dense **3.2×** vs cuSPARSE |

TinyLlama DG at 90% is the only configuration where cuSPARSE (82.2 ms) outperforms warp_row
(121.8 ms), though dense still wins at 26.1 ms. The non-square shape (2048×5632 inner dim)
and larger nnz suit cuSPARSE's work scheduler.

Dense wins all 54 real-data configurations across all three models.

### 7.6 Energy Efficiency (GFLOPS/W)

Power measured at layer 5 via nvidia-smi 10 ms sampling. Sparse GFLOPS/W uses nnz-based
FLOPs; dense uses full M×K×N FLOPs (not directly comparable — see Figure 4, log scale).

| Pair | Sparsity | cuSPARSE | warp_row | Dense | warp_row vs cuSPARSE |
|------|----------|----------|----------|-------|----------------------|
| vit_qk | 50% | 0.114 | 0.676 | 43.6 | **warp_row 5.9×** |
| vit_qk | 70% | 0.066 | 0.450 | 44.9 | **warp_row 6.8×** |
| vit_qk | 90% | 0.012 | 0.165 | 44.3 | **warp_row 13.8×** |
| vit_mlp | 50% | — (OVF) | 0.089 | 43.1 | warp_row only |
| vit_mlp | 70% | 0.092 | 0.089 | 41.2 | ~tied |
| vit_mlp | 90% | 0.090 | 0.120 | 42.0 | **warp_row 1.3×** |
| gpt2_attn | 50% | 0.134 | 0.571 | 45.4 | **warp_row 4.3×** |
| gpt2_attn | 70% | 0.098 | 0.384 | 45.7 | **warp_row 3.9×** |
| gpt2_attn | 90% | 0.029 | 0.306 | 46.0 | **warp_row 10.5×** |
| gpt2_mlp | 50% | — (OVF) | 0.056 | 40.9 | warp_row only |
| gpt2_mlp | 70% | 0.093 | 0.064 | 42.3 | cuSPARSE 1.5× |
| gpt2_mlp | 90% | 0.084 | 0.088 | 41.6 | ~tied |
| tllm_qo | 50% | — (OVF) | 0.067 | 44.5 | warp_row only |
| tllm_qo | 70% | 0.063 | 0.099 | 42.2 | **warp_row 1.6×** |
| tllm_qo | 90% | 0.095 | 0.169 | 40.5 | **warp_row 1.8×** |
| tllm_dg | 50% | — (OVF) | 0.042 | 37.7 | warp_row only |
| tllm_dg | 70% | — (OVF) | 0.048 | 36.3 | warp_row only |
| tllm_dg | 90% | — | 0.073 | 37.1 | warp_row only |

**Dense GFLOPS/W: 36–46 GFLOPS/W** — roughly 100–500× higher than sparse kernels, reflecting
its ability to sustain near-peak GPU throughput over very short kernel windows (0.5–26 ms)
rather than its efficiency at avoiding redundant computation.

**Sparse comparison:** warp_row is 3.9–13.8× more GFLOPS/W efficient than cuSPARSE for
attention layers at 70–90% sparsity. For large MLP layers at 70% (vit_mlp, gpt2_mlp),
cuSPARSE is marginally more efficient (1.5×) due to better memory access patterns at
moderate density.

### 7.7 Post-Pruning Model Quality

WikiText-2 test perplexity (PPL) — 128-token non-overlapping windows. ViT excluded:
CIFAR-100 classifier head is randomly reinitialized with `ignore_mismatched_sizes=True`.

| Model | Sparsity | Baseline PPL | Pruned PPL | Δ PPL |
|-------|----------|-------------|-----------|-------|
| TinyLlama-1.1B | 50% | 17.27 | 26.02 | +50.7% |
| TinyLlama-1.1B | 60% | 17.27 | 53.57 | +210.2% |
| TinyLlama-1.1B | 70% | 17.27 | 249.86 | +1,346.7% |
| TinyLlama-1.1B | 80% | 17.27 | 1,215.68 | +6,938.9% |
| TinyLlama-1.1B | 90% | 17.27 | 2,442.45 | +14,042.0% |
| GPT-2 | 50% | 63.95 | 756.44 | +1,082.9% |
| GPT-2 | 60% | 63.95 | 3,874.08 | +5,958.2% |
| GPT-2 | 70% | 63.95 | 5,620.28 | +8,688.8% |
| GPT-2 | 80% | 63.95 | 6,524.38 | +10,102.6% |
| GPT-2 | 90% | 63.95 | 5,126.03 | +7,915.9% |

**TinyLlama** degrades gracefully to 50% (+51%), then sharply beyond 60%, consistent with
Wanda findings on larger models.

**GPT-2** degrades severely from 50% onward, and non-monotonically (PPL drops 70%→80% then
rises again). Root cause: Wanda calibration used only 16 samples (4 batches × 4), insufficient
for the 117M-parameter model. The 80% mask happened to preserve slightly more influential
weights than the 70% mask due to calibration noise. SpGEMM timing results are independent
of pruning quality and remain valid.

---

## 8. Analysis & Discussion

### 8.1 The Dominant Finding: Dense GEMM Outperforms All Sparse Approaches

The headline result: **non-tiled dense GEMM is faster than both cuSPARSE and warp_row at
all 54 real-data configurations, and at 90% sparsity across all 11 synthetic matrix sizes.**

Dense speedup over best sparse kernel (real data, 90% sparsity):

| Layer | Best sparse (ms) | Dense (ms) | Dense speedup |
|-------|-----------------|------------|---------------|
| ViT QK | warp_row 2.62 | 0.52 | **5.0×** |
| ViT MLP | warp_row 28.3 | 8.09 | **3.5×** |
| GPT-2 Attn | warp_row 2.27 | 1.40 | **1.6×** |
| GPT-2 MLP | warp_row 37.5 | 8.09 | **4.6×** |
| TinyLlama QO | warp_row 24.3 | 9.16 | **2.7×** |
| TinyLlama DG | cuSPARSE 82.2 | 26.1 | **3.2×** |

At 50% sparsity, margins are far larger (15–124× over warp_row) because warp_row's scratch
buffer traversal scales with nnz while dense uses the same GEMM regardless of sparsity.

**Root cause — V100 cache hierarchy:** The V100's 6 MB L2 cache can hold ViT QK (768×768 ×
4 bytes = 2.4 MB) and GPT-2 Attn matrices entirely. The non-tiled dense kernel, despite
lacking shared memory reuse, benefits from repeated L2 cache hits across the K-dimension
loop, achieving ~1800 GFLOPS on these sizes. The warp_row kernel's B-matrix accesses follow
column indices in arbitrary order, generating random L2 misses on every access. At 90%
sparsity, warp_row issues ~60K random loads for ViT QK; dense issues ~600K sequential loads
at 10× higher effective throughput. The L2 cache advantage of sequential access outweighs
the 10× work reduction from skipping zeros.

This result is **a product of the V100's cache efficiency** — it does not imply dense is
always better. At very large N where matrices no longer fit in cache, O(N³) dense scaling
will eventually be overtaken by O(nnz × nnz/N) sparse.

### 8.2 The Three-Way Crossover at 95% Sparsity

The 95% sparsity synthetic results reveal a genuine three-way regime change not present at
other sparsity levels:

1. **N=1024 → dense wins:** Matrix too small for any sparse overhead to amortize.
2. **N=1536–2560 → warp_row wins:** cuSPARSE's ~20 ms fixed overhead not yet recovered;
   warp_row's O(N²) scratch still manageable; density 5% just sparse enough to beat dense.
3. **N=3072–3584 → dense wins again:** warp_row's scratch buffer pressure grows; dense's
   sequential access stays efficient.
4. **N≥4096 → cuSPARSE wins:** 5% density means substantial nnz (≈838K at N=4096);
   cuSPARSE's parallel scheduler amortizes its fixed cost; warp_row is crushed by scratch size.

This three-way crossover directly answers Hypothesis H4 on the GPU side: there is no single
dominant kernel — the winner depends on matrix size × sparsity regime simultaneously.

### 8.3 Warp Divergence: Synthetic Evidence (Hypothesis H1)

From measurements on synthetic 1024×1024 matrices (Section 4.3):

- Uniform s70: 36.96 GFLOPS → Power-law s70: 1.25 GFLOPS → **30× degradation** at identical sparsity
- Power-law s90: 0.18 GFLOPS (the most extreme case measured)

This 30× gap is a direct, quantitative measure of warp divergence — all warps stall on hub
rows in the power-law distribution. This confirms H1 on the GPU side: irregular sparsity
causes severe utilization loss. The FPGA simulation (Persons 1–2) avoids this by assigning
one task per PE regardless of row membership.

### 8.4 cuSPARSE Int32 Overflow: Scope and Root Cause

All 15 MISSING cases share the same cause. cuSPARSE ALG1's symbolic phase tracks
intermediate partial products as int32. Overflow wraps silently, returning nnz_C=0.

**ViT/GPT-2 MLP at 50% sparsity:**
- nnz_A ≈ 1,179,648; avg nnz/row of B ≈ 1,536 → intermediate products ≈ **1.81B** → overflow

**TinyLlama QO at 50% sparsity:**
- 2048×2048 at 50% density → ~2.1B products → borderline overflow

**TinyLlama DG at ≤70% sparsity:**
- 2048×5632 at 50% density → ~5.8B products → overflows by ~3×

cuSPARSE ALG3 resolves DG at 90% (81.8 ms) but not at ≤70% (overflow persists).
warp_row and dense are immune — neither tracks product counts.

### 8.5 Scalability with Matrix Size

At **90% sparsity**, as N grows from 1024 to 6144:

| Kernel | N=1024 | N=4096 | N=6144 | Scaling |
|--------|--------|--------|--------|---------|
| Dense | 1.24 ms | 71.8 ms | 254.8 ms | ~O(N³): 6144/1024=6× in N, 205× in time ≈ 6³=216 ✓ |
| warp_row | 2.46 ms | 420.2 ms | 1750.6 ms | ~O(N²×k): worse than N² from scratch buffer pressure |
| cuSPARSE | 131.5 ms | 215.4 ms | OOM | Dominated by fixed overhead until OOM |

Dense scales close to theoretical O(N³). warp_row scales super-O(N²) because the scratch
buffer (O(N²) per warp × O(N) rows) creates increasing memory pressure. cuSPARSE OOMs
at N≥5120 for 90% density (scratch workspace exceeds 32 GB).

### 8.6 Memory vs. Compute Bound — Roofline Analysis

V100 specs: 14.1 TFLOPS FP32, 900 GB/s HBM2, machine balance = **15.7 FLOPS/byte**.

For the warp_row kernel at 90% sparsity, layer 5 (from real_data_timing.csv):

| Layer | nnz_A | nnz_B | kernel (ms) | GFLOPS | AI (FLOP/B) | % peak FLOPS | % peak BW |
|-------|-------|-------|------------|--------|-------------|-------------|----------|
| ViT QK | 58.9K | 58.9K | 1.39 | 6.52 | ~9.6 | 0.046% | ~0.48% |
| ViT MLP | 235.9K | 235.9K | 27.93 | 5.19 | ~25.6 | 0.037% | ~0.14% |
| GPT-2 Attn | 176.9K | 58.9K | 2.20 | 12.35 | ~9.6 | 0.088% | ~0.91% |
| GPT-2 MLP | 235.9K | 235.9K | 35.21 | 4.12 | ~25.6 | 0.029% | ~0.11% |
| TinyLlama QO | 419.4K | 419.4K | 25.13 | 6.84 | ~17.1 | 0.049% | ~0.28% |
| TinyLlama DG | 1.15M | 1.15M | 122.70 | 3.85 | ~17.1 | 0.027% | ~0.16% |

AI values (9.6–25.6 FLOP/byte) straddle V100's machine balance (15.7 FLOP/byte), placing
warp_row at the compute–memory boundary. However, achieved bandwidth is only 0.11–0.91% of
the 900 GB/s peak — confirming that irregular CSR access severely reduces *effective*
bandwidth despite the kernel technically being near the compute–memory balance point.

**Interpretation:** The warp_row kernel is not bound by raw memory bandwidth or compute
throughput — it is bound by **effective memory latency** from random CSR access, which
renders most of the HBM2 bandwidth unusable. This is the fundamental GPU weakness for
unstructured sparse computation.

**Dense kernel** achieves ~1800 GFLOPS (12.8% of V100 peak FP32) on these matrix sizes,
driven by sequential access patterns that the L2 cache handles efficiently. The 270× GFLOPS
gap between dense (~1800) and warp_row (~6) directly explains the wall-clock speedup.

### 8.7 Person 4 Balanced Kernel

Person 4's workload-balanced kernel achieves correctness on all synthetic test cases
(max error 1.54×10⁻⁴). Current runtime on T2-uniform-s50: 196 seconds versus warp_row's
~16 ms — a 12,000× slowdown indicating correct but unoptimized reduction. This confirms
the flattening approach is valid as a proof-of-concept for load-balanced SpGEMM.

---

## 9. Conclusion & Future Work

### 9.1 Hypothesis Validation

| Hypothesis | Result | Evidence |
|------------|--------|----------|
| H1: FPGA achieves higher utilization at 70–90% sparsity | **SUPPORTED (GPU side confirmed)** | 30× GFLOPS drop from uniform to power-law distribution at identical 70% sparsity confirms warp divergence as primary bottleneck. |
| H2: GPU competitive at ~50% with batching | **PARTIALLY SUPPORTED** | At 50% sparsity, warp_row beats cuSPARSE on attention layers (5.9× energy efficiency gain). Dense GEMM outperforms both by 15–124×. Batch scaling not measured. |
| H3: Balanced kernel narrows GPU–FPGA gap | **CORRECTNESS CONFIRMED, PERFORMANCE PENDING** | Person 4 passes correctness (max error 1.54×10⁻⁴) but is 12,000× slower than warp_row due to unoptimized reduction. |
| H4: GPU–FPGA crossover exists | **CONFIRMED AND EXTENDED** | Three-way crossover (dense/warp_row/cuSPARSE) found at 95% sparsity as a function of N. New finding: dense beats all sparse kernels at ≤90% sparsity for real transformer sizes. cuSPARSE wins at 95% density for N≥4096. |

### 9.2 Key Takeaways

1. **Non-tiled dense GEMM beats all sparse approaches at all 54 real-data configurations.**
   At 90% sparsity, dense is 1.6–5.0× faster than the best sparse kernel. The V100 L2 cache
   absorbs transformer-scale matrices (0.6–11.5M elements) efficiently enough that sequential
   access dominates irregular CSR access at all tested sparsity levels ≤90%.

2. **Sparse computation pays off only at ≥99% sparsity for N≥1536 (synthetic) or at 95%
   sparsity in the warp_row-favored N=1536–2560 window.** Real transformer weights at 90%
   sparsity do not reach the regime where sparse overhead is worth it on V100.

3. **A genuine three-way crossover exists at 95% sparsity**: dense wins for N<1536, warp_row
   for 1536≤N≤2560, then dense again for N≤3584, then cuSPARSE for N≥4096.

4. **cuSPARSE has a hard scalability ceiling** — int32 overflow at 50% sparsity for all MLP
   and large TinyLlama layers. Dense GEMM is the most robust fallback: faster than warp_row
   and immune to overflow at all tested sizes.

5. **Energy efficiency favors warp_row over cuSPARSE for attention layers (3.9–13.8× better
   GFLOPS/W at 70–90%)** while cuSPARSE edges out warp_row on large MLP layers at 70%.
   Dense achieves 36–46 GFLOPS/W (100–500× higher), though this uses a different GFLOP
   counting basis.

6. **Practical recommendation:** For pruned transformer inference at 50–90% sparsity on V100,
   dense GEMM is the fastest single-kernel option. Sparse kernels are relevant for energy-
   constrained scenarios at high sparsity (≥95%) or for very large matrices (N>>6144).

### 9.3 Limitations

- **Small matrices amplify cache effects:** Dense GEMM dominates because transformer weight
  matrices (0.6–11.5M elements) fit in V100 L2. This advantage may not hold at N≫6144.
- **Unstructured sparsity:** Wanda produces unstructured patterns. Block-sparse or 2:4
  structured sparsity would restore coalescing in sparse kernels.
- **No Nsight profiling:** CARC blocks `ncu` hardware counters. The 30× GFLOPS differential
  is an indirect warp divergence proxy.
- **Single-run timing:** Each kernel timed once after warmup; shared-GPU CARC variance ±5%.
- **Batch size = 1:** H2 (GPU competitive with batching) remains only partially validated.
- **ViT accuracy:** Uninitialized CIFAR-100 classifier head; accuracy uninformative.
- **GPT-2 PPL calibration:** 16-sample calibration insufficient for 117M-parameter model;
  causes non-monotonic PPL at 70–80% sparsity.

### 9.4 Future Work

- **cuBLAS dense baseline:** Replace warp_row with cuBLAS for dense; expected 50–70% of
  V100 peak (~7–10 TFLOPS), further widening the dense vs. sparse gap.
- **Structured sparsity (2:4 / block-sparse):** NVIDIA sparse Tensor Core path — likely
  to beat dense at 50% sparsity by enabling coalesced sparse access.
- **Optimized balanced kernel:** Fix Person 4's 12,000× slowdown via shared-memory reduction.
- **Batched SpGEMM:** Validate H2 by measuring SM occupancy vs. batch size.
- **FP16:** Expected to double dense GEMM throughput on V100 Tensor Cores.
- **Larger calibration set:** Re-run Wanda with 32+ batches for GPT-2 for reliable PPL.

---

## 10. References

[1] Sun et al., "A Simple and Effective Pruning Approach for Large Language Models (Wanda)," ICLR 2024.  
[2] Frantar & Alistarh, "SparseGPT: Massive Language Models Can Be Accurately Pruned in One Shot," ICML 2023.  
[3] NVIDIA, "cuSPARSE Library Documentation," 2025.  
[4] Qin et al., "SIGMA: A Sparse and Irregular GEMM Accelerator with Flexible Interconnects for DNN Training," HPCA 2020.  
[5] NVIDIA, "CUDA C++ Programming Guide," 2025.  
[6] NVIDIA, "Tesla V100 GPU Architecture Whitepaper," 2017.

---

## Appendix A: Full Timing Tables

### A.1 ViT — All Layers and Sparsities

QK = query × key (768×768 output). MLP = intermediate × output (3072×3072 output).

| Label | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|--------------|--------------|------------|---------|
| vit_qk_l0_s50 | 42.87 | 9.01 | **0.50** | dense 18× |
| vit_qk_l0_s70 | 26.80 | 4.54 | **0.50** | dense 9.1× |
| vit_qk_l0_s90 | 20.92 | 1.73 | **0.54** | dense 3.2× |
| vit_mlp_l0_s50 | INT32 OVF | 1127.01 | **8.08** | dense 139× |
| vit_mlp_l0_s70 | 212.82 | 397.44 | **8.09** | dense 49× |
| vit_mlp_l0_s90 | 37.32 | 38.33 | **8.11** | dense 4.7× |
| vit_qk_l5_s50 | 43.70 | 7.80 | **0.53** | dense 15× |
| vit_qk_l5_s70 | 28.25 | 3.62 | **0.54** | dense 6.7× |
| vit_qk_l5_s90 | 21.17 | 1.39 | **0.51** | dense 2.7× |
| vit_mlp_l5_s50 | INT32 OVF | 605.45 | **8.08** | dense 75× |
| vit_mlp_l5_s70 | 216.95 | 253.79 | **8.08** | dense 31× |
| vit_mlp_l5_s90 | 36.33 | 27.93 | **8.08** | dense 3.5× |
| vit_qk_l11_s50 | 48.62 | 7.02 | **0.50** | dense 14× |
| vit_qk_l11_s70 | 28.14 | 3.36 | **0.50** | dense 6.7× |
| vit_qk_l11_s90 | 25.21 | 4.75 | **0.50** | dense 9.5× |
| vit_mlp_l11_s50 | INT32 OVF | 517.90 | **8.08** | dense 64× |
| vit_mlp_l11_s70 | 208.90 | 168.08 | **8.08** | dense 21× |
| vit_mlp_l11_s90 | 33.16 | 18.53 | **8.08** | dense 2.3× |

### A.2 GPT-2 — All Layers and Sparsities

Attn = c_attn × c_proj (2304×768 output). MLP = c_fc × c_proj_mlp (3072×3072 output).

| Label | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|--------------|--------------|------------|---------|
| gpt2_attn_l0_s50 | 90.84 | 27.49 | **1.41** | dense 19× |
| gpt2_attn_l0_s70 | 42.87 | 12.97 | **1.41** | dense 9.2× |
| gpt2_attn_l0_s90 | 26.64 | 2.21 | **1.40** | dense 1.6× |
| gpt2_mlp_l0_s50 | INT32 OVF | 1068.73 | **8.09** | dense 132× |
| gpt2_mlp_l0_s70 | 215.43 | 390.26 | **8.09** | dense 48× |
| gpt2_mlp_l0_s90 | 37.55 | 38.86 | **8.09** | dense 4.8× |
| gpt2_attn_l5_s50 | 86.07 | 24.84 | **1.41** | dense 18× |
| gpt2_attn_l5_s70 | 41.32 | 10.11 | **1.40** | dense 7.2× |
| gpt2_attn_l5_s90 | 24.92 | 2.20 | **1.40** | dense 1.6× |
| gpt2_mlp_l5_s50 | INT32 OVF | 922.34 | **8.09** | dense 114× |
| gpt2_mlp_l5_s70 | 213.00 | 343.30 | **8.08** | dense 42× |
| gpt2_mlp_l5_s90 | 38.17 | 35.21 | **8.09** | dense 4.3× |
| gpt2_attn_l11_s50 | 84.12 | 28.19 | **1.41** | dense 20× |
| gpt2_attn_l11_s70 | 40.76 | 11.09 | **1.41** | dense 7.9× |
| gpt2_attn_l11_s90 | 22.76 | 2.39 | **1.41** | dense 1.7× |
| gpt2_mlp_l11_s50 | INT32 OVF | 1006.24 | **8.09** | dense 124× |
| gpt2_mlp_l11_s70 | 213.48 | 363.63 | **8.09** | dense 45× |
| gpt2_mlp_l11_s90 | 39.30 | 38.56 | **8.09** | dense 4.8× |

### A.3 TinyLlama — All Layers and Sparsities

QO = q_proj × o_proj (2048×2048 output). DG = down_proj × gate_proj (2048×2048 output).

| Label | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Fastest |
|-------|--------------|--------------|------------|---------|
| tllm_qo_l0_s50 | INT32 OVF | 562.51 | **8.86** | dense 63× |
| tllm_qo_l0_s70 | 196.45 | 126.88 | **8.84** | dense 14× |
| tllm_qo_l0_s90 | 38.19 | 19.29 | **8.87** | dense 2.2× |
| tllm_dg_l0_s50 | INT32 OVF | 3200.54 | **25.94** | dense 123× |
| tllm_dg_l0_s70 | INT32 OVF | 1099.12 | **26.02** | dense 42× |
| tllm_dg_l0_s90 | 79.81 | 119.87 | **26.00** | dense 3.1× |
| tllm_qo_l10_s50 | INT32 OVF | 869.10 | **8.86** | dense 98× |
| tllm_qo_l10_s70 | 221.23 | 253.00 | **8.86** | dense 29× |
| tllm_qo_l10_s90 | 39.60 | 25.13 | **8.88** | dense 2.8× |
| tllm_dg_l10_s50 | INT32 OVF | 3226.96 | **26.00** | dense 124× |
| tllm_dg_l10_s70 | INT32 OVF | 1103.37 | **26.06** | dense 42× |
| tllm_dg_l10_s90 | 81.49 | 122.70 | **26.11** | dense 3.1× |
| tllm_qo_l21_s50 | INT32 OVF | 789.51 | **8.88** | dense 89× |
| tllm_qo_l21_s70 | 228.05 | 260.04 | **8.87** | dense 29× |
| tllm_qo_l21_s90 | 45.78 | 28.34 | **9.73** | dense 2.9× |
| tllm_dg_l21_s50 | INT32 OVF | 3258.28 | **25.99** | dense 125× |
| tllm_dg_l21_s70 | INT32 OVF | 1131.21 | **26.09** | dense 43× |
| tllm_dg_l21_s90 | 85.29 | 122.86 | **26.08** | dense 3.3× |

### A.4 Crossover — Full Results

| Sparsity | N | cuSPARSE (ms) | warp_row (ms) | Dense (ms) | Winner |
|----------|---|--------------|--------------|------------|--------|
| 90% | 1024 | 131.45 | 2.46 | **1.24** | dense |
| 90% | 2048 | 42.06 | 17.96 | **8.95** | dense |
| 90% | 3072 | 101.49 | 135.55 | **32.87** | dense |
| 90% | 4096 | 215.38 | 420.17 | **71.84** | dense |
| 90% | 5120 | OOM | 972.22 | **175.95** | dense |
| 90% | 6144 | OOM | 1750.60 | **254.76** | dense |
| 95% | 1024 | 21.49 | 1.33 | **1.10** | dense |
| 95% | 1536 | 22.23 | **1.99** | 3.93 | warp_row |
| 95% | 2048 | 31.47 | **5.00** | 8.84 | warp_row |
| 95% | 2560 | 32.06 | **15.00** | 18.67 | warp_row |
| 95% | 3072 | 39.22 | 34.56 | **32.89** | dense |
| 95% | 3584 | 54.21 | 63.69 | **51.87** | dense |
| 95% | 4096 | **66.83** | 106.96 | 71.99 | cuSPARSE |
| 95% | 4608 | **88.13** | 162.87 | 106.11 | cuSPARSE |
| 95% | 5120 | **113.91** | 240.70 | 156.14 | cuSPARSE |
| 95% | 5632 | **145.63** | 355.17 | 203.44 | cuSPARSE |
| 95% | 6144 | **182.61** | 435.76 | 255.31 | cuSPARSE |
| 99% | 1024 | 20.30 | **0.94** | 1.09 | warp_row |
| 99% | 1536 | 20.01 | 5.09 | **3.93** | dense (anomaly) |
| 99% | 2048 | 20.08 | **1.64** | 8.80 | warp_row |
| 99% | 3072 | 24.39 | **3.07** | 32.86 | warp_row |
| 99% | 6144 | 24.58 | **21.23** | 275.56 | warp_row |
| 99.9% | 1024 | 19.17 | **0.98** | 1.09 | warp_row |
| 99.9% | 1536 | 19.42 | **1.07** | 3.94 | warp_row |
| 99.9% | 3072 | 20.43 | **1.47** | 32.94 | warp_row |
| 99.9% | 6144 | 19.61 | **3.73** | 254.66 | warp_row |
