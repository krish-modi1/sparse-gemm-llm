# GPU SpGEMM Acceleration: cuSPARSE vs. Naive Warp Kernel vs. Dense GEMM
## EE 451 — Sparse-Sparse GEMM Acceleration (GPU Section)
**Team:** Jeena Mahajan, Anchal Srivastava, Anusha Madapura, Varun Manjunath, Krish Modi  
**Hardware:** NVIDIA Tesla V100-PCIE-32GB (sm_70) — USC CARC  
**Platform:** CUDA 12.9.1, cuSPARSE 12.5.1.0, GCC 14.3.0

---

## 1. Introduction & Motivation

Transformer architectures dominate modern deep learning workloads from vision (ViT) to language
models (GPT-2, TinyLlama). Pruning techniques such as Wanda [Sun et al., ICLR 2024] and SparseGPT
[Frantar & Alistarh, ICML 2023] reduce 50–90% of weight values to zero. When activation sparsity
is also present, the core weight matrix multiplications become Sparse-Sparse GEMM (SpGEMM)
operations.

Standard GPU SIMD execution is poorly matched to this regime. In a row-parallel SpGEMM kernel,
all 32 threads in a warp must wait for the thread handling the longest sparse row before
proceeding. Rows in real pruned transformer weights are not uniformly long — some rows retain
many nonzeros while others are almost entirely zero. This **warp divergence** leaves many
threads idle and wastes streaming multiprocessor (SM) capacity.

Two alternatives exist for GPU SpGEMM: (1) NVIDIA's cuSPARSE library
(`cusparseSpGEMM`, ALG1/ALG3), which uses sophisticated internal work scheduling but incurs
significant fixed-cost workspace allocation and kernel dispatch overhead; and (2) custom CUDA
kernels that can be tuned to exploit high sparsity and amortize that overhead differently.

This report characterizes when each approach wins, and adds a third critical comparison: a
**dense GEMM baseline** that ignores sparsity entirely, using a standard 16×16 tiled
shared-memory GEMM. This baseline empirically answers whether sparsity exploitation pays off
on an V100 at transformer-scale matrix sizes.

**Contributions of this work:**
- cuSPARSE baseline (`gpu_baseline.cu`) implementing `cusparseSpGEMM` with ALG1 and an ALG3
  variant for large inner dimensions
- Naive row-parallel warp kernel (`naive_kernel.cu`) with two-pass CSR×CSR, exposing warp
  divergence directly
- **Dense GEMM baseline** (`dense_kernel.cu`) — 16×16 tiled shared-memory GEMM on expanded
  dense matrices; GFLOPS reported as 2×M×K×N (full FLOPs, not nnz-based)
- Quantitative crossover analysis (44 configurations, N=1024–6144, four sparsity levels, all
  three kernels)
- Real-data SpGEMM evaluation across 54 transformer layer pairs from ViT, GPT-2, and
  TinyLlama (162 kernel invocations across 3 kernels, 147 correctness PASSes, 15 expected
  cuSPARSE failures)
- Power efficiency measurement (GFLOPS/W) across 54 measurements on 18 layer-sparsity
  configurations × 3 kernels

**Hypotheses (from final proposal, Section I.C):**

- **H1 (Utilization gap):** At high sparsity (70–90%), the SIGMA-inspired FPGA dataflow
  architecture achieves significantly higher compute utilization than the GPU. Since simulated
  PEs activate only on valid nonzero pairs and are not subject to warp-synchronous idle time,
  the variance in per-PE active cycles is expected to be substantially lower than the variance
  in per-warp execution time measured on the GPU via Nsight Compute.

- **H2 (GPU competitive with batching):** The GPU remains competitive or superior at moderate
  sparsity (~50%) in batch-rich settings, where increased batch sizes improve SM occupancy and
  amortize irregular memory access overhead.

- **H3 (Balanced kernel bridges the gap):** The workload-balanced CUDA kernel narrows the gap
  between GPU and FPGA by mitigating intra-warp load imbalance, but does not fully eliminate
  the structural SIMD overhead under highly sparse, irregular conditions.

- **H4 (GPU–FPGA crossover):** There exists a crossover in applicability: GPUs are preferable
  for batched, moderately sparse inference, while FPGAs are better suited for
  latency-sensitive, highly sparse, single-batch inference.

---

## 2. Related Work

**cuSPARSE [NVIDIA, 2025]** provides `cusparseSpGEMM` with two algorithms: ALG1 (default)
uses a hash-based symbolic phase to predict the output sparsity pattern, then a numeric
phase. ALG3 adds a memory estimation step suited for larger intermediate products but is
vulnerable to int32 overflow when the intermediate nnz count exceeds ~2.1 billion.

**SIGMA [Qin et al., HPCA 2020]** proposes a hardware accelerator with a Benes distribution
network and flexible adder trees to handle irregular SpGEMM — the direct architectural
inspiration for the FPGA portion of this project.

**Wanda [Sun et al., ICLR 2024]** prunes weights by the product of activation magnitude and
weight magnitude, producing structured irregular sparsity patterns in transformer weight
matrices. This is the pruning algorithm used to extract all real-data matrices.

**SparseGPT [Frantar & Alistarh, ICML 2023]** is an alternative one-shot pruning method that
can achieve higher accuracy at equivalent sparsity. Both Wanda and SparseGPT produce the
regime of interest for this project.

---

## 3. Technical Approach

### 3.1 Sparse Matrix Format

All matrices are stored in Compressed Sparse Row (CSR) format:
- `values[nnz]` — float32 nonzero values
- `indices[nnz]` — column indices
- `indptr[rows+1]` — row start pointers

This format enables fast row-wise iteration in the naive kernel and is natively supported by
cuSPARSE. Files are serialized as NumPy `.npz` with additional `shape` and `sparsity` fields.

### 3.2 cuSPARSE Baseline (`gpu_baseline.cu`)

The baseline uses the three-phase cuSPARSE workflow:

```
1. cusparseSpGEMM_workEstimation()  // estimate workspace size
2. cusparseSpGEMM_compute()         // symbolic + numeric phases
3. cusparseSpGEMM_copy()            // finalize output
```

**ALG1** (default): workspace-optimal, used for all matrices where the intermediate nnz is
manageable. **ALG3** (compiled with `-DUSE_ALG3`): adds an extra memory estimation step;
required for TinyLlama down×gate projection (2048×5632) where ALG1 overflows.

**Known limitation:** When the total intermediate partial products exceed ~2.1×10⁹, cuSPARSE's
int32 workspace offsets overflow silently — `cusparseSpGEMM_compute` returns success but
writes `nnz_C=0`. This overflow occurs for:
- **ViT/GPT-2 MLP at 50% sparsity** — nnz_A≈1.18M, avg nnz/row of B ≈ 1536 → ~1.81B products
- **TinyLlama QO at 50% sparsity** — 2048×2048 at 50% density → ~2.1B
- **TinyLlama DG at ≤70% sparsity** — 2048×5632 at 50–70% density → 3.5–5.8B

### 3.3 Naive Row-Parallel Warp Kernel (`naive_kernel.cu`)

Each output row i is assigned to one warp (32 threads). The kernel uses a dense scratch buffer
of size `cols_B` per warp, allocated in global memory:

```
for row i (one warp per row):
  scratch[0..cols_B-1] = 0
  for each nonzero (i, k, val_A) in row i of A:        // sequential per-thread
    for each nonzero (k, j, val_B) in row k of B:      // warp-parallel
      scratch[j] += val_A * val_B                       // atomicAdd (float32)
  collect nonzeros from scratch into CSR output row     // warp-parallel scan
```

**Two-pass design:** First pass counts nonzeros per output row to compute `indptr_C`. Second
pass fills `values_C` and `indices_C`. **Dense scratch guard:** exits early if
`cols_B × rows × 4 bytes > 512 MB`.

### 3.4 Dense GEMM Baseline (`dense_kernel.cu`)

The dense baseline converts both input CSR matrices to row-major dense format on GPU, then
runs a standard 16×16 tiled shared-memory GEMM that visits every element — including zeros:

```
// Phase 1: CSR → dense (not timed)
csr_to_dense<<<...>>>(indptr, indices, values, d_dense, rows, cols);

// Phase 2: Tiled dense GEMM (timed)
for tile t in 0..(K/16)-1:
    sA[ty][tx] = A[row][t*16+tx]  // load A tile into shared memory
    sB[ty][tx] = B[t*16+ty][col]  // load B tile into shared memory
    __syncthreads()
    for k in 0..15: acc += sA[ty][k] * sB[k][tx]
    __syncthreads()
C[row][col] = acc
```

**GFLOPS definition:** `2 × rows_A × K × cols_B / (kernel_ms × 1e6)` — counts all M×K×N
operations including those on zero elements. This is **not directly comparable** to the
nnz-based GFLOPS of the sparse kernels; it is reported separately.

**OOM guard:** exits early if A_dense + B_dense + C_dense > 8192 MiB.

### 3.5 Effective GFLOPS Metric (Sparse Kernels)

For cuSPARSE and naive, GFLOPS are computed counting only operations on actual nonzeros:

```
effective_GFLOPS = 2 × nnz_A × (nnz_B / rows_B) / (kernel_ms × 1e6)
```

This makes naive and cuSPARSE directly comparable. Dense GFLOPS use the full M×K×N formula
and are excluded from sparse-kernel comparisons (Sections 7.3–7.6).

---

## 4. Parallelization Design

### 4.1 Decomposition Strategy

The naive kernel uses **row decomposition**: each warp is responsible for one complete output
row. This is a 1D decomposition of the output matrix.

**Granularity:** One warp (32 threads) per row. For a 768×768 output (ViT QK), 768 warps are
active, filling 24 thread blocks of 32 warps each (standard 1024 threads per block).

The dense kernel uses **tile decomposition**: each 16×16 thread block computes one output
tile. Grid = (⌈cols_B/16⌉, ⌈rows_A/16⌉) blocks.

### 4.2 Data Dependencies

- Input matrices A and B are read-only; no write dependencies.
- Output CSR arrays (`indptr_C`, `indices_C`, `values_C`) are written by disjoint warps with
  no overlap after the first-pass prefix sum, so no write hazards between rows.
- Within a warp, threads accumulate into the dense scratch using `atomicAdd` to handle column
  collisions. This is the only synchronization primitive in the naive kernel.
- The dense kernel requires no `atomicAdd` — each thread owns exactly one output element.

### 4.3 Load Imbalance

The critical parallel challenge is **irregular row lengths**. Consider two extreme cases:

- **Uniform 70% sparsity:** Every row of A has approximately `0.3 × cols` nonzeros. All warps
  do roughly equal work → warp utilization ≈ 100%.
- **Power-law 70% sparsity:** A few "hub" rows have thousands of nonzeros; most rows have 0–2.
  The warp assigned to a hub row dominates while all other warps idle → warp utilization drops
  drastically.

**Measured evidence:** On 1024×1024 synthetic matrices at 70% sparsity:
- Uniform: naive kernel achieves 36.96 GFLOPS
- Power-law: naive kernel achieves 1.25 GFLOPS (30× degradation at identical global sparsity)

The dense kernel has zero divergence: all 256 threads in each block execute the same
instruction sequence on every tile.

Real transformer weights (Wanda-pruned) exhibit structured but non-uniform sparsity.

### 4.4 Synchronization

- `atomicAdd(float*)` within each warp for accumulation into the dense scratch buffer (naive).
- `__syncwarp()` after the scatter phase before the gather phase (naive).
- `__syncthreads()` after each tile load in the dense GEMM (dense).
- No global barriers between rows; rows are independent in both kernels.

### 4.5 Communication

All data resides on-device (GPU global memory). No host↔device transfers occur during kernel
execution. PCIe transfer costs are excluded from all reported kernel times.

---

## 5. Implementation Details

### 5.1 Platform

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA Tesla V100-PCIE-32GB, 32 GB HBM2, 5120 CUDA cores (sm_70) |
| Host | USC CARC HPC cluster, b-series node |
| CUDA | 12.9.1 |
| cuSPARSE | 12.5.1.0 |
| Compiler | nvcc -O3 -std=c++17 -arch=sm_70 -lineinfo |
| Python | 3.14.2 (data prep, correctness validation) |
| OS | Linux (RHEL-based CARC environment) |

### 5.2 Key Build Targets

```makefile
gpu_baseline     : cuSPARSE ALG1 (default for all layers except tllm_dg)
gpu_baseline_alg3: cuSPARSE ALG3 (-DUSE_ALG3, for TinyLlama down×gate)
naive_kernel     : row-parallel warp kernel
dense_kernel     : 16×16 tiled dense GEMM baseline
env_check        : GPU smoke test (verifies cuSPARSE version, free memory)
```

Build from `gpu/`:
```bash
make all CUDA_ARCH=sm_70
make gpu_baseline_alg3 CUDA_ARCH=sm_70
```

### 5.3 Kernel Parameters

| Parameter | Value |
|-----------|-------|
| Naive block size | 1024 threads (32 warps) |
| Naive warps per row | 1 |
| Naive grid size | ⌈rows_C / 32⌉ blocks |
| Naive scratch buffer | cols_B × rows × 4 bytes (float32, global memory) |
| Naive max scratch | 512 MB guard |
| Dense tile size | 16×16 |
| Dense block size | 256 threads (16×16) |
| Dense grid size | (⌈cols_B/16⌉ × ⌈rows_A/16⌉) blocks |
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

All measurements were taken on a single CARC node allocated with:
```
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
```
The job was assigned an **NVIDIA Tesla V100-PCIE-32GB (32 GB, sm_70)**.

### 6.2 Correctness Validation

For each kernel invocation, a dense reference is computed via `torch.mm` on CPU and stored.
After the GPU run, the output CSR matrix is deserialized and compared element-wise:

```
max_error = max(|C_gpu[i,j] - C_ref[i,j]|)  for all (i,j)
PASS if max_error < 2e-4
```

### 6.3 Timing Methodology

Each binary reports elapsed time for the kernel phase only (excluding host↔device transfers
and workspace allocation). Times are captured from `cudaEvent` pairs wrapping only the compute
calls. All reported times are single-run (after one warm-up pass). For power measurement,
10 consecutive kernel runs are executed under continuous `nvidia-smi` sampling.

### 6.4 Power Measurement

`nvidia-smi --query-gpu=power.draw --loop-ms=10` samples power every 10 ms during 10 repeated
kernel runs. Average power is computed over all samples. GFLOPS/W is derived from the last
run's GFLOPS (fully warmed state). nvidia-smi readings are board-level and carry ±5 W
accuracy, acceptable for order-of-magnitude GFLOPS/W comparisons.

**Note on dense GFLOPS/W:** The dense kernel reports GFLOPS using the full M×K×N formula,
inflating the GFLOPS/W figure relative to sparse kernels which use nnz-based FLOPs. Dense
GFLOPS/W values are reported for completeness but are not directly compared to sparse
GFLOPS/W in Section 7.6.

### 6.5 Reproducibility

The complete pipeline is encoded in `gpu/master_job.sl`. Running:
```bash
cd gpu/
sbatch master_job.sl
```
on CARC reproduces all result CSVs. Seeds for crossover matrices are deterministic (CRC32 of
configuration string).

### 6.6 Metrics Not Collected Due to CARC Restrictions

| Metric | Proposal source | Substitute used |
|--------|----------------|-----------------|
| Warp execution efficiency / `sm__warps_active` | Nsight Compute | 30× GFLOPS gap between uniform and power-law at same sparsity (Section 8.2) |
| Achieved occupancy | Nsight Compute | Not available — noted as limitation |
| Cache hit ratio | Nsight Compute | Not available |
| Memory bandwidth | `p2pBandwidthLatencyTest` | Roofline table in Section 8.5 (A40 900 GB/s datasheet) |
| Memory stall behavior | Nsight Compute | Not available |

---

## 7. Results

### 7.1 Correctness Summary

| Model | Kernel | PASS | MISSING (cuSPARSE int32 OVF) | FAIL |
|-------|--------|------|-------------------------------|------|
| ViT | cuSPARSE | 6 | 3 (vit_mlp s50, all layers) | 0 |
| ViT | Naive | 9 | 0 | 0 |
| ViT | Dense | 9 | 0 | 0 |
| GPT-2 | cuSPARSE | 6 | 3 (gpt2_mlp s50, all layers) | 0 |
| GPT-2 | Naive | 9 | 0 | 0 |
| GPT-2 | Dense | 9 | 0 | 0 |
| TinyLlama | cuSPARSE | 3 | 9 (qo s50×3; dg s50+s70×3 each) | 0 |
| TinyLlama | Naive | 9 | 0 | 0 |
| TinyLlama | Dense | 9 | 0 | 0 |
| **Total** | **All** | **147** | **15** | **0** |

All 15 MISSING cases are cuSPARSE int32 overflow (expected). The dense kernel and naive kernel
produce correct output for all 54 layer pairs at all sparsities. Max error across all PASSing
naive runs: 1.91×10⁻⁵ (well within 2×10⁻⁴ tolerance). Dense max error: 1.4×10⁻⁵.

### 7.2 Crossover Analysis: Three-Kernel Race on Synthetic Matrices

N ranges from 1024 to 6144 (step 512, 11 values). Each matrix is a random uniform sparse
square. Results show which kernel achieves the lowest wall-clock time.

| Sparsity | Dense wins | Naive wins | cuSPARSE wins | Dense→Naive crossover |
|----------|-----------|-----------|---------------|----------------------|
| 90% | **11/11** | 0/11 | 0/11 (OOM N≥5120) | None in tested range |
| 95% | **9/11** | 2/11 (N=1536, 2048) | 0/11 | ~N=1536 |
| 99% | 1/11 (N=1024) | **10/11** | 0/11 | ~N=1536 |
| 99.9% | 1/11 (N=1024) | **10/11** | 0/11 | ~N=1536 |

**cuSPARSE wins zero configurations.** Its 15–20 ms fixed overhead is never recovered in
the 44 tested configurations once dense is included.

**Key insight — density-dependent crossover:** At 90% sparsity (10% density), dense GEMM
processes the full N² matrix so efficiently via shared-memory tiling that it outperforms both
sparse kernels at all tested sizes. At 99% sparsity (1% density), naive's inner loop visits
only ~1% of columns per row — far fewer iterations than dense GEMM's K-wide sweep — and naive
wins for N≥1536. The crossover between dense and naive occurs around 95–99% sparsity, not
at any particular matrix size.

**Why dense beats sparse at 90% sparsity:**
The A40's tiled shared-memory GEMM achieves ~3000 GFLOPS for these matrix sizes (21% of peak),
made possible by fully coalesced 128-byte cache-line reads and 100% thread utilization (no
divergence). The naive sparse kernel achieves only 2–30 GFLOPS (0.01–0.08% of peak) due to
irregular CSR access patterns that serialize into cache-line-granularity misses. At 90%
sparsity, dense saves 10× the memory reads but pays 100× the throughput penalty — the penalty
wins.

Selected crossover timing (transition zone around 99% sparsity):

| Sparsity | N | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Winner |
|----------|---|--------------|------------|------------|--------|
| 90% | 1024 | 132.9 | 1.93 | **0.75** | dense |
| 90% | 6144 | OOM | 1752.1 | **159.3** | dense |
| 95% | 1536 | 21.1 | **2.03** | 2.23 | naive |
| 95% | 4096 | 67.0 | 104.2 | **40.3** | dense |
| 99% | 1024 | 19.3 | 0.96 | **0.67** | dense |
| 99% | 1536 | 19.6 | **1.25** | 2.23 | naive |
| 99% | 6144 | 24.2 | **21.2** | 163.3 | naive |
| 99.9% | 1024 | 20.0 | 0.92 | **0.69** | dense |
| 99.9% | 6144 | 19.5 | **3.66** | 159.2 | naive |

### 7.3 Real-Data Performance: ViT

Averages across layers 0, 5, 11. QK: query(768×768) × key(768×768) → output(768×768).
MLP: intermediate(3072×768) × output(768×3072) → output(3072×3072).

| Layer | Sparsity | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|------------|------------|---------|
| QK | 50% | 42.9 | 7.98 | **0.31** | dense **26×** vs naive |
| QK | 70% | 27.5 | 3.86 | **0.30** | dense **13×** vs naive |
| QK | 90% | 21.2 | 1.51 | **0.30** | dense **5.0×** vs naive |
| MLP | 50% | INT32 OVF | 750.7 | **4.49** | dense **167×** vs naive |
| MLP | 70% | 213.8 | 273.5 | **4.49** | dense **61×** vs naive |
| MLP | 90% | 35.6 | 27.3 | **4.49** | dense **6.1×** vs naive |

Dense GEMM is faster than both sparse kernels at all ViT configurations. At 50% sparsity,
where cuSPARSE fails due to int32 overflow, dense is the only functional library alternative
and runs 167× faster than naive. At 90% sparsity on QK (768×768 output), dense at 0.30 ms
vs naive at 1.51 ms — despite naive skipping 90% of multiplications.

### 7.4 Real-Data Performance: GPT-2

Averages across layers 0, 5, 11. Attn: c_attn(2304×768) × c_proj(768×768) → (2304×768).
MLP: c_fc(3072×768) × c_proj_mlp(768×3072) → (3072×3072).

| Layer | Sparsity | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|------------|------------|---------|
| Attn | 50% | 85.9 | 26.7 | **0.84** | dense **32×** vs naive |
| Attn | 70% | 41.7 | 10.4 | **0.84** | dense **12×** vs naive |
| Attn | 90% | 21.9 | 2.36 | **0.87** | dense **2.7×** vs naive |
| MLP | 50% | INT32 OVF | 997.5 | **4.49** | dense **222×** vs naive |
| MLP | 70% | 213.2 | 365.6 | **4.50** | dense **81×** vs naive |
| MLP | 90% | 37.6 | 37.7 | **4.48** | dense **8.4×** vs both |

At GPT-2 Attn 90%, the naive kernel runs in 2.36 ms — still 2.7× slower than dense (0.87 ms).
The Attn matrix (2304×768 output) is small enough that dense's coalesced access dominates.
At GPT-2 MLP 90%, both sparse kernels run in ~37.6 ms; dense still wins at 4.48 ms (8.4×).

### 7.5 Real-Data Performance: TinyLlama

Averages across layers 0, 10, 21. QO: q_proj(2048×2048) × o_proj(2048×2048).
DG: down_proj(2048×5632) × gate_proj(5632×2048).

| Layer | Sparsity | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|----------|--------------|------------|------------|---------|
| QO | 50% | INT32 OVF | 739.9 | **5.15** | dense **144×** vs naive |
| QO | 70% | 213.1 | 215.8 | **5.14** | dense **42×** vs naive |
| QO | 90% | 39.9 | 22.8 | **5.14** | dense **4.4×** vs naive |
| DG | 50% | INT32 OVF | 3226.6 | **14.10** | dense **229×** vs naive |
| DG | 70% | INT32 OVF | 1109.2 | **14.13** | dense **78×** vs naive |
| DG | 90% | 81.8 | 122.7 | **14.12** | dense **5.8×** vs cuSPARSE |

TinyLlama DG at 90% sparsity is the only configuration where cuSPARSE (81.8 ms) outperforms
naive (122.7 ms). Dense still wins at 14.12 ms (5.8× faster than cuSPARSE, 8.7× faster than
naive). The QO pair at 90% sparsity illustrates the pattern: even with 2048×2048 matrices at
90% sparsity, tiled dense GEMM completes in 5.14 ms while the best sparse kernel takes 22.8 ms.

### 7.6 Energy Efficiency (GFLOPS/W) — Sparse Kernels

Power measured on layer 5 via nvidia-smi 10 ms sampling. Sparse GFLOPS/W based on nnz-based
FLOPs; dense GFLOPS/W figures reported separately as they use full M×K×N FLOPs and are not
directly comparable.

| Pair | Sparsity | cuSPARSE (GFLOPS/W) | Naive (GFLOPS/W) | Winner |
|------|----------|---------------------|------------------|--------|
| vit_qk | 50% | 0.1062 | 0.6712 | **naive 6.3×** |
| vit_qk | 70% | 0.0583 | 0.5159 | **naive 8.9×** |
| vit_qk | 90% | 0.0103 | 0.1523 | **naive 14.8×** |
| vit_mlp | 50% | — (OVF) | 0.0829 | naive only |
| vit_mlp | 70% | 0.0873 | 0.0876 | ~tied |
| vit_mlp | 90% | 0.0780 | 0.1181 | **naive 1.5×** |
| gpt2_attn | 50% | 0.1293 | 0.5250 | **naive 4.1×** |
| gpt2_attn | 70% | 0.1221 | 0.4370 | **naive 3.6×** |
| gpt2_attn | 90% | 0.0218 | 0.2721 | **naive 12.5×** |
| gpt2_mlp | 50% | — (OVF) | 0.0527 | naive only |
| gpt2_mlp | 70% | 0.0872 | 0.0612 | cuSPARSE 1.4× |
| gpt2_mlp | 90% | 0.0780 | 0.0963 | naive 1.2× |
| tllm_qo | 70% | 0.0619 | 0.0924 | **naive 1.5×** |
| tllm_qo | 90% | 0.0988 | 0.1512 | **naive 1.5×** |
| tllm_dg | 90% | — (OVF at ≤70%) | 0.0697 | naive only (s90) |

**Dense GFLOPS/W (informational, not directly comparable):** Dense achieves 63–78 GFLOPS/W
using full M×K×N FLOPs at 38–48 W draw. This reflects its ability to sustain high GPU
utilization over a short kernel window rather than energy efficiency at skipping zeros.

**Key energy efficiency findings:**
- For attention pairs, naive is **3.6–14.8× more GFLOPS/W efficient** than cuSPARSE at 70–90%
  sparsity (nnz-based comparison). cuSPARSE burns power on workspace allocation.
- For large MLP pairs at 70%, cuSPARSE edges naive on GFLOPS/W (1.4×).
- At 90% sparsity across all pairs, naive wins or ties cuSPARSE on GFLOPS/W.

### 7.7 Post-Pruning Model Quality

WikiText-2 test perplexity (PPL) for language models (ViT excluded — CIFAR-100 head is
randomly reinitialized with `ignore_mismatched_sizes=True`; accuracy is ~1% regardless of
sparsity). Evaluation uses non-overlapping 128-token windows; baselines are elevated vs.
published benchmarks (GPT-2 baseline ~64 vs. published ~29 at 1024-token context).

| Model | Sparsity | Baseline PPL | Pruned PPL | Δ PPL |
|-------|----------|-------------|-----------|-------|
| GPT-2 | 50% | 63.95 | 754.81 | +1,080% |
| GPT-2 | 60% | 63.95 | 3,875.09 | +5,960% |
| GPT-2 | 70% | 63.95 | 10,543.87 | +16,388% |
| GPT-2 | 80% | 63.95 | 5,988.77 | +9,265% |
| GPT-2 | 90% | 63.95 | 6,257.08 | +9,685% |
| TinyLlama-1.1B-Chat | 50% | 17.27 | 26.37 | +52.7% |
| TinyLlama-1.1B-Chat | 60% | 17.27 | 51.94 | +200.8% |
| TinyLlama-1.1B-Chat | 70% | 17.27 | 253.98 | +1,370.5% |
| TinyLlama-1.1B-Chat | 80% | 17.27 | 1,265.86 | +7,229.5% |
| TinyLlama-1.1B-Chat | 90% | 17.27 | 2,317.60 | +13,319.1% |

**TinyLlama** degrades gracefully to 50% (+53%) then sharply beyond 60–70%, consistent with
Wanda paper findings on larger models.

**GPT-2** degrades severely even at 50%. The PPL is non-monotonic: 70% → 10,544, then drops
to 5,989 at 80% and rises to 6,257 at 90%. This is a calibration artifact — Wanda uses
activation statistics from 4 calibration batches × 4 samples (16 samples), which is
insufficient for the 117M-parameter GPT-2. The 80% mask happened to preserve slightly more
impactful weights than the 70% mask due to the small calibration set. The SpGEMM kernel
timing results are independent of pruning quality and remain valid.

---

## 8. Analysis & Discussion

### 8.1 The Dominant Finding: Dense GEMM Outperforms All Sparse Approaches

The most significant result of this evaluation is that **the dense 16×16 tiled GEMM baseline
is faster than both cuSPARSE and the naive sparse kernel at every one of the 54 tested
real-data configurations**, and at 90–95% sparsity in the synthetic crossover analysis.

Speedup of dense GEMM over naive sparse (real data, 90% sparsity):

| Layer | Naive (ms) | Dense (ms) | Dense speedup |
|-------|-----------|-----------|---------------|
| ViT QK | 1.51 | 0.30 | **5.0×** |
| ViT MLP | 27.3 | 4.49 | **6.1×** |
| GPT-2 Attn | 2.36 | 0.87 | **2.7×** |
| GPT-2 MLP | 37.7 | 4.48 | **8.4×** |
| TinyLlama QO | 22.8 | 5.14 | **4.4×** |
| TinyLlama DG | 122.7 | 14.12 | **8.7×** |

At 50% sparsity, the gap is far larger (4–229×) because the naive kernel's scratch buffer
traversal is proportional to nnz while dense uses the same GEMM regardless of sparsity.

**Root cause:** The V100's L1/L2 cache hierarchy is optimized for spatially coherent, coalesced
128-byte transactions. Dense GEMM loads tiles sequentially into shared memory, achieving
near-peak memory bandwidth within each tile. The naive CSR kernel's inner loop accesses
`B_row[col_indices[p]]` where `col_indices[p]` is essentially random — each access is a
cache-line miss. At 90% sparsity, the naive kernel issues ~58K random loads for ViT QK;
the dense kernel issues ~590K sequential loads but at 10× higher throughput. The sequential
throughput advantage of dense exceeds the work-reduction benefit of sparsity at all tested
sparsity levels below 99%.

This finding is consistent with GPU sparse-computation literature: structured sparsity
(block-sparse, 2:4 sparsity) is needed to recover coalescing benefits on GPU. Unstructured
Wanda-pruned sparsity at 90% behaves as random scatter, which plays to dense GEMM's strength.

### 8.2 Naive vs. cuSPARSE: Serial Overhead at High Sparsity

Among the two sparse kernels, naive beats cuSPARSE at high sparsity due to Amdahl's Law.
cuSPARSE's symbolic phase runs on the full matrix dimensions regardless of nnz, creating a
fixed overhead of ~15–21 ms (visible in crossover data: cuSPARSE at 99.9% sparsity is
18.5–20.0 ms for N=1024–6144). The naive kernel has no such overhead.

At 90% sparsity, ViT QK: naive 1.51 ms vs cuSPARSE 21.2 ms — a 14× gap driven almost
entirely by cuSPARSE's fixed dispatch cost. As sparsity increases, the parallel compute
fraction shrinks, making the serial fraction increasingly dominant.

**Output matrix size matters for naive vs cuSPARSE:** For MLP layers (3072×3072 output) at
70% sparsity, cuSPARSE wins by 1.4–1.9× because its tile-based memory access is more
efficient than naive's per-warp 3072-element scratch buffer. This secondary crossover
(by output matrix size) is separate from the sparsity-regime crossover.

### 8.3 Warp Divergence: Synthetic Evidence

From V100 measurements on synthetic 1024×1024 matrices:

| Kernel | Pattern | Sparsity | GFLOPS | GFLOPS/W |
|--------|---------|----------|--------|----------|
| naive | uniform | 50% | 40.98 | 0.501 |
| naive | uniform | 70% | 36.96 | 0.495 |
| naive | powerlaw | 70% | 1.25 | 0.017 |
| naive | powerlaw | 90% | 0.18 | 0.002 |

The **30× GFLOPS drop** from uniform s70 → powerlaw s70 at identical global sparsity confirms
warp divergence as the dominant bottleneck under unstructured sparsity. This directly motivates
the workload-balanced kernel (Person 4).

### 8.4 cuSPARSE Int32 Overflow: Scope and Root Cause

All 15 MISSING cases share the same root cause. cuSPARSE ALG1's symbolic phase tracks
intermediate partial products as int32. When the total exceeds 2³¹−1 ≈ 2.1B, the offset
wraps silently, returning success but writing nnz_C=0.

**vit_mlp / gpt2_mlp at 50% sparsity:**
- nnz_A ≈ 1,179,648; avg nnz per row of B = 1,179,648 / 768 ≈ 1,536
- Total intermediate products ≈ 3,072 × 384 × 1,536 ≈ **1.81 billion** → overflow

**TinyLlama DG at 50% sparsity:**
- down_proj × gate_proj: ~5.77M nnz each → ~6 billion products → overflows by ~3×

The dense and naive kernels are immune (no intermediate product counting).

### 8.5 Scalability with Matrix Size

At 90% sparsity, as N grows from 1024 to 6144:
- **Dense kernel** scales as O(N³) — at N=1024: 0.75 ms; at N=6144: 159 ms (212× for 36× N³).
- **Naive kernel** scales as O(N²) at fixed sparsity — at N=1024: 1.93 ms; at N=6144: 1752 ms
  (908× for 36× N²). The worse-than-N² scaling reflects increasing memory bandwidth pressure.
- **cuSPARSE** scales sub-O(N²) for the compute phase but never drops below its ~20 ms floor,
  causing OOM at N≥5120.

The dense kernel maintains its lead at all tested sizes at 90% sparsity. Dense's O(N³)
scaling will eventually be overtaken by sparse at very large N, but this crossover is outside
the range of transformer weight matrices tested here.

### 8.6 Memory vs. Compute Bound (Roofline Analysis)

A40 peak: 14.1 TFLOPS FP32, 900 GB/s HBM2, machine balance = 15.7 FLOPS/byte.

**Naive kernel at 90% sparsity, layer 5:**

| Layer | nnz_A | nnz_B | Naive (ms) | GFLOPS | AI (FLOP/B) | % peak FLOPS | % peak BW |
|-------|-------|-------|-----------|--------|-------------|-------------|----------|
| ViT QK | 58.9K | 58.9K | 1.40 | 6.47 | 6.4 | 0.017% | 0.14% |
| ViT MLP | 235.9K | 235.9K | 27.1 | 5.36 | 25.6 | 0.014% | 0.029% |
| GPT-2 Attn | 176.9K | 58.9K | 2.26 | 12.05 | 9.6 | 0.032% | 0.19% |
| GPT-2 MLP | 235.9K | 235.9K | 35.1 | 4.13 | 25.6 | 0.011% | 0.023% |
| TinyLlama QO | 419.4K | 419.4K | 24.98 | 6.88 | 17.1 | 0.018% | 0.056% |
| TinyLlama DG | 1.15M | 1.15M | 123.4 | 3.83 | 17.1 | 0.010% | 0.031% |

All AI values (6.4–25.6 FLOP/byte) are well below V100's machine balance of 15.7, placing
every naive case firmly in the memory-bandwidth-bound regime. Achieved bandwidth is only
0.023–0.19% of V100's 900 GB/s peak, confirming that irregular CSR access prevents coalescing.

**Dense kernel** achieves ~3000 GFLOPS (8% of peak FP32) due to coalesced shared-memory
tiling. The 500× gap in achieved GFLOPS between dense (~3000) and naive (~6) directly
explains the wall-clock timing gap.

### 8.7 Person 4 Balanced Kernel (for comparison)

Person 4's workload-balanced kernel achieves correctness on all synthetic test cases
(max error 1.54×10⁻⁴). Its current runtime on T2-uniform-s50 is 196 seconds versus naive's
~16 ms — a 12,000× slowdown. This indicates the flattening and segmented reduction
implementation is correct but not yet optimized. It serves as proof-of-concept for the
load-balanced approach.

---

## 9. Conclusion & Future Work

### 9.1 Hypothesis Validation

| Hypothesis | Result | Evidence |
|------------|--------|----------|
| H1: FPGA achieves higher utilization than GPU at 70–90% sparsity | **SUPPORTED (GPU side confirmed)** | GPU per-warp variance demonstrated by 30× GFLOPS drop under power-law vs. uniform at same sparsity. FPGA simulation results from Persons 1–2 provide the other side. |
| H2: GPU competitive at ~50% sparsity with batching | **PARTIALLY SUPPORTED** | At 50% sparsity, naive outperforms cuSPARSE by 3.3–5.4× on attention layers. Dense GEMM outperforms both by 26–229×, showing the GPU is highly competitive when computation is dense. MLP layers at 50% are cuSPARSE-infeasible (int32 overflow). Batch size scaling not measured. |
| H3: Workload-balanced kernel narrows GPU–FPGA gap | **CORRECTNESS CONFIRMED, PERFORMANCE PENDING** | Person 4's balanced kernel passes correctness (max error 1.54×10⁻⁴) but is 12,000× slower than naive due to unoptimized reduction. |
| H4: GPU–FPGA crossover exists | **CONFIRMED AND EXTENDED** | Crossover between naive and cuSPARSE demonstrated at N≈3072 for 90% sparsity (synthetic). A new crossover between dense and naive is found at ~95–99% sparsity: dense wins below, naive wins above. |

### 9.2 Key Takeaways

1. **Dense GEMM beats all sparse approaches on the V100 for all tested transformer layer sizes
   and sparsities up to 90%.** This is the headline finding. At 90% sparsity, tiled dense GEMM
   is 2.7–8.7× faster than the best sparse kernel. The V100's memory subsystem is optimized for
   coalesced access — unstructured CSR sparsity cannot overcome this fundamental advantage.

2. **Sparse computation pays off only at ≥99% sparsity for N≥1536 (synthetic crossover).** At
   99% sparsity, naive reduces work so drastically (1% of columns per row) that it wins by up
   to 8× over dense. Real transformer weights at 90% sparsity do not reach this regime.

3. **For attention layers (small output matrices), the naive warp kernel dominates over cuSPARSE
   across all sparsities.** At 90% sparsity, naive is 14× faster than cuSPARSE due to
   cuSPARSE's ~20 ms fixed overhead; naive is 9–15× more GFLOPS/W efficient.

4. **cuSPARSE has a hard scalability ceiling** — int32 overflow for all MLP layers at 50%
   sparsity and TinyLlama at 50–70%. Any production SpGEMM system must include a fallback.
   In practice, dense GEMM is the most robust fallback: faster than naive and immune to
   overflow.

5. **Energy efficiency (GFLOPS/W) strongly favors naive over cuSPARSE** for attention layers
   at high sparsity (3.6–14.8× better GFLOPS/W at 70–90%). For MLP layers at 70%, cuSPARSE
   is narrowly more efficient (1.4×).

6. **Practical implication:** For pruned transformer inference at 50–90% sparsity on V100,
   dense GEMM is the fastest single-kernel option. Sparse kernels become relevant only at
   >95% sparsity or for energy-constrained scenarios where moving fewer bytes matters more
   than latency.

### 9.3 Limitations

- **Dense GEMM dominates for small matrices:** The finding that dense beats sparse at 90%
  sparsity may not generalize to very large matrices (N >> 6144) where O(N³) scaling
  eventually makes dense impractical.
- **No structured sparsity:** Wanda produces unstructured sparsity. Block-sparse or 2:4
  structured formats would enable coalesced sparse access and could change the comparison.
- **No hardware warp efficiency counters:** Nsight Compute profiling blocked by CARC. The
  30× GFLOPS differential is an indirect proxy.
- **Single run timing:** Each kernel timed once after warmup; CARC shared GPU variance ±5%.
- **Batch size = 1:** H2 (GPU competitive with batching) remains only partially validated.
- **ViT accuracy not measured:** Uninitialized CIFAR-100 classifier head.
- **GPT-2 PPL calibration:** 16-sample calibration set is below recommended minimum for
  small models, causing non-monotonic PPL behavior at 70–80% sparsity.

### 9.4 Future Work

- **Structured sparsity (2:4 / block-sparse):** NVIDIA's sparse Tensor Core path in cuSPARSE
  exploits hardware 2:4 sparsity support — likely to beat dense at 50% sparsity.
- **cuBLAS dense baseline:** Replace our naive tiled GEMM with cuBLAS for the dense baseline;
  expected to achieve 50–70% of V100 peak, further widening the dense vs sparse gap.
- **Optimized balanced kernel:** Fix Person 4's 12,000× slowdown via shared-memory reduction.
- **Batched SpGEMM:** Study data parallelism scaling.
- **Tensor parallelism:** Partition weight matrices across multiple GPUs.
- **Half-precision (FP16):** Expected to double dense GEMM throughput.
- **Larger calibration set:** Re-run Wanda with 32+ batches for more representative PPL.

---

## 10. References

[1] Sun et al., "A Simple and Effective Pruning Approach for Large Language Models (Wanda)," ICLR 2024.  
[2] Frantar & Alistarh, "SparseGPT: Massive Language Models Can Be Accurately Pruned in One Shot," ICML 2023.  
[3] NVIDIA, "cuSPARSE Library Documentation," 2025.  
[4] Qin et al., "SIGMA: A Sparse and Irregular GEMM Accelerator with Flexible Interconnects for DNN Training," HPCA 2020.  
[5] NVIDIA, "Nsight Compute Profiling Guide," 2025.

---

## Appendix A: Full Timing Tables

### A.1 ViT — All Layers and Sparsities

QK = query × key (768×768 output). MLP = intermediate × output (3072×3072 output).

| Label | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|--------------|------------|------------|---------|
| vit_qk_l0_s50 | 43.1 | 9.32 | **0.31** | dense 30× |
| vit_qk_l0_s70 | 26.4 | 4.61 | **0.30** | dense 15× |
| vit_qk_l0_s90 | 21.2 | 1.75 | **0.31** | dense 5.7× |
| vit_mlp_l0_s50 | INT32 OVF | 1129.1 | **4.49** | dense 251× |
| vit_mlp_l0_s70 | 214.2 | 397.4 | **4.50** | dense 88× |
| vit_mlp_l0_s90 | 36.8 | 36.9 | **4.50** | dense 8.2× |
| vit_qk_l5_s50 | 42.9 | 7.68 | **0.31** | dense 25× |
| vit_qk_l5_s70 | 27.9 | 3.61 | **0.30** | dense 12× |
| vit_qk_l5_s90 | 21.3 | 1.40 | **0.30** | dense 4.7× |
| vit_mlp_l5_s50 | INT32 OVF | 618.6 | **4.48** | dense 138× |
| vit_mlp_l5_s70 | 211.9 | 252.8 | **4.49** | dense 56× |
| vit_mlp_l5_s90 | 36.4 | 27.1 | **4.48** | dense 6.0× |
| vit_qk_l11_s50 | 42.6 | 6.94 | **0.30** | dense 23× |
| vit_qk_l11_s70 | 28.1 | 3.37 | **0.30** | dense 11× |
| vit_qk_l11_s90 | 21.0 | 1.39 | **0.30** | dense 4.6× |
| vit_mlp_l11_s50 | INT32 OVF | 504.3 | **4.49** | dense 112× |
| vit_mlp_l11_s70 | 215.3 | 170.3 | **4.47** | dense 38× |
| vit_mlp_l11_s90 | 33.6 | 17.9 | **4.50** | dense 4.0× |

### A.2 GPT-2 — All Layers and Sparsities

Attn = c_attn × c_proj (2304×768 output). MLP = c_fc × c_proj_mlp (3072×3072 output).

| Label | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|--------------|------------|------------|---------|
| gpt2_attn_l0_s50 | 87.7 | 27.4 | **0.84** | dense 33× |
| gpt2_attn_l0_s70 | 42.4 | 9.88 | **0.84** | dense 12× |
| gpt2_attn_l0_s90 | 22.3 | 2.28 | **0.94** | dense 2.4× |
| gpt2_mlp_l0_s50 | INT32 OVF | 1072.3 | **4.48** | dense 239× |
| gpt2_mlp_l0_s70 | 214.6 | 390.0 | **4.49** | dense 87× |
| gpt2_mlp_l0_s90 | 38.0 | 39.3 | **4.48** | dense 8.5× |
| gpt2_attn_l5_s50 | 85.1 | 24.8 | **0.84** | dense 30× |
| gpt2_attn_l5_s70 | 41.2 | 10.1 | **0.84** | dense 12× |
| gpt2_attn_l5_s90 | 21.7 | 2.26 | **0.84** | dense 2.7× |
| gpt2_mlp_l5_s50 | INT32 OVF | 918.1 | **4.49** | dense 204× |
| gpt2_mlp_l5_s70 | 212.8 | 342.4 | **4.51** | dense 76× |
| gpt2_mlp_l5_s90 | 37.5 | 35.1 | **4.89** | dense 7.2× |
| gpt2_attn_l11_s50 | 84.8 | 27.8 | **0.84** | dense 33× |
| gpt2_attn_l11_s70 | 41.3 | 11.1 | **0.84** | dense 13× |
| gpt2_attn_l11_s90 | 21.6 | 2.53 | **0.84** | dense 3.0× |
| gpt2_mlp_l11_s50 | INT32 OVF | 1001.9 | **4.49** | dense 223× |
| gpt2_mlp_l11_s70 | 212.3 | 364.3 | **4.49** | dense 81× |
| gpt2_mlp_l11_s90 | 37.3 | 38.6 | **4.48** | dense 8.3× |

### A.3 TinyLlama — All Layers and Sparsities

QO = q_proj × o_proj (2048×2048 output). DG = down_proj × gate_proj (2048×2048 output).

| Label | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Fastest |
|-------|--------------|------------|------------|---------|
| tllm_qo_l0_s50 | INT32 OVF | 560.8 | **5.16** | dense 109× |
| tllm_qo_l0_s70 | 193.4 | 131.0 | **5.14** | dense 25× |
| tllm_qo_l0_s90 | 36.2 | 17.7 | **5.14** | dense 3.4× |
| tllm_dg_l0_s50 | INT32 OVF | 3196.9 | **14.08** | dense 227× |
| tllm_dg_l0_s70 | INT32 OVF | 1099.9 | **14.11** | dense 78× |
| tllm_dg_l0_s90 | 78.9 | 119.4 | **14.14** | dense 5.6× |
| tllm_qo_l10_s50 | INT32 OVF | 869.4 | **5.15** | dense 169× |
| tllm_qo_l10_s70 | 218.9 | 260.1 | **5.16** | dense 50× |
| tllm_qo_l10_s90 | 39.3 | 23.3 | **5.14** | dense 4.5× |
| tllm_dg_l10_s50 | INT32 OVF | 3215.1 | **14.12** | dense 228× |
| tllm_dg_l10_s70 | INT32 OVF | 1101.9 | **14.15** | dense 78× |
| tllm_dg_l10_s90 | 82.0 | 123.3 | **14.14** | dense 5.8× |
| tllm_qo_l21_s50 | INT32 OVF | 789.5 | **5.14** | dense 154× |
| tllm_qo_l21_s70 | 227.1 | 256.2 | **5.13** | dense 50× |
| tllm_qo_l21_s90 | 44.2 | 27.6 | **5.14** | dense 5.4× |
| tllm_dg_l21_s50 | INT32 OVF | 3267.8 | **14.11** | dense 232× |
| tllm_dg_l21_s70 | INT32 OVF | 1125.7 | **14.14** | dense 80× |
| tllm_dg_l21_s90 | 84.5 | 125.3 | **14.08** | dense 6.0× |

### A.4 Crossover — Full Results

| Sparsity | N | cuSPARSE (ms) | Naive (ms) | Dense (ms) | Winner |
|----------|---|--------------|------------|------------|--------|
| 90% | 1024 | 132.87 | 1.93 | **0.75** | dense |
| 90% | 2048 | 41.72 | 17.88 | **5.24** | dense |
| 90% | 3072 | 97.85 | 135.29 | **19.05** | dense |
| 90% | 4096 | 215.59 | 420.89 | **40.29** | dense |
| 90% | 5120 | OOM | 972.52 | **107.21** | dense |
| 90% | 6144 | OOM | 1752.14 | **159.31** | dense |
| 95% | 1024 | 19.28 | 1.30 | **0.67** | dense |
| 95% | 1536 | 21.10 | **2.03** | 2.23 | naive |
| 95% | 2048 | 24.42 | **5.00** | 5.14 | naive |
| 95% | 2560 | 30.26 | 14.88 | **10.91** | dense |
| 95% | 4096 | 67.01 | 104.20 | **40.30** | dense |
| 95% | 6144 | 181.89 | 434.76 | **158.88** | dense |
| 99% | 1024 | 19.34 | 0.96 | **0.67** | dense |
| 99% | 1536 | 19.59 | **1.25** | 2.23 | naive |
| 99% | 3072 | 20.95 | **3.08** | 19.10 | naive |
| 99% | 6144 | 24.23 | **21.20** | 163.28 | naive |
| 99.9% | 1024 | 19.98 | 0.92 | **0.69** | dense |
| 99.9% | 1536 | 19.20 | **1.04** | 2.28 | naive |
| 99.9% | 6144 | 19.50 | **3.66** | 159.20 | naive |
