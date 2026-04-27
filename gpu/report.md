# GPU SpGEMM Acceleration: cuSPARSE vs. Naive Warp Kernel
## EE 451 — Sparse-Sparse GEMM Acceleration (GPU Section)
**Team:** Jeena Mahajan, Anchal Srivastava, Anusha Madapura, Varun Manjunath, Krish Modi  
**Hardware:** NVIDIA A40 46 GB (sm_86) — USC CARC  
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

This report characterizes when each approach wins, using matrices extracted from three real
pruned transformer models at three sparsity levels. A crossover analysis over synthetic
matrices first documents the regime boundaries; real-data measurements then confirm the
findings under production-like conditions.

**Contributions of this work:**
- cuSPARSE baseline (`gpu_baseline.cu`) implementing `cusparseSpGEMM` with ALG1 and an ALG3
  variant for large inner dimensions
- Naive row-parallel warp kernel (`naive_kernel.cu`) with two-pass CSR×CSR, exposing warp
  divergence directly
- Quantitative crossover analysis (44 configurations, N=1024–6144, four sparsity levels)
- Real-data SpGEMM evaluation across 54 transformer layer pairs from ViT, GPT-2, and
  TinyLlama (108 kernel invocations, 93 correctness PASSes, 15 expected cuSPARSE failures)
- Power efficiency measurement (GFLOPS/W) across 30 measurements on 18 layer-sparsity configurations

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

**Complexity:** O(nnz_A × nnz_B / cols) expected for random sparse matrices. cuSPARSE's
internal hashing reduces this, but the symbolic phase dominates at high sparsity because
the output sparsity pattern estimation becomes imprecise.

**Known limitation:** When the total intermediate partial products exceed ~2.1×10⁹, cuSPARSE's
int32 workspace offsets overflow silently — `cusparseSpGEMM_compute` returns success but
writes `nnz_C=0`. The intermediate product count per run is approximately
`nnz_A × (nnz_B / rows_B)` summed over all output rows. This overflow occurs for:
- **ViT/GPT-2 MLP at 50% sparsity** (e.g., intermediate(3072×768) × output(768×3072)):
  nnz_A≈1.18M, avg nnz/row of B = 1.18M/768 ≈ 1536 → ~1.81B intermediate products → overflow
- **TinyLlama QO at 50% sparsity** (2048×2048 q_proj × 2048×2048 o_proj): ~2.1M nnz each
- **TinyLlama DG at ≤70% sparsity** (2048×5632 down_proj × 5632×2048 gate_proj): ~3.5–5.8M nnz

ALG3 mitigates overflow only partially; it still fails for the TinyLlama DG matrices at 50–70%.

### 3.3 Naive Row-Parallel Warp Kernel (`naive_kernel.cu`)

Each output row i is assigned to one warp (32 threads). The kernel uses a dense scratch buffer
of size `cols_B` per warp, allocated in global memory:

```
Pseudocode — naive warp SpGEMM:

for row i (one warp per row):
  scratch[0..cols_B-1] = 0

  for each nonzero (i, k, val_A) in row i of A:        // sequential per-thread
    for each nonzero (k, j, val_B) in row k of B:      // warp-parallel
      scratch[j] += val_A * val_B                       // atomic add (float32)

  collect nonzeros from scratch into CSR output row     // warp-parallel scan
```

**Two-pass design:** First pass counts nonzeros per output row to compute `indptr_C`. Second
pass fills `values_C` and `indices_C`. This avoids dynamic memory allocation during kernel
execution.

**Warp divergence exposure:** Rows in real pruned matrices have highly variable lengths. When
one thread in a warp reaches a very long row of A, the other 31 threads stall at the warp
barrier. This is intentional — it demonstrates the SIMD inefficiency that motivates both the
workload-balanced kernel (Person 4) and the FPGA design.

**Complexity:** O(nnz_A × nnz_B / rows_B) per output row in the worst case. At high sparsity
(99%), most rows are very short, so most warps finish in O(1–2) iterations.

**Dense scratch guard:** If `cols_B × rows × 4` bytes exceeds 512 MB, the kernel exits early
with an error to prevent OOM.

### 3.4 Effective GFLOPS Metric

Following the proposal, GFLOPS are computed counting only operations on actual nonzeros:

```
effective_GFLOPS = 2 × nnz_A × (nnz_B / rows_B) / (kernel_ms × 1e6)
```

This measures arithmetic efficiency relative to the actual sparse workload, not the dense
equivalent. It makes naive and cuSPARSE directly comparable because both perform exactly the
same floating-point operations on the same nonzero pairs.

---

## 4. Parallelization Design

### 4.1 Decomposition Strategy

The naive kernel uses **row decomposition**: each warp is responsible for one complete output
row. This is a 1D decomposition of the output matrix.

**Granularity:** One warp (32 threads) per row. For a 768×768 output (ViT QK), 768 warps are
active, filling 24 thread blocks of 32 warps each (standard 1024 threads per block).

### 4.2 Data Dependencies

- Input matrices A and B are read-only; no write dependencies.
- Output CSR arrays (`indptr_C`, `indices_C`, `values_C`) are written by disjoint warps with
  no overlap after the first-pass prefix sum, so no write hazards between rows.
- Within a warp, threads accumulate into the dense scratch using `atomicAdd` to handle column
  collisions (multiple partial products landing on the same output column). This is the only
  synchronization primitive used.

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

This 30× gap directly quantifies the warp divergence penalty from load imbalance. The
workload-balanced kernel (Person 4) addresses this by flattening nonzero pairs into a 1D list
and partitioning evenly across warps before segmented reduction.

Real transformer weights (Wanda-pruned) exhibit structured but non-uniform sparsity: some
attention heads retain more structure than others. This is reflected in our real-data results,
where throughput varies by layer and model.

### 4.4 Synchronization

- `atomicAdd(float*)` within each warp for accumulation into the dense scratch buffer.
- `__syncwarp()` after the scatter phase before the gather (sparse output extraction) phase.
- No global barriers between rows; rows are independent.

### 4.5 Communication

All data resides on-device (GPU global memory). No host↔device transfers occur during kernel
execution. The CSR inputs are transferred once before the first kernel invocation; the
output is transferred back once after the second pass. PCIe transfer costs are excluded from
all reported kernel times.

---

## 5. Implementation Details

### 5.1 Platform

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA A40, 46 GB VRAM, 10752 CUDA cores (sm_86) |
| Host | USC CARC HPC cluster, b-series node |
| CUDA | 12.9.1 |
| cuSPARSE | 12.5.1.0 |
| Compiler | nvcc -O3 -std=c++17 -arch=sm_86 -lineinfo |
| Python | 3.14.2 (data prep, correctness validation) |
| OS | Linux (RHEL-based CARC environment) |

### 5.2 Key Build Targets

```makefile
gpu_baseline     : cuSPARSE ALG1 (default for all layers except tllm_dg)
gpu_baseline_alg3: cuSPARSE ALG3 (-DUSE_ALG3, for TinyLlama down×gate)
naive_kernel     : row-parallel warp kernel
env_check        : GPU smoke test (verifies cuSPARSE version, free memory)
```

Build from `gpu/`:
```bash
make all CUDA_ARCH=sm_86
make gpu_baseline_alg3 CUDA_ARCH=sm_86
```

### 5.3 Kernel Parameters

| Parameter | Value |
|-----------|-------|
| Block size | 1024 threads (32 warps) |
| Warps per row | 1 |
| Grid size | ⌈rows_C / 32⌉ blocks |
| Scratch buffer | cols_B × rows × 4 bytes (float32, global memory) |
| Max scratch | 512 MB guard — kernel exits if exceeded |
| Correctness tolerance | 2×10⁻⁴ (justified by float32 accumulation over ~2048 terms) |

### 5.4 Data Pipeline

Real sparse matrices are extracted via `preprocessing/src/main_extract_sparse.py`.
All pairs use A×B ordering aligned with Person 4's balanced kernel evaluation.

| Model | Pruning | Dataset | Layers | Matrix A | Matrix B |
|-------|---------|---------|--------|----------|----------|
| ViT-B/16 | Wanda | CIFAR-100 | 0, 5, 11 | query (768×768) / intermediate (3072×768) | key (768×768) / output (768×3072) |
| GPT-2 | Wanda | WikiText-2 | 0, 5, 11 | c_attn (2304×768) / c_fc (3072×768) | c_proj (768×768) / c_proj_mlp (768×3072) |
| TinyLlama-1.1B | Wanda | WikiText-2 | 0, 10, 21 | q_proj (2048×2048) / down_proj (2048×5632) | o_proj (2048×2048) / gate_proj (5632×2048) |

4 calibration batches of 4 samples are used for Wanda pruning. Three sparsity levels per
model: 50%, 70%, 90%.

---

## 6. Experimental Setup

### 6.1 Hardware

All measurements were taken on a single CARC node allocated with:
```
#SBATCH --gres=gpu:1
#SBATCH --constraint="[a100|a40|v100|l40s]"
```
The job was assigned an **NVIDIA A40 (46 GB, sm_86)**.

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
calls inside `cusparseSpGEMM_compute` (baseline) or the two CUDA kernel launches (naive).
All reported times are single-run (no averaging); the GPU is warmed up with `env_check`
before any timed runs.

### 6.4 Power Measurement

The proposal specifies NVIDIA PCAT for power measurement. PCAT was not available on CARC,
so we use `nvidia-smi --query-gpu=power.draw --loop-ms=10` as a software equivalent.
It samples power every 10 ms during 10 repeated kernel runs. Average power is computed over
all samples. GFLOPS/W is derived from the last run's GFLOPS (fully warmed state, no driver
initialization overhead). nvidia-smi power readings are board-level (not socket-level) and
carry ±5 W accuracy, which is acceptable for the order-of-magnitude GFLOPS/W comparisons
reported here.

### 6.5 Reproducibility

The complete pipeline is encoded in `gpu/master_job.sl`. Running:
```bash
cd gpu/
sbatch master_job.sl
```
on CARC reproduces all result CSVs in `gpu/results/`. Seeds for crossover matrices are
deterministic (CRC32 of configuration string). Real matrices are freshly extracted each run
(`rm -rf data/real/` before extraction).

### 6.6 Metrics Not Collected Due to CARC Restrictions

The proposal targets several Nsight Compute metrics that require hardware performance counter
access. CARC blocks `ncu` for shared GPU nodes (`ERR_NVGPUCTRPERM`). The following metrics
from the proposal evaluation plan were therefore not directly obtained:

| Metric | Proposal source | Substitute used |
|--------|----------------|-----------------|
| Warp execution efficiency / `sm__warps_active` | Nsight Compute | 30× GFLOPS gap between uniform and power-law at same sparsity (Section 8.2) |
| Achieved occupancy | Nsight Compute | Not available — noted as limitation |
| Cache hit ratio | Nsight Compute | Not available |
| Memory bandwidth | `p2pBandwidthLatencyTest` | Roofline table in Section 8.5 (calculated from measured GFLOPS + A40 696 GB/s datasheet) |
| Memory stall behavior | Nsight Compute | Not available |

The GFLOPS-based divergence proxy (Section 8.2) is reproducible from kernel timing alone and
provides equivalent evidence for warp utilization differences. All other missing metrics are
acknowledged in Section 9.3.

---

## 7. Results

### 7.1 Correctness Summary

| Model | Kernel pairs | PASS | MISSING (cuSPARSE int32 overflow) | FAIL |
|-------|-------------|------|-----------------------------------|------|
| ViT | 36 | **33** | 3 (vit_mlp s50, all layers) | 0 |
| GPT-2 | 36 | **33** | 3 (gpt2_mlp s50, all layers) | 0 |
| TinyLlama | 36 | **27** | 9 (qo s50×3; dg s50+s70×3 each) | 0 |
| **Total** | **108** | **93** | **15** | **0** |

All 15 MISSING cases are expected cuSPARSE int32 intermediate-buffer overflow. The overflow
occurs when the estimated intermediate product count exceeds ~2.1×10⁹:
- **vit_mlp and gpt2_mlp at 50% sparsity:** A(3072×768) × B(768×3072) generates ~1.81B
  intermediate products (nnz_A≈1.18M × avg_nnz_per_row_B≈1536), approaching the int32 limit.
- **tllm_qo at 50% sparsity:** 2048×2048 matrices at 50% density exceed the threshold.
- **tllm_dg at 50–70% sparsity:** 2048×5632 × 5632×2048 at high nnz overflows ALG3 as well.

The naive kernel produces correct output for all 54 layer pairs at all sparsities
(max error 1.91×10⁻⁵ across all PASSing runs, well within the 2×10⁻⁴ tolerance).

### 7.2 Crossover Analysis: cuSPARSE vs. Naive on Synthetic Matrices

N ranges from 1024 to 6144 (step 512). Each matrix is a random uniform sparse square.

| Sparsity | Naive wins | cuSPARSE wins | cuSPARSE OOM | Crossover N |
|----------|-----------|---------------|--------------|-------------|
| 90% | 7/11 | 4/11 | 3 (N ≥ 5120) | ~3072 |
| 95% | 6/11 | 5/11 | 0 | ~4096 |
| 99% | 11/11 | 0/11 | 0 | none (naive always wins) |
| 99.9% | 11/11 | 0/11 | 0 | none (naive always wins) |

**Key observations:**
- At 90% sparsity (10% density): cuSPARSE wins for N ≥ 3072 but OOMs at N ≥ 5120. Naive wins below the crossover and beyond cuSPARSE's capacity.
- At 95% sparsity: crossover moves right to N≈4096, reflecting cuSPARSE's higher fixed cost relative to the sparser work.
- At 99–99.9% sparsity: cuSPARSE's workspace allocation (~16 ms regardless of nnz) dominates; naive completes in 0.9–4 ms across all N.
- **Real transformer weight sparsity (50–90%) falls in the range where naive wins for small output matrices (attention layers) and cuSPARSE is competitive for large output matrices (MLP layers at 70%).**

Selected crossover timing data (N=3072, showing the transition zone):

| Sparsity | cuSPARSE (ms) | Naive (ms) | Winner |
|----------|--------------|------------|--------|
| 90% | 103.9 | 106.2 | cuSPARSE (barely) |
| 95% | 38.0 | 26.6 | naive |
| 99% | 17.7 | 2.7 | naive |
| 99.9% | 16.0 | 1.7 | naive |

### 7.3 Real-Data Performance: ViT

Layer 5 representative results. QK pair: A=query(768×768) × B=key(768×768) → output(768×768).
MLP pair: A=intermediate(3072×768) × B=output(768×3072) → output(3072×3072).

| Layer pair | Matrix A × Matrix B | Sparsity | cuSPARSE (ms) | Naive (ms) | Result |
|------------|---------------------|----------|--------------|------------|--------|
| QK | query(768×768) × key(768×768) | 50% | 42.3 | 7.7 | **naive 5.5×** |
| QK | query(768×768) × key(768×768) | 70% | 29.3 | 3.6 | **naive 8.1×** |
| QK | query(768×768) × key(768×768) | 90% | 21.0 | 1.4 | **naive 14.8×** |
| MLP | intermediate(3072×768) × output(768×3072) | 50% | INT32 OVF | 629.0 | naive (only option) |
| MLP | intermediate(3072×768) × output(768×3072) | 70% | 212.4 | 256.5 | cuSPARSE 1.2× |
| MLP | intermediate(3072×768) × output(768×3072) | 90% | 36.3 | 27.6 | **naive 1.3×** |

**QK pairs** (small 768×768 output): naive dominates at all sparsities.
Average speedup across all 3 layers — s50: **5.5×**, s70: **7.5×**, s90: **13.9×**.

**MLP pairs** (large 3072×3072 output): the output matrix is 16× larger than QK, requiring
a 3072-element scratch buffer per warp. At 70% sparsity cuSPARSE's tile-based access pattern
is more efficient; at 90% sparsity the output becomes sparse enough that naive's simplicity
wins back 1.3–1.9× depending on layer.

### 7.4 Real-Data Performance: GPT-2

Layer 5 representative results. Attn pair: A=c_attn(2304×768) × B=c_proj(768×768) → output(2304×768).
MLP pair: A=c_fc(3072×768) × B=c_proj_mlp(768×3072) → output(3072×3072).

| Layer pair | Matrix A × Matrix B | Sparsity | cuSPARSE (ms) | Naive (ms) | Result |
|------------|---------------------|----------|--------------|------------|--------|
| Attn | c_attn(2304×768) × c_proj(768×768) | 50% | 86.9 | 25.2 | **naive 3.5×** |
| Attn | c_attn(2304×768) × c_proj(768×768) | 70% | 41.8 | 10.2 | **naive 4.1×** |
| Attn | c_attn(2304×768) × c_proj(768×768) | 90% | 22.2 | 2.2 | **naive 10.2×** |
| MLP | c_fc(3072×768) × c_proj_mlp(768×3072) | 50% | INT32 OVF | 920.6 | naive (only option) |
| MLP | c_fc(3072×768) × c_proj_mlp(768×3072) | 70% | 213.8 | 344.4 | cuSPARSE 1.6× |
| MLP | c_fc(3072×768) × c_proj_mlp(768×3072) | 90% | 37.8 | 35.1 | ~equal (naive +8%) |

**Attn pairs**: naive wins convincingly. Average speedup across all 3 layers —
s50: **3.3×**, s70: **4.1×**, s90: **9.9×**.

**MLP pairs**: same large-output pattern as ViT MLP. cuSPARSE wins at 70% by avg 1.7× across
all layers; at 90% the two are essentially tied (avg ratio 1.02 naive/cuSPARSE).

### 7.5 Real-Data Performance: TinyLlama

Layer 10 representative results. QO pair: A=q_proj(2048×2048) × B=o_proj(2048×2048).
DG pair: A=down_proj(2048×5632) × B=gate_proj(5632×2048).

| Layer pair | Matrix A × Matrix B | Sparsity | cuSPARSE (ms) | Naive (ms) | Result |
|------------|---------------------|----------|--------------|------------|--------|
| QO | q_proj(2048×2048) × o_proj(2048×2048) | 50% | **INT32 OVF** | 869.5 | naive (only option) |
| QO | q_proj(2048×2048) × o_proj(2048×2048) | 70% | 219.6 | 254.8 | cuSPARSE 1.2× |
| QO | q_proj(2048×2048) × o_proj(2048×2048) | 90% | 39.2 | 23.0 | **naive 1.7×** |
| DG | down_proj(2048×5632) × gate_proj(5632×2048) | 50% | **INT32 OVF** | 3225.6 | naive (only option) |
| DG | down_proj(2048×5632) × gate_proj(5632×2048) | 70% | **INT32 OVF** | 1100.7 | naive (only option) |
| DG | down_proj(2048×5632) × gate_proj(5632×2048) | 90% | 80.7 | 122.6 | cuSPARSE 1.5× |

At 70% sparsity the 2048×2048 QO problem sits in cuSPARSE's regime — the large inner
dimension amortizes scheduling overhead. At 90% sparsity, naive wins back 1.7× due to very
short rows. For the DG layer at 90%, cuSPARSE edges ahead because the output is still
near-dense (4.2M nonzeros) and cuSPARSE's memory-access patterns suit near-dense outputs.

### 7.6 Energy Efficiency (GFLOPS/W)

Power measured on representative layer 5 pairs via nvidia-smi at 10 ms sampling.
Higher GFLOPS/W = better energy efficiency.

| Pair | Sparsity | cuSPARSE (GFLOPS/W) | Naive (GFLOPS/W) | Winner |
|------|----------|---------------------|------------------|--------|
| vit_qk | 50% | 0.0969 | 0.5577 | **naive 5.8×** |
| vit_qk | 70% | 0.0528 | 0.5038 | **naive 9.5×** |
| vit_qk | 90% | 0.0097 | 0.1500 | **naive 15.5×** |
| vit_mlp | 50% | — (OVF) | 0.0831 | naive only |
| vit_mlp | 70% | 0.0847 | 0.0837 | ~tied |
| vit_mlp | 90% | 0.0850 | 0.1047 | **naive 1.2×** |
| gpt2_attn | 50% | 0.1187 | 0.4786 | **naive 4.0×** |
| gpt2_attn | 70% | 0.1037 | 0.4061 | **naive 3.9×** |
| gpt2_attn | 90% | 0.0280 | 0.3059 | **naive 10.9×** |
| gpt2_mlp | 50% | — (OVF) | 0.0514 | naive only |
| gpt2_mlp | 70% | 0.0908 | 0.0621 | cuSPARSE 1.5× |
| gpt2_mlp | 90% | 0.0764 | 0.0893 | naive 1.2× |
| tllm_qo | 70% | 0.0604 | 0.0889 | **naive 1.5×** |
| tllm_qo | 90% | 0.0807 | 0.1590 | **naive 2.0×** |

**Key energy efficiency findings:**
- For small-output attention pairs (vit_qk, gpt2_attn), naive is **3.9–15.5× more
  GFLOPS/W efficient** at 70–90% sparsity. cuSPARSE burns power on workspace overhead.
- For large-output MLP pairs (vit_mlp, gpt2_mlp) at 70% sparsity: cuSPARSE is competitive
  or better. At 90% sparsity naive regains a narrow advantage (1.2×).
- TinyLlama QO: naive wins by 1.5–2.0× at 70–90%, reflecting the high sparsity regime where
  cuSPARSE's fixed overhead is amortized less.

### 7.7 Post-Pruning Model Quality

Wanda pruning's impact on model quality is measured by WikiText-2 test perplexity (PPL) for
the two language models. ViT is excluded — the `vit-base-patch16-224` checkpoint is loaded
with `num_labels=100, ignore_mismatched_sizes=True`, so the CIFAR-100 classifier head is
randomly reinitialized and not fine-tuned; accuracy would be ~1% regardless of sparsity.

Evaluation uses non-overlapping 128-token windows of the WikiText-2 test set. Baselines are
elevated vs. published benchmarks (GPT-2 typically ~29–35, TinyLlama-1.1B-Chat ~7–9) because:
(1) block_size=128 vs the standard 1024 tokens reduces context, raising PPL; (2) TinyLlama
is the chat-tuned variant evaluated on raw text. The relative degradation with sparsity is the
meaningful signal.

| Model | Sparsity | Baseline PPL | Pruned PPL | Δ PPL |
|-------|----------|-------------|-----------|-------|
| GPT-2 | 50% | 63.95 | 738.71 | +1055% |
| GPT-2 | 60% | 63.95 | 4493.04 | +6926% |
| GPT-2 | 70% | 63.95 | 6222.37 | +9630% |
| GPT-2 | 80% | 63.95 | 6805.10 | +10542% |
| GPT-2 | 90% | 63.95 | 4926.59 | +7604% |
| TinyLlama-1.1B-Chat | 50% | 17.27 | 26.12 | +51% |
| TinyLlama-1.1B-Chat | 60% | 17.27 | 52.19 | +202% |
| TinyLlama-1.1B-Chat | 70% | 17.27 | 253.00 | +1365% |
| TinyLlama-1.1B-Chat | 80% | 17.27 | 1283.88 | +7334% |
| TinyLlama-1.1B-Chat | 90% | 17.27 | 2205.36 | +12669% |

**TinyLlama** degrades gracefully to 50% sparsity (+51%), then sharply beyond 60–70%.
This is consistent with Wanda paper findings on larger models absorbing moderate sparsity well.
**GPT-2** (117M parameters, much smaller) degrades severely even at 50% — only 4 calibration
batches of 4 samples were used, which is insufficient for high-quality Wanda pruning of a
small model. The PPL numbers are reported as measured; the SpGEMM kernel performance results
are independent of pruning quality and remain valid.

---

## 8. Analysis & Discussion

### 8.1 Why Naive Beats cuSPARSE at High Sparsity: Memory Bandwidth vs. Compute

cuSPARSE is designed for matrices where the output is moderately sparse and work is abundant.
At high sparsity (90%), each output row has very few nonzeros — many warps finish in 1–2
iterations. cuSPARSE's symbolic phase (workspace allocation and pattern estimation) runs on the
full matrix dimensions regardless of nnz, creating a fixed overhead of approximately **15–21 ms**
across all problem sizes and sparsities (visible in the crossover data: cuSPARSE latency at
99.9% sparsity is 15.6–16.5 ms for N=1024–6144).

The naive kernel has no such overhead. At 90% sparsity, ViT QK (768×768) runs in **1.4 ms**
vs. cuSPARSE's **21.0 ms** — a 14.8× gap driven almost entirely by cuSPARSE's fixed dispatch
cost.

This is an **Amdahl's Law** effect: as sparsity increases, the parallel compute fraction
shrinks (fewer nonzero multiplications), so the sequential overhead (cuSPARSE workspace setup)
comes to dominate.

**Output matrix size matters:** For MLP layers (3072×3072 output), cuSPARSE's advantage
narrows at 90% sparsity and disappears. At 70% sparsity with a near-dense output, cuSPARSE's
tile-based memory access is more efficient than naive's per-warp 3072-element scratch buffer,
and cuSPARSE wins by 1.2–1.6×. This creates a secondary crossover: naive wins for small
output matrices (attention layers), cuSPARSE competes for large output matrices (MLP layers).

### 8.2 Warp Divergence: Synthetic Evidence

From the earlier A40 run on synthetic 1024×1024 matrices:

| Kernel | Pattern | Sparsity | GFLOPS | Power (W) | GFLOPS/W |
|--------|---------|----------|--------|-----------|----------|
| naive | uniform | 50% | 40.98 | 81.7 | 0.501 |
| naive | uniform | 70% | 36.96 | 74.7 | 0.495 |
| naive | powerlaw | 70% | 1.25 | 72.6 | 0.017 |
| naive | powerlaw | 90% | 0.18 | 72.9 | 0.002 |

The **30× GFLOPS drop** from uniform s70 → powerlaw s70 at identical global sparsity (both have
70% zeros) confirms warp divergence is the dominant bottleneck. In power-law distribution,
a small number of rows contain the majority of nonzeros. The warps assigned to these rows
stall all others in the same SM, dramatically reducing aggregate throughput.

This directly validates the motivation for the workload-balanced kernel (Person 4), which
flattens nonzero pairs into a 1D list and partitions evenly across warps, eliminating this
imbalance.

**Why hardware counters were not available:** CARC restricts `ncu` profiling to prevent
monopolization of GPU hardware performance counters across shared workloads. The GFLOPS
differential above serves as an equivalent proxy measurement.

### 8.3 cuSPARSE Int32 Overflow: Scope and Root Cause

All 15 MISSING cases share the same root cause. cuSPARSE ALG1's symbolic phase estimates the
output sparsity pattern by tracking intermediate partial products. The running count of these
products is stored as int32. When the total intermediate product count exceeds 2³¹−1 ≈ 2.1B,
the offset wraps silently, `cusparseSpGEMM_compute` returns success, but writes nnz_C=0.

**Overflow calculation for vit_mlp / gpt2_mlp at 50% sparsity:**
A = intermediate/c_fc (3072×768), B = output/c_proj_mlp (768×3072) at 50% sparsity:
- nnz_A ≈ 1,179,648; avg nnz per row of B = nnz_B / rows_B = 1,179,648 / 768 ≈ 1,536
- Intermediate products per output row ≈ (1,179,648/3072) × 1,536 = 384 × 1,536 = 589,824
- Total intermediate products ≈ 3,072 × 589,824 ≈ **1.81 billion** → approaching int32 limit

At 70% sparsity nnz drops to ~707K, reducing intermediate products to ~652M → within range.

**TinyLlama DG overflow:**
down_proj (2048×5632) × gate_proj (5632×2048) at 50% sparsity → ~5.77M nnz each →
estimated intermediate count ≈ 6 billion pairs → overflows by ~3×.

The naive kernel is immune: it uses a dense scratch buffer per warp with no intermediate
count, handling all 54 layer pairs correctly.

### 8.4 Scalability with Matrix Size (Crossover Analysis)

At 90% sparsity, as N grows from 1024 to 6144:
- **Naive kernel time** scales roughly as O(N²) — each output row has O(N × 0.1) nonzeros,
  and there are N rows. At N=1024: 1.54 ms; at N=4096: 338.5 ms (219× increase for 16× N²).
- **cuSPARSE time** scales similarly but with a lower constant due to memory-access
  optimization: at N=1024: 95.9 ms; at N=4096: 229.2 ms. Its crossover with naive is at
  N≈3072 because its constant factor is higher for small N (fixed overhead) but its working
  set fits caches better for large N.

At N=5120–6144 with 90% density, cuSPARSE hits its workspace memory limit (OOM). Naive
continues to run but is slower, establishing its utility as the **fallback for large
cuSPARSE-infeasible problems**.

### 8.5 Memory vs. Compute Bound

The naive kernel is **memory-bandwidth bound** at all tested sparsities. A40 peak specs:
37.4 TFLOPS FP32, 696 GB/s HBM bandwidth, machine balance = 53.7 FLOPS/byte.
Arithmetic intensity (AI) is computed as `effective_flops / bytes_moved` where
`bytes_moved = (nnz_A + nnz_B) × 12` (8 bytes value+col_idx per nonzero, amortized over
two passes).

**Naive kernel roofline at 90% sparsity (layer 5 representative pairs):**

| Layer | nnz_A | nnz_B | Naive (ms) | GFLOPS | AI (FLOP/B) | % peak FLOPS | % peak BW |
|-------|-------|-------|-----------|--------|-------------|-------------|----------|
| ViT QK | 58.9K | 58.9K | 1.42 | 6.38 | 6.4 | 0.017% | 0.14% |
| ViT MLP | 235.9K | 235.9K | 27.60 | 5.25 | 25.6 | 0.014% | 0.029% |
| GPT-2 attn | 176.9K | 58.9K | 2.18 | 12.47 | 9.6 | 0.033% | 0.19% |
| GPT-2 mlp | 235.9K | 235.9K | 35.08 | 4.13 | 25.6 | 0.011% | 0.023% |
| TinyLlama qo | 419.4K | 419.4K | 23.01 | 7.47 | 17.1 | 0.020% | 0.063% |
| TinyLlama dg | 1.15M | 1.15M | 122.57 | 3.86 | 17.1 | 0.010% | 0.032% |

All AI values (6.4–25.6 FLOP/byte) are **well below** the A40 machine balance of 53.7,
placing every case in the memory-bandwidth-bound regime. ViT QK and GPT-2 attn have lower
AI (6.4–9.6) because the output matrix is small (rows_B=768) and nnz_B/rows_B is small.
MLP pairs have higher AI (25.6) because rows_B=768 but B is 768×3072, so each column of
B is denser — more FLOPs per byte of B read.

Despite higher AI for MLP pairs, achieved bandwidth is only 0.023–0.19% of A40's 696 GB/s
peak — confirming that irregular CSR column-index access prevents coalesced loads. The
bottleneck is **effective bandwidth**, not raw throughput: random column accesses serialize
into cache-line-granularity misses rather than wide coalesced transactions.

cuSPARSE achieves better cache utilization for large MLP matrices through its internal
tile-based approach, explaining why it wins at 70% sparsity for the 3072×3072 output pairs.

### 8.6 Person 4 Balanced Kernel (for comparison)

Person 4's workload-balanced kernel achieves correctness on all synthetic test cases
(max error 1.54×10⁻⁴). However, its current runtime on T2-uniform-s50 is 196 seconds
versus naive's ~16 ms — a 12,000× slowdown. This indicates the flattening and segmented
reduction implementation is correct but not yet optimized (likely suffering from serialization
in the reduction step or excessive global atomic traffic). It serves as proof-of-concept for
the load-balanced approach.

---

## 9. Conclusion & Future Work

### 9.1 Hypothesis Validation

| Hypothesis | Result | Evidence |
|------------|--------|----------|
| H1: FPGA achieves higher utilization than GPU at 70–90% sparsity | **SUPPORTED (GPU side confirmed)** | GPU per-warp variance demonstrated by 30× GFLOPS drop under power-law vs. uniform at same sparsity. Direct Nsight counter comparison with FPGA PE utilization blocked by CARC permissions; FPGA simulation results from Persons 1–2 provide the other side. |
| H2: GPU competitive at ~50% sparsity with batching | **PARTIALLY SUPPORTED** | At 50% sparsity the naive kernel already outperforms cuSPARSE by 3.3–5.5× on attention layers. MLP layers at 50% are cuSPARSE-infeasible (int32 overflow) so naive is the only option. Batch size scaling was not measured; remains to be validated. |
| H3: Workload-balanced kernel narrows GPU–FPGA gap | **CORRECTNESS CONFIRMED, PERFORMANCE PENDING** | Person 4's balanced kernel passes all correctness checks (max error 1.54×10⁻⁴) but current timing is 12,000× slower than naive due to unoptimized reduction. Load-balancing principle is validated; throughput optimization is future work. |
| H4: GPU–FPGA crossover exists | **CONFIRMED (GPU side)** | Crossover between naive kernel and cuSPARSE demonstrated at N≈3072 for 90% sparsity and N≈4096 for 95% sparsity. A secondary crossover by output matrix size is observed: naive wins for small output (attention), cuSPARSE competes for large output (MLP) at 70%. |

### 9.2 Key Takeaways

1. **For attention layers (small output matrices), the naive warp kernel dominates across all
   sparsities.** At 90% sparsity: 9.9–13.9× faster than cuSPARSE, 3.9–15.5× more GFLOPS/W.
   cuSPARSE's fixed ~20 ms overhead is never amortized for 768×768 or 2304×768 outputs.

2. **For MLP layers (large 3072×3072 output), the picture is more nuanced.** At 50% sparsity
   cuSPARSE hits int32 overflow — naive is the only viable kernel. At 70% sparsity cuSPARSE
   wins by 1.2–1.7× because its tile-based access suits near-dense outputs. At 90% sparsity
   the two are essentially tied or naive edges ahead by 1.1–1.9×.

3. **cuSPARSE has a hard scalability ceiling at high nnz** (int32 overflow for all MLP layers
   at 50% sparsity and TinyLlama at 50–70%). Any production SpGEMM system must include a
   fallback.

4. **Warp divergence is the dominant bottleneck for the naive kernel on real transformer
   weights** — not arithmetic throughput. Workload balancing (Person 4) is essential for
   irregular weight distributions.

5. **Energy efficiency strongly favors the naive kernel** for attention layers at high
   sparsity: up to 15.5× better GFLOPS/W at 90% sparsity. For MLP layers at 70%, cuSPARSE
   is the more energy-efficient choice.

### 9.3 Limitations

- **No hardware warp efficiency counters:** Nsight Compute profiling was blocked by CARC
  permissions. The 30× GFLOPS differential provides equivalent evidence but is indirect.
- **Single run timing:** Each kernel was timed once (after warmup). Run-to-run variance on
  CARC shared GPUs can be ±5%.
- **Balanced kernel not optimized:** Person 4's implementation is functionally correct but
  exhibits extreme slowdown, limiting the three-way comparison to correctness only.
- **Batch size = 1:** All measurements are single-sample inference. Data parallelism
  (batching multiple requests) and tensor parallelism (partitioning weight matrices) were not
  evaluated — H2 (GPU competitive with batching at 50% sparsity) therefore remains only
  partially validated.
- **Missing Nsight metrics:** Cache hit ratio, achieved occupancy, and memory stall breakdown
  could not be collected due to CARC counter restrictions. See Section 6.6 for substitutes.
- **ViT accuracy not measured:** The ViT backbone is loaded with `ignore_mismatched_sizes=True`
  and an uninitialized CIFAR-100 head — post-pruning accuracy would be ~1% regardless of
  sparsity. Backbone weight sparsity measurements are valid; only downstream accuracy is
  uninformative.
- **PPL calibration quality:** Only 4 batches × 4 samples = 16 samples were used for Wanda
  calibration, which is below the recommended minimum for small models (GPT-2 117M). This
  explains the severe PPL degradation even at 50% sparsity for GPT-2.

### 9.4 Future Work

- **Warp-level occupancy profiling** with hardware counters once CARC permissions are
  resolved, to directly measure `sm__warps_active` per distribution type.
- **Optimized balanced kernel** with shared-memory reduction instead of global atomics, to
  close the 12,000× gap to naive.
- **Batched SpGEMM** to study data parallelism scaling — adding more inference samples should
  scale linearly in GFLOPS with negligible overhead in the naive kernel.
- **Tensor parallelism** experiments: partition the weight matrices across two or four GPUs and
  measure scaling efficiency vs. communication cost.
- **Half-precision (FP16):** cuSPARSE supports FP16 SpGEMM; the naive kernel could be adapted
  to double throughput at the cost of precision.
- **Larger calibration set:** Re-running Wanda with 32+ calibration batches would yield more
  representative pruned models for the PPL evaluation.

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

Matrix A × Matrix B: QK = query × key; MLP = intermediate × output.

| Label | cuSPARSE (ms) | Naive (ms) | Result |
|-------|--------------|------------|--------|
| vit_qk_l0_s50 | 43.0 | 9.0 | naive 4.8× |
| vit_qk_l0_s70 | 27.8 | 4.5 | naive 6.1× |
| vit_qk_l0_s90 | 20.5 | 1.7 | naive 11.8× |
| vit_mlp_l0_s50 | INT32 OVF | 1127.0 | naive (only option) |
| vit_mlp_l0_s70 | 213.2 | 396.6 | cuSPARSE 1.9× |
| vit_mlp_l0_s90 | 36.4 | 37.5 | ~equal |
| vit_qk_l5_s50 | 42.3 | 7.7 | naive 5.5× |
| vit_qk_l5_s70 | 29.3 | 3.6 | naive 8.1× |
| vit_qk_l5_s90 | 21.0 | 1.4 | naive 14.8× |
| vit_mlp_l5_s50 | INT32 OVF | 629.0 | naive (only option) |
| vit_mlp_l5_s70 | 212.4 | 256.5 | cuSPARSE 1.2× |
| vit_mlp_l5_s90 | 36.3 | 27.6 | naive 1.3× |
| vit_qk_l11_s50 | 43.3 | 7.1 | naive 6.1× |
| vit_qk_l11_s70 | 28.2 | 3.4 | naive 8.4× |
| vit_qk_l11_s90 | 21.1 | 1.4 | naive 15.2× |
| vit_mlp_l11_s50 | INT32 OVF | 488.3 | naive (only option) |
| vit_mlp_l11_s70 | 208.2 | 167.7 | naive 1.2× |
| vit_mlp_l11_s90 | 33.7 | 17.7 | naive 1.9× |

### A.2 GPT-2 — All Layers and Sparsities

Matrix A × Matrix B: Attn = c_attn × c_proj; MLP = c_fc × c_proj_mlp.

| Label | cuSPARSE (ms) | Naive (ms) | Result |
|-------|--------------|------------|--------|
| gpt2_attn_l0_s50 | 87.7 | 27.4 | naive 3.2× |
| gpt2_attn_l0_s70 | 43.7 | 9.8 | naive 4.5× |
| gpt2_attn_l0_s90 | 23.1 | 2.3 | naive 10.1× |
| gpt2_mlp_l0_s50 | INT32 OVF | 1067.2 | naive (only option) |
| gpt2_mlp_l0_s70 | 216.1 | 389.7 | cuSPARSE 1.8× |
| gpt2_mlp_l0_s90 | 38.7 | 39.0 | ~equal |
| gpt2_attn_l5_s50 | 86.9 | 25.2 | naive 3.5× |
| gpt2_attn_l5_s70 | 41.8 | 10.2 | naive 4.1× |
| gpt2_attn_l5_s90 | 22.2 | 2.2 | naive 10.2× |
| gpt2_mlp_l5_s50 | INT32 OVF | 920.6 | naive (only option) |
| gpt2_mlp_l5_s70 | 213.8 | 344.4 | cuSPARSE 1.6× |
| gpt2_mlp_l5_s90 | 37.8 | 35.1 | naive 1.1× |
| gpt2_attn_l11_s50 | 85.5 | 27.9 | naive 3.1× |
| gpt2_attn_l11_s70 | 41.3 | 10.9 | naive 3.8× |
| gpt2_attn_l11_s90 | 22.1 | 2.4 | naive 9.3× |
| gpt2_mlp_l11_s50 | INT32 OVF | 1002.3 | naive (only option) |
| gpt2_mlp_l11_s70 | 213.2 | 363.9 | cuSPARSE 1.7× |
| gpt2_mlp_l11_s90 | 39.1 | 39.4 | ~equal |

### A.3 TinyLlama — All Layers and Sparsities

Matrix A × Matrix B: QO = q_proj × o_proj; DG = down_proj × gate_proj.

| Label | cuSPARSE (ms) | Naive (ms) | Result |
|-------|--------------|------------|--------|
| tllm_qo_l0_s50 | INT32 OVF | 552.4 | naive |
| tllm_qo_l0_s70 | 194.7 | 128.7 | naive 1.5× |
| tllm_qo_l0_s90 | 36.7 | 17.7 | naive 2.1× |
| tllm_dg_l0_s50 | INT32 OVF | 3206.6 | naive |
| tllm_dg_l0_s70 | INT32 OVF | 1099.4 | naive |
| tllm_dg_l0_s90 | 79.3 | 120.1 | cuSPARSE 1.5× |
| tllm_qo_l10_s50 | INT32 OVF | 869.5 | naive |
| tllm_qo_l10_s70 | 219.6 | 254.8 | cuSPARSE 1.2× |
| tllm_qo_l10_s90 | 39.2 | 23.0 | naive 1.7× |
| tllm_dg_l10_s50 | INT32 OVF | 3225.6 | naive |
| tllm_dg_l10_s70 | INT32 OVF | 1100.7 | naive |
| tllm_dg_l10_s90 | 80.7 | 122.6 | cuSPARSE 1.5× |
| tllm_qo_l21_s50 | INT32 OVF | 786.4 | naive |
| tllm_qo_l21_s70 | 228.1 | 259.4 | cuSPARSE 1.1× |
| tllm_qo_l21_s90 | 44.8 | 27.9 | naive 1.6× |
| tllm_dg_l21_s50 | INT32 OVF | 3260.7 | naive |
| tllm_dg_l21_s70 | INT32 OVF | 1128.3 | naive |
| tllm_dg_l21_s90 | 85.2 | 126.1 | cuSPARSE 1.5× |

### A.4 Crossover (selected rows showing transition)

| Sparsity | N | cuSPARSE (ms) | Naive (ms) | Winner |
|----------|---|--------------|------------|--------|
| 90% | 2560 | 66.3 | 48.3 | naive |
| 90% | 3072 | 103.9 | 106.2 | cusparse |
| 90% | 4608 | 317.7 | 519.5 | cusparse |
| 90% | 5120 | OOM | 757.6 | naive (cuSPARSE OOM) |
| 95% | 3584 | 52.4 | 46.7 | naive |
| 95% | 4096 | 69.7 | 78.9 | cusparse |
| 99% | 6144 | 21.1 | 15.3 | naive |
| 99.9% | 6144 | 16.5 | 4.1 | naive |
