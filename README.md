# Sparse x Sparse GEMM for Pruned LLMs: GPU Kernels vs FPGA Dataflow

Sparse x sparse matrix multiplication (SpGEMM) on real pruned transformer weights, benchmarked across four GPU kernels on an NVIDIA V100 and compared against a SIGMA-style sparse dataflow accelerator model on the FPGA side. EE 451 (Parallel and Distributed Computing), USC, Spring 2026.

- Presentation: [docs/presentation.pdf](docs/presentation.pdf)
- Report: `docs/report.pdf` (to be added)

## Headline finding

- **GPU:** On real Wanda-pruned layer pairs from ViT-B/16, GPT-2 and TinyLlama-1.1B at 50%, 70% and 90% sparsity, a non-tiled dense GEMM was the fastest kernel in all 54 configurations on a V100. The balanced kernel was run on 39 of them and lost every one; cuSPARSE failed on 15 (see Correctness).
- **Where sparse wins:** sparse kernels only won on synthetic random matrices at 95% sparsity or higher. At 90% synthetic sparsity, dense won at every size from N = 1024 to 6144.
- **FPGA:** a cycle-level SIGMA-style dataflow model beat a weight-stationary systolic array with the same PE budget (16,384 PEs), and its advantage grew as weight sparsity increased.

## Why dense wins

- **Cache-resident, coalesced access:** the smaller layers fit in the V100's 6 MB L2 (ViT QK is 768 x 768 fp32 = 2.4 MB), and the dense kernel reads B stride-1 across a warp. It sustained 1,663–1,946 GFLOPS across all 54 real runs.
- **Latency-bound sparse access:** indirect CSR lookups hold warp-row to 1.9–12.4 GFLOPS at 90% sparsity, under 0.1% of the 14.1 TFLOPS FP32 peak. Per the report, that is only 0.11–0.91% of the 900 GB/s peak bandwidth.
- **Warp divergence on skewed rows:** one warp per row stalls on the longest rows. Per the report, warp-row fell from 36.96 GFLOPS on uniform to 1.25 GFLOPS on power-law 1024 x 1024 matrices at the same 70% sparsity (30x).
- **cuSPARSE fixed overhead:** its three synchronous phases (work estimation, compute, copy) cost about 20 ms per call. It never ran below 19.17 ms in the crossover sweep, even at 99.9% sparsity where warp-row took about 1 ms.

## Figures

**Crossover analysis.** Synthetic N x N matrices at 90%, 95%, 99% and 99.9% sparsity, showing where each kernel wins.

![Crossover analysis](gpu/plots/fig5_crossover_analysis.png)

**Speedup heatmap.** cuSPARSE runtime divided by warp-row runtime, per real layer type and sparsity.

![Speedup heatmap](gpu/plots/fig3_heatmap_speedup.png)

Cells marked OVF are the 15 cuSPARSE runs that failed with explicit out-of-memory or INSUFFICIENT_RESOURCES errors (see Correctness); the label comes from the original plotting script.

**Throughput vs sparsity.** GFLOPS per kernel, averaged across sampled layers.

![GFLOPS vs sparsity](gpu/plots/fig2_gflops_vs_sparsity.png)

**Energy efficiency.** GFLOPS/W per kernel on real pruned layers.

![Energy efficiency](gpu/plots/fig4_energy_efficiency.png)

**Perplexity degradation.** Wanda pruning on the WikiText-2 test split (TinyLlama, GPT-2).

![Perplexity degradation](gpu/plots/fig6_perplexity_degradation.png)

## Results: 90% sparsity, real layers

Kernel time in ms, mean of 3 sampled layers (for example ViT layers 0, 5 and 11). Source: `gpu/real_data_timing.csv` and `gpu_reduction/balanced_results.csv`.

| Layer | cuSPARSE | Warp-row | Balanced[^1] | Dense |
|---|---:|---:|---:|---:|
| ViT QK | 22.4 | 2.62 | 0.77 | 0.52 |
| ViT MLP | 35.6 | 28.3 | 9.92 | 8.09 |
| GPT-2 Attn | 24.8 | 2.27 | 2.05 | 1.40 |
| GPT-2 MLP | 38.3 | 37.5 | 9.26 | 8.09 |
| TinyLlama QO | 41.2 | 24.3 | 16.64 | 9.16 |
| TinyLlama DG | 82.2 | 121.8 | 39.55 | 26.06 |

[^1]: Balanced = kernel-only time; excludes CPU-side product generation and sort.

**Correctness and cuSPARSE failures.** 15 of 162 cuSPARSE runs failed on the largest intermediate-product cases with explicit errors: 7 CUDA out-of-memory errors when allocating the compute buffer (`gpu_baseline.cu:106`) and 8 `CUSPARSE_STATUS_INSUFFICIENT_RESOURCES` errors in work estimation (`gpu_baseline.cu:89`). The custom kernels (warp-row, dense, balanced) completed every configuration they were run on.

## Kernels

| Kernel | Approach | File |
|---|---|---|
| cuSPARSE baseline | `cusparseSpGEMM` (workEstimation, compute, copy), `CUSPARSE_SPGEMM_DEFAULT`; an ALG3 build is selected with `-DUSE_ALG3` | [gpu/gpu_baseline.cu](gpu/gpu_baseline.cu) |
| Warp-per-row | One warp per output row with a per-warp dense scratch buffer and `atomicAdd`; pass 1 counts nnz per row, a CUB prefix sum builds the row pointers, pass 2 writes the CSR output | [gpu/warp_row_kernel.cu](gpu/warp_row_kernel.cu) |
| Dense | Expands both CSR inputs to dense on the GPU, then runs a non-tiled GEMM (16x16 thread blocks, no shared-memory tiling) over every element, zeros included | [gpu/dense_kernel.cu](gpu/dense_kernel.cu) |
| Balanced segmented reduction | Partial products generated and sorted by output key on the CPU; the GPU marks segment starts, reduces within blocks in shared memory, then does a final segmented reduction | [gpu_reduction/balanced_kernel.cu](gpu_reduction/balanced_kernel.cu) |

All GPU kernels read and write CSR `.npz` files through [gpu/csr_io.cpp](gpu/csr_io.cpp).

Naming note: the warp-row kernel appears as `naive` in `gpu/master_job.out` and as `warp_row` in the code and CSVs; it is the same kernel and the same run.

## How the kernels work

**cuSPARSE SpGEMM pipeline**

![cuSPARSE diagram](gpu/plots/fig_cusparse_diagram.png)

**Warp-per-row kernel**

![Warp-row diagram](gpu/plots/fig_warp_row_diagram.png)

**Non-tiled dense GEMM**

![Dense GEMM diagram](gpu/plots/fig_dense_gemm_diagram.png)

Standalone HTML versions of these diagrams are in [gpu/plots/](gpu/plots/).

## FPGA: SIGMA-style dataflow vs systolic array

[FPGA/](FPGA/) contains a cycle-level Python simulator of the SIGMA sparse accelerator (Qin et al., HPCA 2020) and a weight-stationary systolic baseline configured with the same 16,384-PE budget (128x128, 256x64 and 512x32 arrays). Speedups are ratios of cycle counts from this cycle-level simulator, not hardware measurements. For example, on the 5-layer MLP sweep (`FPGA/mlp_balanced_no_contention.csv`, activation sparsity 0.5), SIGMA's mean speedup over the 128x128 systolic array rises from 0.80x at 0% weight sparsity to 23.6x at 90%. The simulator also covers scheduling-policy ablations (`contiguous_n` vs `balanced_k_density`) and contention sensitivity.

Separately, a scoped proxy RTL datapath ([FPGA/rtl_proxy/](FPGA/rtl_proxy/): PE array, reduction tree, memory buffers and a distribution stub; not a full accelerator) was synthesized in Quartus for Cyclone IV E with a 100 MHz constraint. The kept timing report (`output_files/sigma_proxy_top.sta.rpt`) shows a slow-corner (85 C) Fmax of 136.26 MHz and +2.661 ns setup slack for that proxy datapath. There is also a Vivado flow in [FPGA/vivado/](FPGA/vivado/).

Details: [FPGA/readme.md](FPGA/readme.md) and [FPGA/FPGA_RESULTS.md](FPGA/FPGA_RESULTS.md).

## Setup

- **GPU:** Tesla V100-PCIE-32GB on USC CARC.
- **Toolchain:** CUDA 12.9.1 with cuSPARSE 12.5.10 (reported as `12510`) for `gpu/`; CUDA 12.4.0 for the balanced kernel. GCC 14.3.0, Python 3.14.2.
- **Build flags:** `nvcc -O3 -std=c++17 -arch=sm_70 -lineinfo`.
- **Timing:** each kernel timed once (single CUDA-event pair) after one session-level warm-up run. Host-device transfers are excluded.
- **Correctness:** checked against a CPU `torch.mm` reference, abs tol 2e-4.
- **Power:** `nvidia-smi` sampled every 10 ms.

## Reproduce

[gpu/master_job.sl](gpu/master_job.sl) is the GPU pipeline entry point (`sbatch master_job.sl` from `gpu/`). It runs five phases:

1. **Build:** `make clean`, `make all CUDA_ARCH=${CUDA_ARCH}`, `make gpu_baseline_alg3 CUDA_ARCH=${CUDA_ARCH}`, then `./env_check`.
2. **Synthetic crossover sweep:** generates random N x N CSR matrices (N = 1024 to 6144, step 512) at 90%, 95%, 99% and 99.9% sparsity, and runs `./warp_row_kernel`, `./gpu_baseline` and `./dense_kernel` on each.
3. **Model extraction and Wanda pruning:** for example
   ```bash
   python3 ../preprocessing/src/main_extract_sparse.py \
       --model tinyllama --dataset wikitext2 --pruning wanda \
       --output_dir data/real --num_calib_batches 4 --batch_size 4 \
       --eval --num_eval_batches 32 --eval_output_dir results
   ```
   ViT runs with `--model vit --dataset cifar100` and no perplexity eval; GPT-2 runs like TinyLlama.
4. **Real-data runs:**
   ```bash
   python3 run_real_data.py --prepare --kernel cusparse warp_row dense
   bash results/run_real_tests.sh
   python3 run_real_data.py --check --kernel cusparse warp_row dense
   ```
5. **Power:** `bash measure_power.sh`.

[gpu_reduction/run_person4_all.sl](gpu_reduction/run_person4_all.sl) is the balanced-kernel test job. Plots are regenerated from the CSVs with `python3 make_plots.py` in `gpu/`.

Binaries and matrices were generated per job on USC CARC and are not committed. Input matrices are produced by [preprocessing/](preprocessing/) (see [preprocessing/README.md](preprocessing/README.md)).

## Limitations

- Small matrices amplify cache effects: smaller layers such as ViT QK (768 x 768 fp32, 2.4 MB) fit entirely in the V100's 6 MB L2, which favours the dense kernel. The result may not hold for much larger matrices.
- The dense kernel is deliberately non-tiled.
- Balanced kernel times exclude its CPU-side product generation and sort.
- Unstructured sparsity only; 2:4 structured sparsity with cuSPARSELt is future work.
- Each configuration was timed once (no repeated trials), so results carry run-to-run variance that isn't quantified.

## Data files

| File | Contents | Columns |
|---|---|---|
| `gpu/real_data_timing.csv` | Kernel time per real layer pair and kernel (162 rows); source for figs 1–3 | `label` (model_layer-type_layer_sparsity), `matrix_a`, `matrix_b`, `kernel`, `kernel_ms`, `gflops` |
| `gpu/real_data_results.csv` | Correctness check of each run against `torch.mm` | `label`, `matrix_a`, `matrix_b`, `kernel`, `status` (PASS / MISSING), `max_err`, `nnz_A`, `nnz_B`, `nnz_C` |
| `gpu/crossover_results.csv` | Synthetic N x N sweep; source for fig 5 | `sparsity_pct`, `density`, `N`, `cusparse_ms`, `warp_row_ms`, `dense_ms`, `winner`, `cusparse_status` |
| `gpu/power_efficiency.csv` | Power and energy efficiency on real layers; source for fig 4 | `kernel`, `label`, `matrix_a`, `matrix_b`, `sparsity`, `kernel_ms`, `gflops`, `avg_power_W`, `gflops_per_W` |
| `gpu/pruned_eval.csv` | WikiText-2 perplexity before and after Wanda pruning; source for fig 6 | `model`, `pruning`, `sparsity`, `baseline_ppl`, `pruned_ppl`, `delta_ppl_pct` |
| `gpu_reduction/balanced_results.csv` | Balanced kernel on real layer pairs | Input and output paths, matrix shapes and nnz, `NUM_PRODUCTS`, `NUM_PARTIALS`, per-stage times (`MARK1_MS`, `SHARED_REDUCE_MS`, `MARK2_MS`, `FINAL_REDUCE_MS`), `KERNEL_ONLY_MS`, `TOTAL_MS` (includes CPU work), GFLOPS and products/s |
| `gpu_reduction/consolidated_balanced_logs.csv` | Balanced kernel on the synthetic crossover matrices | `name`, `N`, `sparsity`, `status`, `NUM_PRODUCTS`, `NUM_PARTIALS`, per-stage times, `KERNEL_ONLY_MS`, `KERNEL_ONLY_SEC` |
| `gpu_reduction/results/` | Balanced kernel synthetic tests (T0–T2): `person4_results.csv` plus per-test `_check.txt` (error vs reference) and `_time.txt` (wall time) | `test`, `status`, `max_abs_err`, `mean_abs_err`, `balanced_time_sec`, `notes` |
| `gpu/master_job.out`, `gpu/master_job.err` | Full SLURM log of the GPU run that produced the CSVs above | n/a |

`gpu/report.md` is the GPU-side write-up.

## Team and contributions

- **Krish Modi:** all GPU work in `gpu/` (cuSPARSE baseline, warp-per-row and dense kernels, CSR I/O, build, benchmark orchestration and SLURM pipeline). Ran all GPU experiments on USC CARC and produced the results, plots and kernel diagrams.
- **Jeena Mahajan:** balanced segmented-reduction kernel (`gpu_reduction/`); also contributed to the FPGA work.
- **Anusha Madapura:** preprocessing pipeline (Wanda pruning, weight extraction, CSR export).
- **Anchal Srivastava and Varun Manjunath:** FPGA side (SIGMA-inspired simulator, RTL proxy, Vivado/Quartus implementation).

Mirrored from the original team repository with full commit history.

## References

- F. G. Gustavson, "Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted Transposition," ACM TOMS, 1978.
- M. Sun, Z. Liu, A. Bair, J. Z. Kolter, "A Simple and Effective Pruning Approach for Large Language Models" (Wanda), ICLR 2024.
- E. Qin et al., "SIGMA: A Sparse and Irregular GEMM Accelerator with Flexible Interconnects for DNN Training," HPCA 2020.
- A. Buluç, J. R. Gilbert, "Parallel Sparse Matrix-Matrix Multiplication and Indexing: Implementation and Experiments," SIAM J. Sci. Comput., 2012.
- S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," CACM, 2009.
- NVIDIA, cuSPARSE Library Documentation, https://docs.nvidia.com/cuda/cusparse/
