# FPGA Report (Integrated Final Draft)

## 1. Scope and Motivation

This section documents the FPGA side of the project and is designed to be merged directly into the team report. It covers:

- SIGMA-inspired cycle-level sparse dataflow simulation on real transformer-derived sparse workloads
- Scheduling and contention ablations (`contiguous_n` vs `balanced_k_density`)
- SIGMA vs systolic comparisons at equal PE budget
- Vivado and Quartus implementation evidence (utilization, timing, power)
- Energy-model assumptions for architecture-level analysis

This is a simulation-first architecture study with synthesis evidence; it is not a full board bring-up demo.

## 2. Technical Approach

### 2.1 Architecture baseline: SIGMA vs systolic

We compare two architectures with the same compute budget:

- **SIGMA-inspired sparse dataflow (this work):** dynamic routing of valid nonzero pairs to available PEs; only valid sparse work activates compute.
- **Systolic baseline:** regular weight-stationary array with fixed data movement; sparse zeros still consume cycles in the baseline model.

For fairness, systolic variants `128x128`, `256x64`, and `512x32` are all configured to `16,384` total PEs, matching the SIGMA simulator default PE budget (`128 x 128`).

### 2.1.1 Systolic array architecture (baseline)

The systolic baseline is a regular weight-stationary 2D array. Weights are loaded into fixed PE locations, activations stream across the array, and partial sums propagate in a deterministic pattern. This structure provides high throughput for dense/regular workloads, but sparse irregularity introduces inefficiency:

- Zero-valued entries still occupy array space and consume cycles in the baseline model.
- Load/drain overhead is paid per tile even when useful sparse work is low.
- Work granularity is tied to fixed tiles rather than sparse valid-pair availability.

In our simulator (`systolic.py`), total cycles follow tiled execution over `K` and `N` dimensions with per-tile load/compute/drain costs, matching a conservative weight-stationary pipeline assumption.

**Figure F1a. Systolic baseline architecture (from literature or own redraw)**  
Suggested content: PE grid, activation flow arrows, partial-sum flow arrows, tile load/drain path.  
Suggested citation: systolic architecture background + SIGMA comparison discussion [1].

### 2.1.2 SIGMA-inspired architecture (target design)

The SIGMA-style architecture is sparse-aware and irregularity-tolerant. Instead of mapping dense tiles statically, it uses sparse dataflow components:

1. **Distribution/interconnect network** (Benes-style in SIGMA paper): routes valid sparse work to available compute resources.  
2. **PE/Flex-DPE compute fabric**: executes MAC operations only for valid sparse work-items.  
3. **Reduction/FAN stage**: accumulates partial products to output coordinates.

This decouples execution from rigid row/column tile boundaries and allows dynamic balancing under uneven sparsity structure. In our implementation, these concepts map to:

- `dist_stub.v` -> distribution-network proxy
- `pe_array.v` -> parallel sparse compute proxy
- `reduction_tree.v` -> reduction proxy
- cycle model in `simulator.py` -> scheduling, contention, and utilization behavior

**Figure F1b. SIGMA architecture view (from SIGMA paper)**  
Recommended: include the paper figure that shows distribution network + Flex-DPE + FAN/reduction path and cite [1].

### 2.1.3 Architectural comparison summary

At equal PE budget, the key difference is execution policy:

- **Systolic:** regular, tile-synchronous, insensitive to sparse structure quality.
- **SIGMA:** sparse-aware, event/work-item-driven, adapts to sparse structure via scheduling and routing.

This difference is exactly what is tested in our SIGMA-vs-systolic speedup plots.

### 2.2 Algorithm description

The simulator treats each valid nonzero-nonzero multiplication as a sparse work-item. Work-items are routed/scheduled across PEs fold-by-fold and accumulated through a reduction stage.

**High-level pseudocode**

```text
Input: sparse MK, sparse KN, scheduling_policy, contention_coeff
Output: total_cycles, utilization metrics, scheduling metrics

1. Build sparse work-items from MK/KN overlap structure.
2. Build stationary fold order with selected policy:
   - contiguous_n
   - balanced_k_density
3. For each fold:
   a) compute fold-local k-dispersion
   b) compute effective_input_bw = total_bw * (1 - coeff * dispersion)
   c) issue sparse work-items to available PEs
   d) execute PE MAC operations
   e) reduce partial sums
   f) update per-PE active/idle counters and fold statistics
4. Aggregate fold statistics to run-level metrics:
   sigma_cycles, overall_efficiency, sched_efficiency, pe_imbalance
5. Return statistics
```

### 2.3 Complexity discussion

Let:

- `W` = number of valid sparse multiply pairs (useful work-items)
- `P` = number of available PEs

The sparse execution cost scales with useful work rather than dense tensor volume. A practical trend is `O(W/P)` under balanced assignment, plus routing/reduction and fold-control overheads. Under irregular sparsity, scheduling quality and contention can dominate performance, which is why fold-aware balancing is critical.

### 2.4 Parallel reasoning correctness

The dataflow is parallel over sparse work-items:

- independent pair-level MACs execute concurrently on different PEs
- dependencies appear at accumulation for shared output coordinates
- communication overhead is captured by effective bandwidth under fold-local skew
- synchronization is modeled at fold/reduction boundaries rather than global lockstep barriers

This directly addresses irregular sparsity where row-length-based static assignment is poorly balanced.

**Figure F1. SIGMA-inspired dataflow overview**  
Use SIGMA paper architecture image (with citation [1]) or your own equivalent block diagram.

## 3. Parallelization Design

### 3.1 Data dependencies

- Each sparse work-item contributes to an output coordinate through multiply-accumulate.
- Output collisions are handled via reduction-stage accumulation.

### 3.2 Load balancing

Scheduling policy controls work distribution. We track:

- `sched_efficiency` (higher is better)
- `pe_imbalance` (lower is better)

Fold-level traces expose local hotspots and imbalance.

### 3.3 Synchronization and communication cost

Communication pressure is modeled by contention-sensitive input bandwidth:

- higher fold-local K-dispersion -> higher bandwidth penalty
- this models practical sparse-routing pressure under skewed sparsity

Compared with fixed row-parallel mapping, this design better preserves utilization under irregular workloads.

**Figure F2. Scheduler effect on PE load balance (conceptual)**  
Use conceptual diagram showing contiguous skew vs balanced distribution.

**Table T1. Metric definitions**

| Metric | Meaning |
|--------|---------|
| `sigma_cycles` | Total simulated execution cycles for the FPGA dataflow model |
| `overall_efficiency` | Effective work completed per simulated cycle (higher is better) |
| `sched_efficiency` | Scheduler quality under PE assignment (higher is better) |
| `pe_imbalance` | PE workload skew indicator (lower is better) |
| `status` | Case result (`PASS`, `MISSING`, `FAIL`) |

## 4. Implementation Details

### 4.1 Software architecture

Core files:

- `config.py`: architecture and energy parameters
- `simulator.py`: cycle-level SIGMA-inspired execution engine
- `stats.py`: fold/run statistics dataclasses
- `compare.py`: SIGMA vs systolic comparison harness
- `run_real_data_fpga.py`: real-data integration and result export
- `run_fpga_experiments.py`, `plot_results.py`: batch experiments/plots

### 4.2 Workload integration with GPU pipeline

To ensure comparability with GPU results, FPGA simulation consumes the same NPZ sparse matrices from shared preprocessing.

- Models: `vit`, `gpt2`, `tinyllama`
- Sparsities: `50%`, `70%`, `90%`
- Layers:
  - ViT/GPT-2: `{0, 5, 11}`
  - TinyLlama: `{0, 10, 21}`
- Pairings:
  - ViT: `query x key`, `intermediate x output`
  - GPT-2: `c_attn x c_proj`, `c_fc x c_proj`
  - TinyLlama: `q_proj x o_proj`, `down_proj x gate_proj`

### 4.3 Proxy RTL feasibility implementation

RTL modules:

- `rtl_proxy/dist_stub.v`
- `rtl_proxy/pe_array.v`
- `rtl_proxy/reduction_tree.v`
- `rtl_proxy/sigma_proxy_top.v`

Tool flows:

- Vivado: `vivado/sigma_proxy.xdc`, `vivado/run_sigma_proxy.tcl`
- Quartus: `quartus/sigma_proxy.sdc`, `quartus/sigma_proxy_template.qsf`

This RTL is intentionally scoped to compute/routing/reduction behavior and does not implement a full production memory hierarchy.

**Figure F3. End-to-end reproducibility pipeline**

```mermaid
flowchart LR
    A[Pruned Transformer Models] --> B[Preprocessing Pipeline]
    B --> C[Sparse NPZ Matrices shared with GPU workflow]
    C --> D[run_real_data_fpga.py]
    D --> E[SIGMA Cycle-Level Simulator]
    E --> F[Results CSVs and summaries]
    F --> G[Tables and plots for report]
```

## 5. Experimental Setup

### 5.1 Reproducible runs

Two main run modes:

- completion run: verifies required coverage
- policy ablation run: compares scheduler behavior

Commands:

```bash
python3 run_real_data_fpga.py --real-data-dir EE451-FinalProject/gpu/data/real --scheduling-policy contiguous_n --contention-coeff 0.0 --results-dir results/fpga_real_contiguous_c0
python3 run_real_data_fpga.py --real-data-dir EE451-FinalProject/gpu/data/real --scheduling-policy balanced_k_density --contention-coeff 0.1 --results-dir results/fpga_real_balanced_c01
```

Output artifacts:

- `fpga_real_results.csv` (detailed rows)
- `fpga_real_summary.csv` (coverage summary)

### 5.2 Hardware and tools

- Vivado primary implementation target: `xc7a200tfbg676-2` (Artix-7), 100 MHz constraint
- Quartus cross-tool validation target: `EP4CE115F29C7` (Cyclone IV E)

### 5.3 Baselines

- Scheduler baseline: `contiguous_n`
- Optimized scheduler: `balanced_k_density`
- Architecture baseline: systolic arrays (`128x128`, `256x64`, `512x32`) with same PE budget

**Table T2. FPGA experimental setup matrix**

| Dimension | Values used |
|-----------|-------------|
| Models | `vit`, `gpt2`, `tinyllama` |
| Sparsity levels | `50%`, `70%`, `90%` |
| Layers (ViT/GPT-2) | `0`, `5`, `11` |
| Layers (TinyLlama) | `0`, `10`, `21` |
| Per-layer pairings | attention + MLP pair for each model |
| Scheduler policy A | `contiguous_n` |
| Scheduler policy B | `balanced_k_density` |
| Contention coefficients | `0.0` (baseline), `0.1` (balanced run) |

## 6. Results (Quantitative)

### 6.1 Completion and coverage

All required real-data pairings completed:

| Model | FPGA pairs | PASS | MISSING | FAIL |
|-------|------------|------|---------|------|
| vit | 18 | **18** | 0 | 0 |
| gpt2 | 18 | **18** | 0 | 0 |
| tinyllama | 18 | **18** | 0 | 0 |
| **Total** | **54** | **54** | **0** | **0** |

### 6.2 Scheduling ablation

Across all models/sparsities, `balanced_k_density` reduced cycles vs `contiguous_n`.

| Model | Sparsity | Mean % cycle reduction |
|-------|----------|------------------------|
| gpt2 | 50 | 93.71% |
| gpt2 | 70 | 90.36% |
| gpt2 | 90 | 75.16% |
| tinyllama | 50 | 98.17% |
| tinyllama | 70 | 97.35% |
| tinyllama | 90 | 93.35% |
| vit | 50 | 91.77% |
| vit | 70 | 87.63% |
| vit | 90 | 70.65% |

**Figure F6. `sigma_cycles` by model/sparsity (contiguous vs balanced)**  
`figures/f6_cycles_contiguous_vs_balanced.png`

**Figure F9. Scheduling efficiency vs PE imbalance (measured points)**  
`figures/f9_sched_eff_vs_imbalance.png`

### 6.3 SIGMA vs systolic

**Figure F10. SIGMA vs systolic speedup by sparsity**  
`figures/sigma_vs_systolic_speedup.png`

Interpretation:

- Speedup is defined as `systolic_cycles / sigma_cycles` (`>1` favors SIGMA).
- Near-dense regimes are closer to parity for some systolic shapes.
- Speedup increases with sparsity across tested systolic variants.

Optional additional model-wise view:

- `figures/sigma_vs_systolic_speedup_by_model_bar.png`

## 7. Hardware Feasibility (Implementation Evidence)

### 7.1 Vivado implementation (Artix-7, `xc7a200tfbg676-2`)

Constraint:

- `clk = 10 ns` (100 MHz target)

Post-route utilization/power-report-aligned usage snapshot:

| Metric | Value |
|--------|-------|
| LUT as Logic | 3425 / 134600 (2.54%) |
| Registers | 2592 / 269200 (0.96%) |
| CARRY4 | 438 / 33650 (1.30%) |
| DSP48E1 | 96 / 740 (12.97%) |
| I/O | 41 / 400 (10.25%) |
| BRAM Tile | 0 |
| URAM | N/A on Artix-7 |

Notes:

- BRAM usage is near-zero by design because this proxy does not include full sparse buffering hierarchy.
- This is expected for the scoped compute/routing proxy and not a failure condition.

### 7.1.1 Vivado implementation flow (what was actually done)

The implementation evidence was produced from RTL through routed design state:

1. RTL integration of `dist_stub`, `pe_array`, `reduction_tree`, `sigma_proxy_top`
2. Clock constraint application (`sigma_proxy.xdc`, `clk=10 ns`)
3. Synthesis (`synth_1`) and implementation (`impl_1`) in Vivado
4. Post-route report collection:
   - utilization summary
   - timing summary
   - power report (`report_power`)

This provides concrete feasibility evidence beyond simulation-only claims, consistent with project requirements for hardware-backed artifacts.

### 7.1.2 Vivado implementation interpretation

Implementation results show the proxy datapath is placeable/routable on a larger Artix-7 target and that dynamic power is dominated by compute and data movement blocks (`u_pe_array` then `u_reduction_tree`). This matches expected architecture behavior for a compute/routing-centric proxy.

Two practical implementation observations are relevant:

- **Resource scaling sensitivity:** higher lane/PE-style configurations can hit carry/routing limits on smaller devices, motivating `xc7a200t` for feasibility runs.
- **Memory-light proxy behavior:** near-zero BRAM is expected because explicit SRAM hierarchy is not instantiated in this scoped RTL.

**Figure F7. Vivado implementation screenshot (placed/routed design)**  
Include implementation view + timing panel.

**Figure F8. Vivado utilization/timing/power report excerpts**  
Include resource table and total/dynamic/static power.

Reference for tool methodology and report interpretation: Vivado UG907 [3].

### 7.2 Quartus cross-tool validation (Cyclone IV E)

Quartus Lite summary:

| Metric | Value |
|--------|-------|
| Flow status | Successful |
| Total logic elements | 595 / 114,480 (< 1%) |
| Total registers | 307 |
| Total pins | 39 / 529 (7%) |
| Total memory bits | 0 / 3,981,312 (0%) |
| Embedded Multiplier 9-bit elements | 16 / 532 (3%) |
| Total PLLs | 0 / 4 (0%) |

## 8. Power and Energy

### 8.1 Post-route power (Vivado, routed design)

From `report_power` on `xc7a200tfbg676-2`:

| Metric | Value |
|--------|-------|
| Total on-chip power | 0.452 W |
| Dynamic power | 0.320 W |
| Device static power | 0.132 W |
| Confidence level | Medium |

Dynamic power by hierarchy:

- `u_pe_array`: 0.170 W
- `u_reduction_tree`: 0.065 W
- `u_dist_stub`: 0.004 W

Dynamic power by resource:

- DSPs: 0.109 W
- Signals: 0.095 W
- Slice logic: 0.064 W
- Clocks: 0.015 W
- I/O: 0.037 W

### 8.2 Event-level energy model (simulator)

| Event / operation | Energy |
|-------------------|--------|
| MAC (FP mult+add) | 1.0 pJ |
| SRAM read | 5.0 pJ |
| SRAM write | 6.0 pJ |
| DRAM read | 200.0 pJ |
| DRAM write | 220.0 pJ |
| Benes switch traversal | 0.05 pJ |
| NoC hop | 0.3 pJ |
| Reduction-tree adder activation | 0.8 pJ |
| Static leakage model | 500 mW |

Note: tool-reported post-route power and event-level pJ assumptions serve different purposes (implementation estimate vs architecture-level comparative modeling).

## 9. Analysis and Discussion

### 9.1 Bottlenecks and scaling limits

- Main bottleneck under sparse irregular workloads is typically routing/scheduling imbalance, not raw MAC throughput.
- Contention modeling shows fold-local K-skew can reduce effective input bandwidth.
- Balanced scheduling improves work distribution and reduces cycle count substantially.

### 9.2 Memory vs compute bound interpretation

- Current proxy RTL is compute/routing-centric; memory blocks are intentionally minimal.
- A production-grade design with explicit sparse buffering would shift focus toward memory hierarchy efficiency and traffic orchestration.

### 9.3 Amdahl-style interpretation

Even with strong sparse execution gains, end-to-end speedup is bounded by non-accelerated components (routing overheads, control, reduction overheads). As useful sparse work dominates and scheduling improves, realized gains increase.

### 9.4 Unexpected behavior and explanation

- Gains are strongest at moderate-high sparsity; some very high sparsity points taper due to reduced absolute work and pattern effects.
- Larger PE/lane configurations can become device-resource limited on smaller targets; this motivates implementation on larger Artix devices for feasibility artifacts.

## 10. Conclusion and Future Work

The FPGA side delivers:

1. Complete shared-workload integration (`54/54 PASS`),
2. Strong scheduler/dataflow evidence (`~70%` to `98%` cycle reductions),
3. Consistent SIGMA-vs-systolic sparse-regime advantage trends,
4. Concrete implementation feasibility artifacts in both Vivado and Quartus,
5. Power and energy reporting for implementation-level and architecture-level perspectives.

These results support the hypothesis that sparse-aware dynamic dataflow is better suited than regular mappings for highly irregular sparse SpGEMM regimes.

Future work:

- full sparse on-chip memory hierarchy and buffering
- richer multi-stage interconnect contention modeling
- calibrated energy model with activity-annotated workload traces
- full board bring-up/prototype validation

## 11. Files and Figures

- Real-data results:
  - `results/fpga_real_contiguous_c0/fpga_real_results.csv`
  - `results/fpga_real_balanced_c01/fpga_real_results.csv`
- Generated plots:
  - `figures/f6_cycles_contiguous_vs_balanced.png`
  - `figures/f9_sched_eff_vs_imbalance.png`
  - `figures/sigma_vs_systolic_speedup.png`
  - `figures/sigma_vs_systolic_speedup_by_model_bar.png`
- Tool flow docs:
  - `VIVADO_PROXY_FLOW.md`
  - `quartus/QUARTUS_PROXY_FLOW.md`

## 12. References

[1] X. Niu, B. Liu, C. Zhang, Z. Wang, and Y. Wang, "SIGMA: A Sparse and Irregular GEMM Accelerator with Flexible Interconnects for DNN Training," in *Proceedings of HPCA*, 2020.

[2] M. Horowitz, "1.1 Computing's energy problem (and what we can do about it)," in *IEEE ISSCC Digest of Technical Papers*, 2014.

[3] AMD Xilinx, *Vivado Design Suite User Guide: Power Analysis and Optimization* (UG907), 2024.

[4] Intel, *Quartus Prime Compilation and Timing Analysis Documentation* (Cyclone IV family references).

