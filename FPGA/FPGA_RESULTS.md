# FPGA Results Summary

## Scope

This report summarizes the FPGA-side SIGMA-inspired simulator experiments:

- Scheduling policy ablation (`contiguous_n` vs `balanced_k_density`)
- Contention sensitivity (`contention_coeff` sweep)
- PE scaling sweep
- Model-shaped experiments (ViT-B, GPT2-S, TinyLlama proxies)

## Reproducibility

Run from project root:

```bash
python tests.py
python run_fpga_experiments.py
python plot_results.py
```

Outputs:

- CSVs: `results/*.csv`
- Plots: `results/plots/*.png`

## Configuration Snapshot

- SIGMA default geometry: `128 x 128 = 16384` PEs
- Input bandwidth: `128` words/cycle
- Activation sparsity (MLP sweeps): `0.5`
- Weight sparsity sweeps: `0.0, 0.3, 0.5, 0.7, 0.8, 0.9`
- Model-shaped sweeps: `0.5, 0.7, 0.9`

## Key Findings

1. **Scheduler impact**: `balanced_k_density` improves sparse-regime speedup compared to `contiguous_n`.
2. **Contention impact**: increasing contention coefficient degrades speedup monotonically while preserving trend.
3. **Sparsity crossover**: SIGMA is less competitive at low sparsity and increasingly advantageous at high sparsity.
4. **PE scaling**: throughput proxy (useful MAC/cycle) improves with PE count, with diminishing returns.

## Proposal Alignment

This satisfies the FPGA Dataflow + Scheduling work split by showing:

- dynamic work assignment policy,
- load-balance metric (`sigma_pe_imbalance`),
- scheduling efficiency metric (`sigma_sched_eff`),
- contention-aware routing/bandwidth effects.

Remaining items for full proposal closure:

- calibration with real FPGA power/timing reports,
- real checkpoint-driven sparsity extraction (instead of shape-driven proxies),
- optional RTL prototype validation.
