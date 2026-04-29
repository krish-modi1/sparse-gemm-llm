
---

## 1. What this project is

A cycle-accurate Python simulator for the SIGMA accelerator (Qin et al., HPCA 2020), plus a side-by-side weight-stationary systolic-array baseline. Given a dense pair of matrices MK (M×K) and KN (K×N), it reports:

- SIGMA cycle count, broken into loading / streaming / add phases
- Systolic cycle count for any configurable `rows × cols` shape
- Stationary utilization, compute efficiency, overall efficiency (Table II of the paper)
- Placeholder energy numbers

The simulator implements the weight-stationary (N-sta, M-str) dataflow only. The useful-stationary-nonzero filter (stationary' bitmap, Fig. 5 of the paper) is implemented. Folding across multiple Flex-DPU allocations is handled when `nnz(KN) > total_PEs`.

### Files and what they do

| File | Purpose |
|---|---|
| `config.py` | `SigmaConfig` dataclass — all tunable hardware params + nested `EnergyModel` with per-event pJ placeholders |
| `simulator.py` | `SigmaSimulator.run_gemm(MK, KN)` → `GemmStats` |
| `systolic.py` | `SystolicSimulator` — honest weight-stationary systolic baseline, no sparsity support |
| `stats.py` | `GemmStats` / `FoldStats` result containers, matching Table II metrics |
| `compare.py` | `compare_gemm()`, `write_csv()`, `print_table()`, `build_default_systolic_sims()` |
| `demo_mlp.py` | 5-layer MLP sparsity sweep → `mlp_sparsity_sweep.csv` |
| `demo_models.py` | Proposal-model shape sweeps (ViT-B / GPT2-S / TinyLlama style GEMMs) |
| `run_fpga_experiments.py` | One-command generator for scheduler/contention/PE/model CSV artifacts |
| `plot_results.py` | Generates presentation plots from `results/*.csv` |
| `FPGA_RESULTS.md` | Report template for FPGA findings and reproducibility |
| `tests.py` | 8 hand-computed unit tests. Run this after any change. |

### Sanity check before touching anything

```bash
python tests.py     # should print 8 PASS lines
python demo_mlp.py  # should write mlp_sparsity_sweep.csv and print a table
python run_fpga_experiments.py  # writes all CSV artifacts into ./results
python plot_results.py          # writes figures into ./results/plots
```

Quick scheduler/contension experiment (added):
- In `config.py`, tune:
  - `scheduling_policy`: `contiguous_n` or `balanced_k_density`
  - `contention_coeff`: `0.0` (off) to `1.0` (strong penalty)
  - `min_contention_bw_ratio`: floor on effective BW under contention
- Re-run `python demo_mlp.py` and compare new CSV columns:
  - `sigma_sched_eff`, `sigma_pe_imbalance`, `sigma_sched_policy`

---

## 2. What you are picking up

Two tracks. Do them roughly in parallel — track 1 gates the energy numbers, track 2 gates the "real workload" story.

### Track 1 — FPGA energy calibration (replaces energy placeholders)

**Current state:** all energy numbers in `config.py` → `EnergyModel` are made-up defaults. They produce numbers in plausible ranges but are not calibrated against anything real. Treating them as truth would be wrong.

**Goal:** synthesize the SIGMA RTL on FPGA, measure power per component at the FPGA clock rate, convert to energy-per-event, and paste those numbers into `EnergyModel`.

### Track 2 — Real model benchmarks (replaces the 5-layer MLP)

**Current state:** `demo_mlp.py` runs an arbitrary 5-layer fully-connected network at batch=64 with synthetic random sparsity. It's a placeholder that demonstrates the sweep mechanics — it is not a real model.

**Goal:** run the simulator on the actual GEMMs from real models (ViT-S, ViT-B, VGG-16, and whatever else is on the list). Replace the MLP spec with real layer dimensions and, ideally, real weight sparsity from pruned checkpoints.

---

## 3. Track 1 — FPGA Flow and Energy Calibration

### 3.1 RTL source

The Verilog is at <https://github.com/georgia-tech-synergy-lab/SIGMA>, directory `vmod/`. The repo includes a `SIGMA RTL.pptx` walkthrough that documents module boundaries — read it first, it explains what each `.v` file corresponds to. Note the repo README says "Under construction," so expect to do some integration work (testbenches, top-level glue, parameter wiring).

Components you will synthesize (names may differ slightly from the paper's terminology — match against the pptx):

- **Benes distribution network** (`benes.v` and related switch modules)
- **FAN — Forwarding Adder Network** (the reduction tree with forwarding links)
- **Multiplier array / PE** (FP32 multiplier — the paper uses BF16 mult + FP32 add per Fig. 8; check what the RTL actually implements)
- **Local buffers** (per-PE stationary buffers, streaming FIFOs)
- **Sparsity controller / SRC-DEST tables** (front-end that generates bitmap metadata and routing bits)
- **Global NoC switches** (inter-Flex-DPE mesh)

The smallest synthesizable unit is a single Flex-DPE of configurable size. Start with a small Flex-DPE (e.g., size 16 or 32) to fit on your FPGA, characterize it, then scale up the per-event numbers assuming the per-event energy is roughly invariant with array size. For the NoC, synthesize a small mesh (e.g., 4 Flex-DPEs) and divide by the number of switches to get per-switch energy.

### 3.2 Vivado flow — step by step

Targeting Vivado. Adjust for your FPGA board; common choices for this kind of work are Xilinx ZCU102, VCU118, or Alveo U250. Pick one you have access to and note the device part number.

1. **Clone the repo.**
   ```bash
   git clone https://github.com/georgia-tech-synergy-lab/SIGMA.git
   cd SIGMA
   ```

2. **Create a Vivado project.**
   - Open Vivado → Create Project → RTL Project
   - Add all `.v` files from `vmod/` as design sources
   - Set the target device
   - If there is a top module issue, you may need to write a small top-level wrapper that instantiates a `flex_dpe` with chosen parameters. The paper's Fig. 5 example uses `N_mult = 4` per Flex-DPE and 2 Flex-DPEs; start with something that small to get through synthesis quickly.

3. **Set the target clock.**
   The simulator currently assumes 500 MHz (paper's 28 nm ASIC target). **FPGAs will not hit 500 MHz for this design.** A realistic FPGA Fmax for a design of this complexity will be much . Run synthesis first, then check the timing report for max achievable Fmax.

   After you know your Fmax:
   - Create a timing constraint file (`constraints.xdc`) with:
     ```tcl
     create_clock -period <period_ns> -name clk [get_ports clk]
     ```
   - `period_ns = 1000 / Fmax_MHz`, e.g., 10 ns for 100 MHz, 5 ns for 200 MHz

4. **Run synthesis.** Flow Navigator → Run Synthesis. If it fails, it's almost certainly missing files or undefined macros — check the RTL pptx for guidance on parameter defines.

5. **Run implementation.** Flow Navigator → Run Implementation. This does place-and-route. **Let it complete all steps through `route_design`.** This is the point where you take the screenshot.

6. **Take the screenshot.**
   After implementation completes:
   - Open the implemented design (Flow Navigator → Open Implemented Design)
   - Take a screenshot of the full Vivado window showing:
     - The implemented device view (the colorful FPGA floorplan with placed logic)
     - The timing summary in the bottom panel (WNS, TNS, WHS — make sure these are all positive = timing is met)
     - The utilization summary (LUTs, FFs, BRAMs, DSPs used)
   - Save as `vivado_implementation.png` in the project directory
   - If you want a cleaner view, also screenshot the "Device" tab alone with the placed logic highlighted

   Separately, export these reports as text files (you will reference numbers from them):
   ```tcl
   report_utilization -file utilization.rpt
   report_timing_summary -file timing_summary.rpt
   report_power -file power.rpt
   ```

7. **Generate the bitstream.** Flow Navigator → Generate Bitstream. You need this to deploy on the physical board.

### 3.3 Power measurement — two options, pick one

**Option A — Vivado Power Report (faster, less accurate, good starting point).**

After implementation, run `report_power` with a switching activity file. Without SAIF, Vivado estimates based on assumed toggle rates (default ~12.5%), which is not what your actual workload does.

To get better numbers: run post-implementation simulation of a representative workload, dump SAIF, then re-run `report_power -saif input.saif`. The GEMMs in `demo_mlp.py` at a representative sparsity level make a reasonable stimulus — regenerate inputs in a testbench.

Vivado will break power down by component. Record:
- Dynamic power per major hierarchy (distribution network, reduction tree, PEs, buffers, NoC)
- Clock power
- Static power

**Option B — On-board measurement (slower, accurate, this is what the numbers should ultimately come from).**

Deploy the bitstream, run a sustained GEMM workload, measure board power via the board's INA220 / PMBus rails or an external power meter on the 12V rail. Subtract idle (bitstream loaded, no clock toggling) from active to isolate dynamic power. This gives you total dynamic power; to decompose by component you either:

1. Synthesize each component in isolation and measure separately, or
2. Use Vivado's per-hierarchy breakdown (Option A) to get the ratio, then scale the measured total by those ratios.

Option 2 is the standard approach when you don't have internal power rails per hierarchy.

### 3.4 Converting FPGA power to per-event energy

This is the part that plugs back into `config.py`. Do it for each event type in `EnergyModel`:

```
energy_per_event_pJ = (average_dynamic_power_W × 1e12) / (events_per_second)
events_per_second    = average_event_rate_per_cycle × clock_freq_Hz
```

**Worked example — MAC energy.** Suppose:
- Measured dynamic power of the multiplier + FAN adder hierarchy = 0.8 W at 150 MHz
- Your testbench keeps all PEs active (avg 1 MAC per PE per cycle) across all 64 PEs in the characterization unit
- Events per second = 64 × 150e6 = 9.6e9
- Energy per MAC = 0.8 × 1e12 / 9.6e9 = **83 pJ per MAC at 150 MHz**

Do the same for:
- **SRAM read/write** — from BRAM power × BRAM ops/sec (note FPGA BRAM is not the same as ASIC SRAM; if you eventually target ASIC, rescale)
- **Benes switch** — from distribution network power ÷ (switches × switch activations/sec)
- **NoC hop** — from NoC power ÷ hop events/sec
- **FAN adder** — from reduction tree power ÷ adder activations/sec
- **Static/leakage** — from idle (clock running, no workload) power; this is a W number, not per-event

**A note on the frequency scaling:** FPGA at 150 MHz and ASIC at 500 MHz give different absolute powers. 
### 3.5 Plugging the numbers in

Edit `config.py`, `EnergyModel`:

```python
@dataclass
class EnergyModel:
    mac_pj: float            = 83.0     # measured on <board>, <MHz>
    sram_read_pj: float      = ...
    sram_write_pj: float     = ...
    benes_switch_pj: float   = ...
    noc_hop_pj: float        = ...
    fan_adder_pj: float      = ...
    leakage_mw: float        = ...
```

Also update the clock frequency:

```python
clock_freq_mhz: float = 150.0   # <-- whatever your FPGA Fmax actually is
```

Then re-run `python tests.py` to make sure nothing broke, and `python demo_mlp.py` to regenerate the CSV with real energy numbers. Commit a note in the CSV filename or a README update documenting which FPGA / frequency the numbers are from.

### 3.6 Documentation deliverables

When you're done with this track, the project directory should contain:

- `vivado_implementation.png` — the implementation-phase screenshot
- `utilization.rpt`, `timing_summary.rpt`, `power.rpt` — exported Vivado reports
- `fpga_calibration.md` — short doc recording: FPGA part number, Fmax achieved, per-event energy values and how each was derived
- Updated `config.py` with measured numbers and a comment indicating source
- Updated `mlp_sparsity_sweep.csv` regenerated with calibrated energy

---

## 4. Track 2 — Running real models

The simulator doesn't care what network the GEMMs come from — it just needs matrix shapes and optional sparsity masks. Your job is to extract those from real models and feed them in.

### 4.1 General approach

For each model (ViT-S, ViT-B, VGG-16, …), the work is:

1. **Enumerate the layers.** For each forward-pass layer that is a matmul or conv, determine the GEMM shape (M, K, N) after Im2Col flattening for convs.
2. **Get the weights.** Either use pretrained weights from `torchvision` / `timm` / HuggingFace, or initialize random with appropriate sparsity. For the paper's comparison we care about post-pruning sparsity patterns, so pretrained + magnitude pruning to target sparsity is the right approach.
3. **Get the activations.** Run one forward pass on a representative input to capture activation sparsity (ReLU / GELU drives this; ViT uses GELU which is less zero-y than ReLU, so ViT activation sparsity is lower than VGG's).
4. **Feed each layer's (MK, KN) to `compare_gemm()`** with a clear tag.

### 4.2 Getting layer shapes

The cleanest way is to hook a forward pass and log shapes.

```python
import torch
import torch.nn as nn

def collect_gemms(model, input_shape):
    """Returns list of (tag, MK_template, KN_template) for every Linear / Conv layer."""
    gemms = []
    hooks = []

    def make_hook(name, module):
        def hook(mod, inp, out):
            x = inp[0]
            if isinstance(mod, nn.Linear):
                # x: (..., in_features). Reshape to (M, K).
                M = x.numel() // x.shape[-1]
                K = x.shape[-1]
                N = mod.out_features
                gemms.append((name, M, K, N, mod.weight.detach()))
            elif isinstance(mod, nn.Conv2d):
                # Im2Col:
                # M = batch * out_H * out_W
                # K = in_channels * kH * kW
                # N = out_channels
                B, C, H, W = x.shape
                oH = out.shape[2]; oW = out.shape[3]
                kH, kW = mod.kernel_size
                M = B * oH * oW
                K = C * kH * kW
                N = mod.out_channels
                gemms.append((name, M, K, N, mod.weight.detach()))
        return hook

    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            hooks.append(m.register_forward_hook(make_hook(name, m)))

    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_shape))
    for h in hooks: h.remove()
    return gemms
```

Then for each collected GEMM, build the matrices and run:

```python
from compare import compare_gemm, build_default_systolic_sims
from config import SigmaConfig
from simulator import SigmaSimulator
import numpy as np

sigma_sim = SigmaSimulator(SigmaConfig())
systolic_sims = build_default_systolic_sims()

all_rows = []
for (name, M, K, N, W) in gemms:
    # W: for Linear it's (out, in) = (N, K); for Conv it's (out_C, in_C, kH, kW).
    # We need KN = reshape to (K, N).
    if W.ndim == 2:
        KN = W.T.numpy().astype(np.float32)   # (N, K) -> (K, N)
    else:
        # Conv: flatten to (N, K) then transpose
        KN = W.reshape(W.shape[0], -1).T.numpy().astype(np.float32)
    # Apply magnitude pruning to desired sparsity (or use a pre-pruned ckpt)
    if target_sparsity > 0:
        thresh = np.quantile(np.abs(KN), target_sparsity)
        KN[np.abs(KN) < thresh] = 0.0
    # Synthesize MK at some activation sparsity, or capture real activations
    MK = random_sparse((M, K), act_sparsity, rng)
    rows = compare_gemm(MK, KN, sigma_sim, systolic_sims, tag=f"{model_name}/{name}")
    all_rows.extend(rows)
```

### 4.3 Model-specific notes

**VGG-16** (12 conv + 3 FC layers, ReLU activations):
```python
from torchvision.models import vgg16
model = vgg16(weights='DEFAULT')
input_shape = (1, 3, 224, 224)
# Activation sparsity ~40-60% post-ReLU. Start with 0.5.
# Weight sparsity: paper uses 70% for ResNet-50, so 70-80% is a reasonable sweep for VGG.
```
Watch out: the 3 FC layers at the end (4096→4096→1000) are huge and dominate the parameter count. They tend to look like dense irregular GEMMs at batch=1 and benefit hugely from SIGMA.

**ViT-S / ViT-B** (Transformer, GELU activations):
```python
import timm
model_s = timm.create_model('vit_small_patch16_224', pretrained=True)
model_b = timm.create_model('vit_base_patch16_224', pretrained=True)
input_shape = (1, 3, 224, 224)
# GELU activation sparsity is much lower than ReLU — typically 10-25%.
# Paper's Transformer pruning target was ~80% weight sparsity.
```
Each transformer block has: QKV projection (one GEMM with 3x N), attention (two batched GEMMs — MK×KN and softmax-output×V), output projection, FFN up (K→4K), FFN down (4K→K). Count each separately. The attention GEMMs have batch = num_heads × num_tokens — they look different from FFN GEMMs.

For ViT attention, the two matmuls are:
- `attn = Q @ K^T` → shape `(num_heads × seq_len, seq_len)` with inner dim `head_dim`
- `out = attn @ V` → shape `(num_heads × seq_len, head_dim)` with inner dim `seq_len`

These are the "tall-skinny" and "fat-short" shapes the paper warns about. SIGMA should shine here relative to systolic.

**Other models you may want later:**
- ResNet-50 (conv-heavy, baseline comparison with paper's 70% sparsity number)
- BERT-base (transformer, but with different seq_len vs ViT)
- LLaMA-like small models for GEMV-dominated decode (M=1 — watch these, systolic falls apart here)

### 4.4 Where to make the changes

Don't edit `demo_mlp.py` — keep it as a reference. Make a new `demo_vit.py`, `demo_vgg.py`, etc. Or, cleaner, make a single `demo_models.py` with a dispatch:

```python
def run_model(model_name, weight_sparsity, activation_sparsity, sigma_sim, systolic_sims):
    if model_name == 'vgg16':
        model = vgg16(weights='DEFAULT'); input_shape = (1, 3, 224, 224)
    elif model_name == 'vit_s':
        model = timm.create_model('vit_small_patch16_224', pretrained=True)
        input_shape = (1, 3, 224, 224)
    ...
    gemms = collect_gemms(model, input_shape)
    return run_gemm_list(gemms, weight_sparsity, activation_sparsity, ...)
```

### 4.5 Expected sanity-check outcomes

Some patterns to expect if the model benchmarks are wired up correctly:

- **VGG FC layers** at high weight sparsity: SIGMA speedup over 128×128 systolic. These are the clearest wins.
- **VGG early convs** (224×224 feature maps, small K): M is huge → systolic array is well-utilized → SIGMA wins less (maybe 1.5–2×).
- **ViT FFN layers**: SIGMA 3–6× at 80% sparsity, similar to the paper's Transformer numbers.
- **ViT attention**: sensitive to seq_len; at seq_len=197 (ViT-B/16 on 224×224), the attention GEMMs are moderately irregular.

If you see speedups that are dramatically higher than these ballparks across the board, check that the systolic simulator is being fed the right shape and isn't somehow getting free sparsity skipping.

### 4.6 Sweep structure

Keep the same structure as `demo_mlp.py`:
- For each model: sweep weight sparsity ∈ {0.0, 0.5, 0.7, 0.8, 0.9}
- For each (model, sparsity): record per-layer rows + model-total row
- Write one CSV per model, plus an aggregate `all_models_summary.csv`
- Geomean speedup table at the end

---

## 5. Things I did not do (and would be worth doing)

Logging these so they don't get lost:

1. **M-sta, N-str dataflow.** Only weight-stationary is implemented. Fig. 10 of the paper shows input-stationary wins for some sparsity patterns. Adding it is structurally symmetric to the existing code; would need an `auto` mode that picks the better one per GEMM like the paper does.
2. **No-local-reuse dataflow (Fig. 4e).** The paper's third dataflow, 100% utilization but high bandwidth. Probably not worth implementing unless you specifically want to reproduce that ablation.
3. **Per-fold bandwidth contention modeling.** I assume `total_input_bw` elements can be distributed per cycle regardless of how they're scattered across Flex-DPEs. In practice the global NoC has limits; for tightly-packed Flex-DPU allocations this is fine, for scattered ones it's optimistic.
4. **Output SRAM writeback modeling.** Final output writes are accounted in energy (`sram_writes = M * N`) but not cycles. For very wide outputs this could be non-negligible.
5. **Plotting.** CSV is generated; matplotlib plots aren't. A simple script to reproduce Fig. 12-style bar charts from the CSV is maybe an hour of work.
6. **Validation against the paper's reported numbers.** I did not independently verify the simulator reproduces the paper's 5.7× or 3× claims. A sensible first validation after Track 2 is underway: pick 2–3 GEMMs the paper explicitly reports on (Fig. 12a, e.g., 2048-4096-32 and 1024-16-500000) and confirm SIGMA vs TPU cycle ratios are in the right ballpark.

---


- RTL repo: <https://github.com/georgia-tech-synergy-lab/SIGMA>, `SIGMA RTL.pptx` in the root has module walkthroughs.
- Simulator hand-computed test cases: `tests.py`. If you refactor anything, run this first — the dense 4×4×4 case (`test_tiny_dense_single_fold`) is the easiest to sanity-check cycle counting against.