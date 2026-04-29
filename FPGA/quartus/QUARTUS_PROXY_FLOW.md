# Quartus Proxy Flow (Cyclone IV / Terasic-style)

This mirrors your Vivado proxy flow for Intel/Altera tools.
Goal: collect compile artifacts (utilization + timing) without board bring-up.

## 1) Create Project

1. Open Quartus Prime -> `File` -> `New Project Wizard`.
2. Project directory: repo root or `quartus/`.
3. Top-level entity: `sigma_proxy_top`.
4. Add RTL files:
   - `rtl_proxy/dist_stub.v`
   - `rtl_proxy/pe_array.v`
   - `rtl_proxy/reduction_tree.v`
   - `rtl_proxy/sigma_proxy_top.v`
5. Pick your FPGA part (Cyclone IV device that matches your Terasic board).
   - If unsure, use the board manual later to align exact part.

## 2) Add Timing Constraint

1. `Assignments` -> `Settings` -> `Timing Analyzer`.
2. Add SDC file: `quartus/sigma_proxy.sdc`.
3. Keep 100 MHz target clock (`10 ns`) for consistency with Vivado flow.

## 3) Compile

1. `Processing` -> `Start Compilation`.
2. Wait until flow completes (`Analysis & Synthesis`, `Fitter`, `Assembler`, `Timing Analyzer`).

## 4) Collect Report Artifacts

Use these Quartus report panels for screenshots and values:

- `Compilation Report` -> `Flow Summary`
  - Fmax summary, total logic usage.
- `Compilation Report` -> `Fitter` -> `Resource Section`
  - ALMs/LUTs (Cyclone family naming varies), registers, DSP blocks, memory bits/M9K.
- `Compilation Report` -> `TimeQuest Timing Analyzer`
  - Setup slack (WNS-like), hold slack, achieved clock frequency.

Suggested screenshots:

1. Full `Flow Summary` window.
2. Resource utilization page.
3. Timing summary page.

## 5) Optional CLI Flow

From a Quartus shell:

```bash
quartus_sh --flow compile <project_name>
quartus_sta <project_name> -c <revision_name>
```

If using CLI, still open the GUI reports for screenshots.

## 6) Mapping to Vivado Terms (for report consistency)

- Vivado `LUT/FF` ~= Quartus `ALM/logic cells` + `registers`
- Vivado `DSP48` ~= Quartus `DSP blocks`
- Vivado `BRAM/URAM` ~= Quartus `block memory bits`/`M9K/M10K` (URAM equivalent not present on Cyclone IV)
- Vivado `WNS/TNS` ~= TimeQuest setup/hold slack summaries

## 7) What to Write in Report

Use language like:

- "Proxy SIGMA compute/routing RTL synthesized in Quartus at 100 MHz."
- "Design is compute-centric; on-chip memory use is low unless explicit SRAM buffers are instantiated."
- "Timing closure status and resource footprint are reported as implementation evidence, not full accelerator tapeout."

