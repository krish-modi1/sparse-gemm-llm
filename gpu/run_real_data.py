"""
Real-data SpGEMM harness for GPU kernels.

Uses real sparse weight matrices from Person 5's pruning pipeline:
  gpu/data/real/<model>/wanda/sparsity_<N>/<layer>.npz

Layer pairs tested:
  ViT  (layers 0, 5, 11 × sparsities 50/70/90%):
    vit_qk_lN_sS   — query (768×768)    × key (768×768)         → (768×768)
    vit_mlp_lN_sS  — intermediate (3072×768) × output (768×3072) → (3072×3072)

  TinyLlama (layers 0, 10, 21 × sparsities 50/70/90%):
    tllm_qo_lN_sS  — q_proj (2048×2048) × o_proj (2048×2048) → (2048×2048)
    tllm_dg_lN_sS  — down_proj (2048×5632) × gate_proj (5632×2048) → (2048×2048)

Modes:
  --prepare   Pure Python. Loads layer pairs, computes dense references via
              torch.mm, writes results/run_real_tests.sh. Safe from any terminal.
  --check     Pure Python. Validates GPU output files against references and
              prints a summary table + CSV.

Workflow:
  1. python3 run_real_data.py --prepare
  2. [on CARC: bash results/run_real_tests.sh]
  3. python3 run_real_data.py --check
"""

import sys
import os
import re
import argparse
import numpy as np
import scipy.sparse as sp
import torch

# ── Paths ─────────────────────────────────────────────────────────────────────

REAL_DATA_DIR = "data/real"
RESULTS_DIR   = "results"
REAL_REF_DIR  = "data/refs/real"
REAL_SCRIPT   = "results/run_real_tests.sh"

CORRECTNESS_TOL = 2e-4

KERNELS = {
    "cusparse": "./gpu_baseline",
    "warp_row": "./warp_row_kernel",
    "dense":    "./dense_kernel",   # dense GEMM — no sparsity exploitation
}

# ── Layer configuration ────────────────────────────────────────────────────────

VIT_LAYERS  = [0, 5, 11]
TLLM_LAYERS = [0, 10, 21]
GPT2_LAYERS = [0, 5, 11]
SPARSITIES  = [50, 70, 90]


def _vit_path(layer, sparsity, part):
    names = {
        "query":       f"vit__encoder__layer__{layer}__attention__attention__query.npz",
        "key":         f"vit__encoder__layer__{layer}__attention__attention__key.npz",
        "output":      f"vit__encoder__layer__{layer}__output__dense.npz",
        "intermediate":f"vit__encoder__layer__{layer}__intermediate__dense.npz",
    }
    return os.path.join(REAL_DATA_DIR, "vit", "wanda", f"sparsity_{sparsity}", names[part])


def _tllm_path(layer, sparsity, part):
    names = {
        "q_proj":    f"model__layers__{layer}__self_attn__q_proj.npz",
        "o_proj":    f"model__layers__{layer}__self_attn__o_proj.npz",
        "gate_proj": f"model__layers__{layer}__mlp__gate_proj.npz",
        "down_proj": f"model__layers__{layer}__mlp__down_proj.npz",
    }
    return os.path.join(REAL_DATA_DIR, "tinyllama", "wanda", f"sparsity_{sparsity}", names[part])


def _gpt2_path(layer, sparsity, part):
    names = {
        "c_attn":    f"transformer__h__{layer}__attn__c_attn.npz",
        "c_proj":    f"transformer__h__{layer}__attn__c_proj.npz",
        "c_fc":      f"transformer__h__{layer}__mlp__c_fc.npz",
        "c_proj_mlp":f"transformer__h__{layer}__mlp__c_proj.npz",
    }
    return os.path.join(REAL_DATA_DIR, "gpt2", "wanda", f"sparsity_{sparsity}", names[part])


def build_pairs():
    """Return list of (label, a_path, b_path, a_tag, b_tag) for all real-data layer pairs."""
    pairs = []
    for layer in VIT_LAYERS:
        for s in SPARSITIES:
            pairs.append((f"vit_qk_l{layer}_s{s}",
                          _vit_path(layer, s, "query"),
                          _vit_path(layer, s, "key"),
                          "query", "key"))
            pairs.append((f"vit_mlp_l{layer}_s{s}",
                          _vit_path(layer, s, "intermediate"),
                          _vit_path(layer, s, "output"),
                          "intermediate", "output"))
    for layer in TLLM_LAYERS:
        for s in SPARSITIES:
            pairs.append((f"tllm_qo_l{layer}_s{s}",
                          _tllm_path(layer, s, "q_proj"),
                          _tllm_path(layer, s, "o_proj"),
                          "q_proj", "o_proj"))
            pairs.append((f"tllm_dg_l{layer}_s{s}",
                          _tllm_path(layer, s, "down_proj"),
                          _tllm_path(layer, s, "gate_proj"),
                          "down_proj", "gate_proj"))
    for layer in GPT2_LAYERS:
        for s in SPARSITIES:
            pairs.append((f"gpt2_attn_l{layer}_s{s}",
                          _gpt2_path(layer, s, "c_attn"),
                          _gpt2_path(layer, s, "c_proj"),
                          "c_attn", "c_proj"))
            pairs.append((f"gpt2_mlp_l{layer}_s{s}",
                          _gpt2_path(layer, s, "c_fc"),
                          _gpt2_path(layer, s, "c_proj_mlp"),
                          "c_fc", "c_proj_mlp"))
    return pairs


# ── CSR helpers ───────────────────────────────────────────────────────────────

def load_csr(path):
    d = np.load(path)
    rows, cols = int(d["shape"][0]), int(d["shape"][1])
    return sp.csr_matrix(
        (d["values"].astype(np.float32), d["indices"].astype(np.int32), d["indptr"].astype(np.int32)),
        shape=(rows, cols))


def make_reference(A, B, ref_path):
    tA = torch.from_numpy(A.toarray())
    tB = torch.from_numpy(B.toarray())
    C  = torch.mm(tA, tB).numpy()
    np.savez(ref_path, C=C, shape=np.array(C.shape, dtype=np.int32))


def parse_timing_from_log(log_path):
    """Return (kernel_ms, gflops) parsed from a kernel's stdout log, or (None, None)."""
    if not os.path.exists(log_path):
        return None, None
    with open(log_path) as f:
        content = f.read()
    m_ms = re.search(r'kernel=([\d.e+\-]+)ms', content)
    m_gf = re.search(r'([\d.]+)\s+GFLOPS', content)
    kernel_ms = float(m_ms.group(1)) if m_ms else None
    gflops    = float(m_gf.group(1)) if m_gf else None
    return kernel_ms, gflops


def validate(out_path, ref_path, tol=CORRECTNESS_TOL):
    if not os.path.exists(out_path):
        return "MISSING", None, None
    kout = np.load(out_path)
    ref  = np.load(ref_path)["C"]
    if "values" in kout:
        C = sp.csr_matrix(
            (kout["values"], kout["indices"], kout["indptr"]),
            shape=tuple(kout["shape"])).toarray()
    else:
        C = kout["C"]
    if C.shape != ref.shape:
        return f"FAIL(shape {C.shape}!={ref.shape})", None, None
    max_err = float(np.abs(C - ref).max())
    nnz_C   = int(np.count_nonzero(C))
    status  = "PASS" if max_err < tol else f"FAIL({max_err:.1e})"
    return status, max_err, nnz_C


# ── --prepare mode ────────────────────────────────────────────────────────────

def cmd_prepare(kernels):
    os.makedirs(REAL_REF_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR,  exist_ok=True)

    pairs   = build_pairs()
    missing = [p for p in pairs if not os.path.exists(p[1]) or not os.path.exists(p[2])]
    if missing:
        print("WARNING: the following pairs have missing input files (model not extracted):")
        for label, a, b, a_tag, b_tag in missing:
            for path in [a, b]:
                if not os.path.exists(path):
                    print(f"  MISSING  {path}")
        print()

    commands = []
    print(f"Preparing {len(pairs)} layer pairs × {len(kernels)} kernels "
          f"= {len(pairs)*len(kernels)} GPU invocations\n")

    for label, a_path, b_path, a_tag, b_tag in pairs:
        if not os.path.exists(a_path) or not os.path.exists(b_path):
            print(f"  SKIP  {label}  (input files not found)")
            continue

        A = load_csr(a_path)
        B = load_csr(b_path)

        if A.shape[1] != B.shape[0]:
            print(f"  SKIP  {label}  (shape mismatch: A={A.shape} B={B.shape})")
            continue

        ref_path = os.path.join(REAL_REF_DIR, f"{label}_ref.npz")
        if not os.path.exists(ref_path):
            make_reference(A, B, ref_path)

        sp_A = float(np.load(a_path)["sparsity"])
        sp_B = float(np.load(b_path)["sparsity"])
        print(f"  {label:<28}  A={a_tag}({A.shape}) nnz={A.nnz}  ×  "
              f"B={b_tag}({B.shape}) nnz={B.nnz}  sp={sp_A:.2f}/{sp_B:.2f}")

        for kname in kernels:
            out_path = os.path.join(RESULTS_DIR, f"{label}_{kname}_out.npz")
            binary   = KERNELS[kname]
            commands.append((label, kname, binary, a_path, b_path, out_path, a_tag, b_tag))

    total = len(commands)
    script_lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated by run_real_data.py --prepare",
        "# Run on CARC: bash results/run_real_tests.sh",
        "",
        "set -uo pipefail",
        "",
        "echo '>>> [WARMUP] Initializing CUDA driver...'",
        "./env_check",
        "echo '>>> [WARMUP] Done.'",
        "echo ''",
        "",
        "_PASS=0; _FAIL=0",
        "",
    ]

    for n, (label, kname, binary, a_path, b_path, out_path, a_tag, b_tag) in enumerate(commands, 1):
        log_path = os.path.join(RESULTS_DIR, f"{label}_{kname}.log")
        script_lines += [
            f"echo ''",
            f"echo '========================================'",
            f"echo '[{n}/{total}] {label} [{kname}]  A={a_tag} x B={b_tag}'",
            f"echo '========================================'",
            f"if {binary} {a_path} {b_path} {out_path} 2>&1 | tee {log_path}; then",
            f"  _PASS=$((_PASS+1))",
            f"else",
            f"  echo 'WARNING: [{n}/{total}] {label} [{kname}] failed — continuing'",
            f"  _FAIL=$((_FAIL+1))",
            f"fi",
            "",
        ]

    script_lines += [
        "echo ''",
        "echo \"=== Run summary: $_PASS passed, $_FAIL failed ===\"",
    ]

    with open(REAL_SCRIPT, "w") as f:
        f.write("\n".join(script_lines) + "\n")
    os.chmod(REAL_SCRIPT, 0o755)

    print(f"\nReferences written to: {REAL_REF_DIR}/")
    print(f"Run script written to:  {REAL_SCRIPT}")
    print(f"Total GPU invocations:  {total}")
    print("\nNext step (on CARC): bash results/run_real_tests.sh")


# ── --check mode ──────────────────────────────────────────────────────────────

def cmd_check(kernels, tol=CORRECTNESS_TOL, csv_out=None):
    pairs = build_pairs()
    rows  = []

    for label, a_path, b_path, a_tag, b_tag in pairs:
        ref_path = os.path.join(REAL_REF_DIR, f"{label}_ref.npz")
        if not os.path.exists(ref_path):
            continue

        nnz_A = int(np.load(a_path)["values"].shape[0]) if os.path.exists(a_path) else None
        nnz_B = int(np.load(b_path)["values"].shape[0]) if os.path.exists(b_path) else None

        for kname in kernels:
            out_path = os.path.join(RESULTS_DIR, f"{label}_{kname}_out.npz")
            log_path = os.path.join(RESULTS_DIR, f"{label}_{kname}.log")
            status, max_err, nnz_C = validate(out_path, ref_path, tol)
            err_str = f"{max_err:.2e}" if max_err is not None else "—"
            kernel_ms, gflops = parse_timing_from_log(log_path)
            rows.append((label, a_tag, b_tag, kname, status, err_str, nnz_A, nnz_B, nnz_C, kernel_ms, gflops))

    if not rows:
        print("No results found. Run --prepare first, then run GPU binaries.")
        return

    header = f"{'Label':<28} {'Kernel':<10} {'Status':<20} {'MaxErr':>10}  {'ms':>8}  {'GFLOPS':>7}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for label, a_tag, b_tag, kname, status, err_str, nnz_A, nnz_B, nnz_C, kernel_ms, gflops in rows:
        ms_str = f"{kernel_ms:.2f}" if kernel_ms is not None else "—"
        gf_str = f"{gflops:.2f}"   if gflops    is not None else "—"
        print(f"{label:<28} {kname:<10} {status:<20} {err_str:>10}  {ms_str:>8}  {gf_str:>7}")
    print("=" * len(header))

    total   = len(rows)
    passed  = sum(1 for r in rows if r[4] == "PASS")
    missing = sum(1 for r in rows if r[4] == "MISSING")
    failed  = total - passed - missing
    print(f"\nTotal: {total}  PASS: {passed}  FAIL: {failed}  MISSING: {missing}\n")

    # Write correctness CSV
    csv_path = csv_out or os.path.join(RESULTS_DIR, "real_data_results.csv")
    with open(csv_path, "w") as f:
        f.write("label,matrix_a,matrix_b,kernel,status,max_err,nnz_A,nnz_B,nnz_C\n")
        for label, a_tag, b_tag, kname, status, err_str, nnz_A, nnz_B, nnz_C, _, _ in rows:
            f.write(f"{label},{a_tag},{b_tag},{kname},{status},{err_str},"
                    f"{nnz_A or ''},{nnz_B or ''},{nnz_C or ''}\n")
    print(f"Correctness CSV → {csv_path}")

    # Write timing CSV
    timing_path = os.path.join(RESULTS_DIR, "real_data_timing.csv")
    with open(timing_path, "w") as f:
        f.write("label,matrix_a,matrix_b,kernel,kernel_ms,gflops\n")
        for label, a_tag, b_tag, kname, _, _, _, _, _, kernel_ms, gflops in rows:
            ms_str = f"{kernel_ms:.4f}" if kernel_ms is not None else ""
            gf_str = f"{gflops:.4f}"   if gflops    is not None else ""
            f.write(f"{label},{a_tag},{b_tag},{kname},{ms_str},{gf_str}\n")
    print(f"Timing CSV      → {timing_path}")

    return failed == 0


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare",  action="store_true")
    parser.add_argument("--check",    action="store_true")
    parser.add_argument("--kernel", nargs="+", choices=["cusparse", "warp_row", "dense"],
                        default=["cusparse", "warp_row", "dense"])
    parser.add_argument("--tol",    type=float, default=CORRECTNESS_TOL)
    parser.add_argument("--csv",    type=str,   default=None,
                        help="CSV output path for --check (default: results/real_data_results.csv)")
    args = parser.parse_args()

    if not args.prepare and not args.check:
        parser.print_help()
        sys.exit(1)

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.prepare:
        cmd_prepare(args.kernel)
    if args.check:
        ok = cmd_check(args.kernel, args.tol, args.csv)
        if args.check and not args.prepare:
            sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
