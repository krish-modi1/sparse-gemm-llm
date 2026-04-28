"""
Master correctness harness for GPU SpGEMM kernels.

THREE MODES — only --prepare and --check are safe to run from VS Code / Claude tools.
GPU binaries must NEVER be invoked from within VS Code's integrated terminal.

  --prepare   Pure Python. Generates synthetic .npz input files and dense reference
              outputs for the requested tiers. Also prints the exact shell commands
              to run each GPU binary. Safe to call from any terminal.

  --check     Pure Python. Reads GPU output files already written to results/ and
              validates them against the prepared references. Safe to call from
              any terminal after the user has run the GPU binaries manually.

  --commands  Print the GPU run commands without generating any files. Use this
              to copy-paste into a standalone terminal or a SLURM job script.

Workflow:
  1. python3 master_check.py --prepare --tier 0 1      # generate data + refs + print cmds
  2. [user runs printed commands in a standalone terminal]
  3. python3 master_check.py --check --tier 0 1        # validate results

NEVER run with --exec (legacy mode removed). Never invoke GPU binaries from this script.
"""

import sys
import os
import re
import argparse
import textwrap
import zlib
import numpy as np
import scipy.sparse as sp
import torch

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR    = "data"
RESULTS_DIR = "results"
REF_DIR     = "data/refs"

CORRECTNESS_TOL = 2e-4

KERNELS = {
    "cusparse": "./gpu_baseline",
    "warp_row": "./warp_row_kernel",
}

# Labels that require ALG3 (large/dense matrices where ALG1 OOMs)
ALG3_LABELS = {"T3-tllm-s50", "T3-tllm-s70", "T3-tllm-s90"}


def get_binary(kname, label):
    if kname == "cusparse" and label in ALG3_LABELS:
        return "./gpu_baseline_alg3"
    return KERNELS[kname]

# Test tiers: (label, rows_A, inner, cols_B, sparsity, pattern)
TEST_TIERS = {
    0: [  # Tiny — safe on 6 GB WSL2; correctness debug scale
        ("T0-uniform-s50",   64,  64,  64,  0.50, "uniform"),
        ("T0-uniform-s70",   64,  64,  64,  0.70, "uniform"),
        ("T0-uniform-s90",   64,  64,  64,  0.90, "uniform"),
        ("T0-near-dense",    64,  64,  64,  0.10, "uniform"),
        ("T0-near-empty",    64,  64,  64,  0.99, "uniform"),
    ],
    1: [  # Small — all sparsity levels and patterns
        ("T1-uniform-s50",  256, 256, 256, 0.50, "uniform"),
        ("T1-uniform-s70",  256, 256, 256, 0.70, "uniform"),
        ("T1-uniform-s90",  256, 256, 256, 0.90, "uniform"),
        ("T1-powerlaw-s70", 256, 256, 256, 0.70, "powerlaw"),
        ("T1-powerlaw-s90", 256, 256, 256, 0.90, "powerlaw"),
    ],
    2: [  # Medium — ViT-like square, captures divergence curve
        ("T2-uniform-s50",  1024, 1024, 1024, 0.50, "uniform"),
        ("T2-uniform-s70",  1024, 1024, 1024, 0.70, "uniform"),
        ("T2-uniform-s90",  1024, 1024, 1024, 0.90, "uniform"),
        ("T2-powerlaw-s70", 1024, 1024, 1024, 0.70, "powerlaw"),
        ("T2-powerlaw-s90", 1024, 1024, 1024, 0.90, "powerlaw"),
    ],
    3: [  # Transformer-shaped — run on CARC; auto-skipped locally if VRAM insufficient
        ("T3-vit-s50",   768,  768,  768,  0.50, "uniform"),
        ("T3-vit-s70",   768,  768,  768,  0.70, "uniform"),
        ("T3-vit-s90",   768,  768,  768,  0.90, "uniform"),
        ("T3-gpt2-s50",  768,  768,  3072, 0.50, "uniform"),
        ("T3-gpt2-s70",  768,  768,  3072, 0.70, "uniform"),
        ("T3-gpt2-s90",  768,  768,  3072, 0.90, "uniform"),
        ("T3-tllm-s50",  2048, 2048, 5632, 0.50, "uniform"),  # CARC only
        ("T3-tllm-s70",  2048, 2048, 5632, 0.70, "uniform"),  # CARC only
        ("T3-tllm-s90",  2048, 2048, 5632, 0.90, "uniform"),  # CARC only; ALG3 expected to pass (intermediate products ~236M < INT_MAX)
    ],
}

# ── Matrix generation ─────────────────────────────────────────────────────────

def gen_matrix(rows, cols, sparsity, pattern, seed=42):
    rng = np.random.default_rng(seed)
    if pattern == "powerlaw":
        total_nnz = max(rows, int((1.0 - sparsity) * rows * cols))
        raw = rng.zipf(1.5, rows).astype(float)
        row_lengths = np.clip(
            np.round(raw / raw.sum() * total_nnz).astype(int), 0, cols)
        rs, cs, vs = [], [], []
        for r, rl in enumerate(row_lengths):
            if rl == 0:
                continue
            c_idx = rng.choice(cols, size=int(rl), replace=False)
            rs.extend([r] * int(rl))
            cs.extend(c_idx.tolist())
            vs.extend(rng.standard_normal(int(rl)).astype(np.float32).tolist())
        if not rs:
            return sp.csr_matrix((rows, cols), dtype=np.float32)
        mat = sp.csr_matrix(
            (np.array(vs, np.float32),
             (np.array(rs, np.int32), np.array(cs, np.int32))),
            shape=(rows, cols))
        mat.sort_indices()
        return mat
    else:
        mask = rng.random((rows, cols)) < (1.0 - sparsity)
        vals = rng.standard_normal((rows, cols)).astype(np.float32) * mask
        mat = sp.csr_matrix(vals)
        mat.eliminate_zeros()
        return mat


def save_csr(mat, path):
    sp_val = 1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])
    np.savez(path,
             values=mat.data.astype(np.float32),
             indices=mat.indices.astype(np.int32),
             indptr=mat.indptr.astype(np.int32),
             shape=np.array(mat.shape, dtype=np.int32),
             sparsity=np.float32(sp_val))


def make_reference(A, B, path):
    tA = torch.from_numpy(A.toarray())
    tB = torch.from_numpy(B.toarray())
    C  = torch.mm(tA, tB).numpy()
    np.savez(path, C=C, shape=np.array(C.shape, dtype=np.int32))


# ── VRAM estimation (no GPU calls) ───────────────────────────────────────────

def estimate_vram_mb(rows_A, inner, cols_B, sparsity, kernel):
    density = max(1.0 - sparsity, 0.001)
    nnz_A = int(rows_A * inner * density)
    nnz_B = int(inner * cols_B * density)
    mat_bytes = (nnz_A + nnz_B) * 8 + (rows_A + inner + 2) * 4
    if kernel == "cusparse":
        work_bytes = mat_bytes * 5   # cuSPARSE work buffers: empirically up to 5× input
    else:
        work_bytes = rows_A * cols_B * 4  # warp_row dense scratch: rows × cols_B × float
    return int((mat_bytes + work_bytes) / (1024 * 1024)) + 128


def free_vram_mb():
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        return int(out.strip().split("\n")[0])
    except Exception:
        return 6000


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


# ── Validation ────────────────────────────────────────────────────────────────

def validate(kernel_out_path, ref_path, tol=CORRECTNESS_TOL):
    if not os.path.exists(kernel_out_path):
        return False, f"output file not found: {kernel_out_path}", None
    kout = np.load(kernel_out_path)
    ref  = np.load(ref_path)["C"]
    if "values" in kout:
        C = sp.csr_matrix(
            (kout["values"], kout["indices"], kout["indptr"]),
            shape=tuple(kout["shape"])).toarray()
    else:
        C = kout["C"]
    if C.shape != ref.shape:
        return False, f"shape mismatch: got {C.shape} expected {ref.shape}", None
    max_err = float(np.abs(C - ref).max())
    return max_err < tol, "", max_err


# ── --prepare mode ────────────────────────────────────────────────────────────

def cmd_prepare(tiers, kernels):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(REF_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    free_mb = free_vram_mb()
    print(f"Free VRAM: {free_mb} MiB  (estimated — for command filtering)\n")

    all_commands = []

    for tier in sorted(tiers):
        print(f"── Tier {tier} ──")
        for label, rows_A, inner, cols_B, sparsity, pattern in TEST_TIERS[tier]:
            seed = zlib.crc32(label.encode()) & 0x7FFFFFFF
            A = gen_matrix(rows_A, inner,  sparsity, pattern, seed)
            B = gen_matrix(inner,  cols_B, sparsity, pattern, seed + 1)

            a_path   = os.path.join(DATA_DIR, f"{label}_A.npz")
            b_path   = os.path.join(DATA_DIR, f"{label}_B.npz")
            ref_path = os.path.join(REF_DIR,  f"{label}_ref.npz")

            save_csr(A, a_path)
            save_csr(B, b_path)
            make_reference(A, B, ref_path)
            print(f"  prepared: {label}  A={A.shape} B={B.shape}  "
                  f"nnz_A={A.nnz} nnz_B={B.nnz}")

            for kname in kernels:
                est_mb = estimate_vram_mb(rows_A, inner, cols_B, sparsity, kname)
                out_path = os.path.join(RESULTS_DIR, f"{label}_{kname}_out.npz")
                skip_flag = "# SKIP(OOM-risk)" if est_mb > free_mb * 0.70 else ""
                binary = get_binary(kname, label)
                cmd = (f"{binary} {a_path} {b_path} {out_path} "
                       f"  # est={est_mb}MB  {skip_flag}")
                all_commands.append((kname, label, cmd, skip_flag != ""))

    print(f"\n{'─'*70}")
    print("GPU commands to run (standalone terminal or SLURM job):")
    print(f"{'─'*70}")
    for kname, label, cmd, skip in all_commands:
        prefix = "# [SKIP-OOM] " if skip else ""
        print(f"{prefix}{cmd}")

    script_path = os.path.join(RESULTS_DIR, "run_gpu_tests.sh")
    runnable = [(kname, label, cmd) for kname, label, cmd, skip in all_commands if not skip]
    total = len(runnable)
    with open(script_path, "w") as f:
        f.write("#!/usr/bin/env bash\n# Auto-generated by master_check.py --prepare\n")
        f.write("# Run this script in a standalone terminal or SLURM job.\n\n")
        f.write("set -uo pipefail\n\n")
        f.write("# Warm up CUDA driver + JIT cache (absorbs WSL2 cold-start of 3-15 min)\n")
        f.write("echo '>>> [WARMUP] Initializing CUDA driver...'\n")
        f.write("./env_check\n")
        f.write("echo '>>> [WARMUP] Done.'\necho ''\n\n")
        f.write("_PASS=0; _FAIL=0\n\n")
        for n, (kname, label, cmd) in enumerate(runnable, 1):
            f.write(f"echo ''\n")
            f.write(f"echo '========================================'\n")
            f.write(f"echo '[{n}/{total}] {label} [{kname}]'\n")
            f.write(f"echo '========================================'\n")
            actual_cmd = cmd.split("  #")[0].strip()
            log_file = f"results/{label}_{kname}.log"
            f.write(f"if {actual_cmd} 2>&1 | tee {log_file}; then\n")
            f.write(f"  _PASS=$((_PASS+1))\n")
            f.write(f"else\n")
            f.write(f"  echo 'WARNING: [{n}/{total}] {label} [{kname}] exited with error — continuing'\n")
            f.write(f"  _FAIL=$((_FAIL+1))\n")
            f.write(f"fi\n\n")
        f.write("echo ''\n")
        f.write("echo \"=== Run summary: $_PASS passed, $_FAIL failed ===\"\n")
    os.chmod(script_path, 0o755)
    print(f"\nShell script written to: {script_path}")
    print("Run it with:  bash results/run_gpu_tests.sh")


# ── --check mode ──────────────────────────────────────────────────────────────

def cmd_check(tiers, kernels, tol=CORRECTNESS_TOL):
    rows = []
    for tier in sorted(tiers):
        for label, rows_A, inner, cols_B, sparsity, pattern in TEST_TIERS[tier]:
            ref_path = os.path.join(REF_DIR, f"{label}_ref.npz")
            if not os.path.exists(ref_path):
                print(f"  SKIP  {label}: reference not found — run --prepare first")
                continue
            for kname in kernels:
                out_path = os.path.join(RESULTS_DIR, f"{label}_{kname}_out.npz")
                log_path = os.path.join(RESULTS_DIR, f"{label}_{kname}.log")
                passed, msg, max_err = validate(out_path, ref_path, tol)
                status  = "PASS" if passed else ("MISSING" if max_err is None else f"FAIL({max_err:.1e})")
                err_str = f"{max_err:.2e}" if max_err is not None else "—"
                kernel_ms, gflops = parse_timing_from_log(log_path)
                rows.append((label, kname, status, err_str, kernel_ms, gflops,
                             rows_A, inner, cols_B, sparsity, pattern))

    if not rows:
        print("No results to check. Run --prepare first, then run the GPU binaries.")
        return

    header = f"{'Label':<30} {'Kernel':<10} {'Status':<18} {'MaxErr':>10} {'ms':>10} {'GFLOPS':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for label, kname, status, err_str, kernel_ms, gflops, *_ in rows:
        ms_str = f"{kernel_ms:.2f}" if kernel_ms is not None else "—"
        gf_str = f"{gflops:.2f}"   if gflops    is not None else "—"
        print(f"{label:<30} {kname:<10} {status:<18} {err_str:>10} {ms_str:>10} {gf_str:>8}")
    print("=" * len(header))

    total   = len(rows)
    passed  = sum(1 for r in rows if r[2] == "PASS")
    missing = sum(1 for r in rows if r[2] == "MISSING")
    failed  = total - passed - missing
    print(f"\nTotal: {total}  PASS: {passed}  FAIL: {failed}  MISSING: {missing}\n")

    # Write correctness CSV
    csv_path = os.path.join(RESULTS_DIR, "synthetic_results.csv")
    with open(csv_path, "w") as f:
        f.write("label,kernel,status,max_err,rows_A,inner,cols_B,sparsity,pattern\n")
        for label, kname, status, err_str, _, _, rows_A, inner, cols_B, sparsity, pattern in rows:
            f.write(f"{label},{kname},{status},{err_str},{rows_A},{inner},{cols_B},{sparsity},{pattern}\n")
    print(f"Correctness CSV → {csv_path}")

    # Write timing CSV
    timing_path = os.path.join(RESULTS_DIR, "synthetic_timing.csv")
    with open(timing_path, "w") as f:
        f.write("label,kernel,kernel_ms,gflops,rows_A,inner,cols_B,sparsity,pattern\n")
        for label, kname, _, _, kernel_ms, gflops, rows_A, inner, cols_B, sparsity, pattern in rows:
            ms_str = f"{kernel_ms:.4f}" if kernel_ms is not None else ""
            gf_str = f"{gflops:.4f}"   if gflops    is not None else ""
            f.write(f"{label},{kname},{ms_str},{gf_str},{rows_A},{inner},{cols_B},{sparsity},{pattern}\n")
    print(f"Timing CSV      → {timing_path}")

    return failed == 0


# ── --commands mode ───────────────────────────────────────────────────────────

def cmd_commands(tiers, kernels):
    free_mb = free_vram_mb()
    print("# GPU run commands — paste into a standalone terminal or SLURM script")
    print(f"# Free VRAM: {free_mb} MiB\n")
    for tier in sorted(tiers):
        print(f"# ── Tier {tier} ──")
        for label, rows_A, inner, cols_B, sparsity, pattern in TEST_TIERS[tier]:
            for kname in kernels:
                est_mb   = estimate_vram_mb(rows_A, inner, cols_B, sparsity, kname)
                a_path   = os.path.join(DATA_DIR, f"{label}_A.npz")
                b_path   = os.path.join(DATA_DIR, f"{label}_B.npz")
                out_path = os.path.join(RESULTS_DIR, f"{label}_{kname}_out.npz")
                skip = est_mb > free_mb * 0.70
                prefix = "# [OOM-risk] " if skip else ""
                binary = get_binary(kname, label)
                print(f"{prefix}{binary} {a_path} {b_path} {out_path}"
                      f"  # est={est_mb}MB")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(__doc__))
    parser.add_argument("mode", choices=["--prepare", "--check", "--commands"],
                        nargs="?", default="--prepare")
    parser.add_argument("--prepare",  action="store_true")
    parser.add_argument("--check",    action="store_true")
    parser.add_argument("--commands", action="store_true")
    parser.add_argument("--tier",   nargs="+", type=int, choices=[0,1,2,3], default=[0,1])
    parser.add_argument("--kernel", nargs="+", choices=["cusparse","warp_row"],
                        default=["cusparse","warp_row"])
    parser.add_argument("--tol",    type=float, default=CORRECTNESS_TOL)
    args = parser.parse_args()

    # Resolve mode: explicit flags take priority over positional default
    if args.prepare:
        cmd_prepare(args.tier, args.kernel)
    elif args.check:
        ok = cmd_check(args.tier, args.kernel, args.tol)
        sys.exit(0 if ok else 1)
    elif args.commands:
        cmd_commands(args.tier, args.kernel)
    elif args.mode == "--prepare":
        cmd_prepare(args.tier, args.kernel)
    elif args.mode == "--check":
        ok = cmd_check(args.tier, args.kernel, args.tol)
        sys.exit(0 if ok else 1)
    elif args.mode == "--commands":
        cmd_commands(args.tier, args.kernel)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
