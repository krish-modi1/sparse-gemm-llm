"""
Correctness validation for GPU SpGEMM kernels.

Usage:
  python correctness_check.py ref   A.npz B.npz ref.npz   # generate reference
  python correctness_check.py check out.npz ref.npz        # validate kernel output
"""
import sys
import numpy as np
import scipy.sparse as sp
import torch


def load_csr(path):
    d = np.load(path)
    return sp.csr_matrix(
        (d["values"], d["indices"], d["indptr"]),
        shape=tuple(d["shape"]))


def make_reference(a_path, b_path, out_path, tol=1e-4):
    A = load_csr(a_path)
    B = load_csr(b_path)
    tA = torch.from_numpy(A.toarray())
    tB = torch.from_numpy(B.toarray())
    C  = torch.mm(tA, tB).numpy()
    np.savez(out_path, C=C, shape=np.array(C.shape, dtype=np.int32))
    print(f"Reference saved: {out_path}  shape={C.shape}")


def validate(kernel_path, ref_path, tol=1e-4):
    kout = np.load(kernel_path)
    ref  = np.load(ref_path)["C"]

    if "values" in kout:
        C = sp.csr_matrix(
            (kout["values"], kout["indices"], kout["indptr"]),
            shape=tuple(kout["shape"])).toarray()
    else:
        C = kout["C"]

    if C.shape != ref.shape:
        print(f"FAIL  shape mismatch: got {C.shape}, expected {ref.shape}")
        return False

    diff = np.abs(C - ref)
    max_err   = float(diff.max())
    mean_err  = float(diff.mean())
    print(f"max_abs_err={max_err:.2e}  mean_abs_err={mean_err:.2e}  "
          + ("PASS" if max_err < tol else f"FAIL (tol={tol:.0e})"))
    return max_err < tol


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "ref":
        if len(sys.argv) != 5:
            print("Usage: correctness_check.py ref A.npz B.npz ref.npz")
            sys.exit(1)
        make_reference(sys.argv[2], sys.argv[3], sys.argv[4])

    elif cmd == "check":
        if len(sys.argv) < 4:
            print("Usage: correctness_check.py check out.npz ref.npz [tol]")
            sys.exit(1)
        tol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4
        ok = validate(sys.argv[2], sys.argv[3], tol=tol)
        sys.exit(0 if ok else 1)

    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
