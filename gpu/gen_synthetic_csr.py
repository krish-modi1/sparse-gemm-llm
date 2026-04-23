"""
Generate synthetic CSR .npz files.

Two modes:
  --mode transformer   Real transformer layer dimensions, Person 5 naming convention.
                       Use these as drop-in stand-ins until Person 5 delivers real data.
  --mode grid          Uniform grid of (dim x dim) sizes for local correctness testing.

All files written to --outdir (default: data/).
"""
import numpy as np
import scipy.sparse as sp
import argparse
import os

# ── Transformer layer dimensions (exact matches for real models) ──────────────
# Format: (model, layer_tag, rows, cols)
# A×B means rows_A=cols_B=rows, cols_A=rows_B=cols
# For SpGEMM we compute W × W^T (square) or W × W (rectangular chains)
# Person 5 produces one matrix per layer; we square it for A@B testing.
TRANSFORMER_CONFIGS = [
    # ViT-Base: all attention projections are 768×768
    ("vit_base",    "attn_qkv",    768,  768),
    # GPT-2 small: MLP up-proj 768→3072, down-proj 3072→768
    ("gpt2_small",  "mlp_fc",      768,  3072),
    ("gpt2_small",  "mlp_proj",    3072, 768),
    # TinyLlama: gate/up 2048→5632, down 5632→2048
    # Marked carc_only=True — scratch buffer ~1.1 GB, skip on local 6 GB GPU
    ("tinyllama",   "gate_up",     2048, 5632),
    ("tinyllama",   "down_proj",   5632, 2048),
]
CARC_ONLY = {"tinyllama"}   # models to skip in local runs

SPARSITIES = {
    "vit_base":   [0.50, 0.70, 0.90],
    "gpt2_small": [0.50, 0.70, 0.90],
    "tinyllama":  [0.50, 0.70],          # 90% not in project spec for TinyLlama
}

# Representative layer indices used in the batch runner
LAYERS = [0, 6, 11]


def gen_uniform(rows, cols, sparsity, seed=0):
    """Uniform random sparsity — low row-length variance."""
    rng = np.random.default_rng(seed)
    density = 1.0 - sparsity
    # Use Bernoulli mask to hit target density accurately
    mask = rng.random((rows, cols)) < density
    vals = rng.standard_normal((rows, cols)).astype(np.float32) * mask
    mat = sp.csr_matrix(vals)
    mat.eliminate_zeros()
    return mat


def gen_powerlaw(rows, cols, sparsity, seed=0):
    """Power-law row lengths: few dense rows + many sparse rows.
    Maximises observable warp divergence in the naive kernel."""
    rng = np.random.default_rng(seed)
    total_nnz = max(rows, int(round((1.0 - sparsity) * rows * cols)))

    raw = rng.zipf(1.5, rows).astype(float)
    raw = raw / raw.sum() * total_nnz
    row_lengths = np.clip(np.round(raw).astype(int), 0, cols)
    # Correct rounding error
    while row_lengths.sum() < total_nnz:
        row_lengths[rng.integers(0, rows)] = min(row_lengths[rng.integers(0, rows)] + 1, cols)
    while row_lengths.sum() > total_nnz:
        idx = rng.integers(0, rows)
        if row_lengths[idx] > 0:
            row_lengths[idx] -= 1

    rows_arr, cols_arr, vals_arr = [], [], []
    for r, rl in enumerate(row_lengths):
        if rl == 0:
            continue
        cs = rng.choice(cols, size=int(rl), replace=False)
        vs = rng.standard_normal(int(rl)).astype(np.float32)
        rows_arr.extend([r] * int(rl))
        cols_arr.extend(cs.tolist())
        vals_arr.extend(vs.tolist())

    mat = sp.csr_matrix(
        (np.array(vals_arr, dtype=np.float32),
         (np.array(rows_arr, dtype=np.int32),
          np.array(cols_arr, dtype=np.int32))),
        shape=(rows, cols))
    mat.sort_indices()
    return mat


def save_npz(mat, path):
    actual_sparsity = 1.0 - mat.nnz / (mat.shape[0] * mat.shape[1])
    np.savez(
        path,
        values=mat.data.astype(np.float32),
        indices=mat.indices.astype(np.int32),
        indptr=mat.indptr.astype(np.int32),
        shape=np.array(mat.shape, dtype=np.int32),
        sparsity=np.float32(actual_sparsity),
    )
    print(f"  {os.path.basename(path)}: "
          f"{mat.shape[0]}x{mat.shape[1]}  nnz={mat.nnz}  sparsity={actual_sparsity:.3f}")


def gen_transformer(outdir, skip_carc=True):
    """Generate matrices at real transformer layer dimensions."""
    os.makedirs(outdir, exist_ok=True)
    for model, tag, rows, cols in TRANSFORMER_CONFIGS:
        if skip_carc and model in CARC_ONLY:
            print(f"  [SKIP local] {model}/{tag} {rows}x{cols} — CARC-only size")
            continue
        for sparsity in SPARSITIES[model]:
            for layer in LAYERS:
                s_tag = int(sparsity * 100)
                fname = f"{model}_{tag}_layer{layer}_s{s_tag}.npz"
                mat = gen_uniform(rows, cols, sparsity, seed=layer * 100 + s_tag)
                save_npz(mat, os.path.join(outdir, fname))


def gen_grid(outdir, dims, sparsities, pattern="uniform"):
    """Generate square matrices for correctness/profiling tests."""
    os.makedirs(outdir, exist_ok=True)
    for dim in dims:
        for s in sparsities:
            s_tag = int(s * 100)
            if pattern in ("uniform", "both"):
                mat = gen_uniform(dim, dim, s)
                save_npz(mat, os.path.join(outdir, f"uniform_{dim}x{dim}_s{s_tag}.npz"))
            if pattern in ("powerlaw", "both"):
                mat = gen_powerlaw(dim, dim, s)
                save_npz(mat, os.path.join(outdir, f"powerlaw_{dim}x{dim}_s{s_tag}.npz"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",    choices=["transformer", "grid", "both"], default="both")
    parser.add_argument("--outdir",  default="data")
    parser.add_argument("--dims",    nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.50, 0.70, 0.90])
    parser.add_argument("--pattern", choices=["uniform", "powerlaw", "both"], default="both")
    parser.add_argument("--include-carc", action="store_true",
                        help="Also generate TinyLlama-sized matrices (needs ~12 GB VRAM to run)")
    args = parser.parse_args()

    if args.mode in ("transformer", "both"):
        print("\n[transformer-shaped dummy matrices]")
        gen_transformer(args.outdir, skip_carc=not args.include_carc)

    if args.mode in ("grid", "both"):
        print("\n[grid matrices for local testing]")
        gen_grid(args.outdir, args.dims, args.sparsities, args.pattern)


if __name__ == "__main__":
    main()
