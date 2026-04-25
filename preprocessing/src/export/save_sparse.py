import os
import numpy as np
from export.csr import dense_to_csr


def save_sparse_model_npz(layers, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for layer_name, weight in layers.items():
        safe_name = layer_name.replace(".", "__")

        csr = dense_to_csr(weight)

        num_params = weight.numel()
        num_nonzero = int((weight != 0).sum().item())
        sparsity = 1.0 - (num_nonzero / num_params)

        out_path = os.path.join(output_dir, f"{safe_name}.npz")

        np.savez(
            out_path,
            values=csr["values"].astype(np.float32),
            indices=csr["col_indices"].astype(np.int32),
            indptr=csr["row_ptr"].astype(np.int32),
            shape=np.array(csr["shape"], dtype=np.int32),
            sparsity=np.array(sparsity, dtype=np.float32),
        )

        print(f"Saved {out_path}")