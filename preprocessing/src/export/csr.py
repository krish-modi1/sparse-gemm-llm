import numpy as np
import torch


def dense_to_csr(weight: torch.Tensor):
    W = weight.detach().cpu().numpy()

    values = []
    col_indices = []
    row_ptr = [0]

    for i in range(W.shape[0]):
        row = W[i]
        nonzero_cols = np.nonzero(row)[0]

        values.extend(row[nonzero_cols])
        col_indices.extend(nonzero_cols)
        row_ptr.append(len(values))

    return {
        "values": np.array(values, dtype=np.float32),
        "col_indices": np.array(col_indices, dtype=np.int32),
        "row_ptr": np.array(row_ptr, dtype=np.int32),
        "shape": W.shape,
        "nnz": len(values),
    }