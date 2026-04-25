import numpy as np
import torch


def dense_to_csc(weight: torch.Tensor):
    W = weight.detach().cpu().numpy()

    values = []
    row_indices = []
    col_ptr = [0]

    for j in range(W.shape[1]):
        col = W[:, j]
        nonzero_rows = np.nonzero(col)[0]

        values.extend(col[nonzero_rows])
        row_indices.extend(nonzero_rows)
        col_ptr.append(len(values))

    return {
        "values": np.array(values, dtype=np.float32),
        "row_indices": np.array(row_indices, dtype=np.int32),
        "col_ptr": np.array(col_ptr, dtype=np.int32),
        "shape": W.shape,
        "nnz": len(values),
    }