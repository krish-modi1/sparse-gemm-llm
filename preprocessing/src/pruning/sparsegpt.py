def apply_sparsegpt(
    model,
    calib_loader,
    device,
    sparsity=0.5,
    num_calib_batches=16,
):
    """
    Placeholder for SparseGPT.

    SparseGPT is more complex than Wanda because it uses approximate
    second-order information and layer-wise reconstruction.

    For now, this function exists so your pipeline supports:

        --pruning sparsegpt

    Later, you can plug in a real SparseGPT implementation here.
    """

    raise NotImplementedError(
        "SparseGPT is not implemented yet. "
        "Use --pruning wanda for now, or connect an external SparseGPT implementation."
    )