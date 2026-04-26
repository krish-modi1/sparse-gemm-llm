import torch
import torch.nn as nn
from tqdm import tqdm

try:
    from transformers.pytorch_utils import Conv1D
except ImportError:
    Conv1D = None


def collect_linear_inputs(model, calib_loader, device, num_calib_batches=16):
    inputs_by_layer = {}
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].detach()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            elif x.dim() == 4:
                x = x.reshape(-1, x.shape[-1])
            elif x.dim() > 2:
                x = x.flatten(0, -2)
            x = x.float().cpu()
            if name not in inputs_by_layer:
                inputs_by_layer[name] = []
            inputs_by_layer[name].append(x)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(make_hook(name)))
        elif Conv1D is not None and isinstance(module, Conv1D):
            hooks.append(module.register_forward_hook(make_hook(name)))

    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(tqdm(calib_loader, desc="Collecting activations")):
            if i >= num_calib_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            model(**batch)

    for h in hooks:
        h.remove()

    for name in inputs_by_layer:
        inputs_by_layer[name] = torch.cat(inputs_by_layer[name], dim=0)

    return inputs_by_layer


def wanda_prune_linear_layer(layer, input_acts, sparsity):
    W = layer.weight.data          # shape: (out_features, in_features)
    input_acts = input_acts.to(W.device).float()
    act_norm = torch.norm(input_acts, p=2, dim=0)          # (in_features,)
    scores = torch.abs(W.float()) * act_norm.unsqueeze(0)  # (out, in)
    num_prune = int(scores.numel() * sparsity)
    if num_prune <= 0:
        return
    threshold = torch.kthvalue(scores.flatten(), num_prune).values
    W.mul_((scores > threshold).to(W.dtype))


def wanda_prune_conv1d_layer(layer, input_acts, sparsity):
    W = layer.weight.data          # shape: (in_features, out_features) — Conv1D convention
    input_acts = input_acts.to(W.device).float()
    act_norm = torch.norm(input_acts, p=2, dim=0)          # (in_features,)
    scores = torch.abs(W.float()) * act_norm.unsqueeze(1)  # (in, out)
    num_prune = int(scores.numel() * sparsity)
    if num_prune <= 0:
        return
    threshold = torch.kthvalue(scores.flatten(), num_prune).values
    W.mul_((scores > threshold).to(W.dtype))


def apply_wanda(model, calib_loader, device, sparsity=0.5, num_calib_batches=16):
    print("Applying Wanda pruning")

    inputs_by_layer = collect_linear_inputs(
        model=model,
        calib_loader=calib_loader,
        device=device,
        num_calib_batches=num_calib_batches,
    )

    for name, module in tqdm(model.named_modules(), desc="Pruning layers"):
        if isinstance(module, nn.Linear) and name in inputs_by_layer:
            wanda_prune_linear_layer(layer=module, input_acts=inputs_by_layer[name], sparsity=sparsity)
        elif Conv1D is not None and isinstance(module, Conv1D) and name in inputs_by_layer:
            wanda_prune_conv1d_layer(layer=module, input_acts=inputs_by_layer[name], sparsity=sparsity)

    return model
