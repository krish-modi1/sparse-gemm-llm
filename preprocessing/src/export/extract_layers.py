import torch.nn as nn
try:
    from transformers.pytorch_utils import Conv1D
except ImportError:
    Conv1D = None


def get_linear_layers(model):
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            layers[name] = module.weight.data.detach().cpu()
        elif Conv1D is not None and isinstance(module, Conv1D):
            # Conv1D stores weight as (in_features, out_features); transpose to (out, in)
            layers[name] = module.weight.data.detach().cpu().T
    return layers