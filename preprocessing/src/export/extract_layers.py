import torch.nn as nn


def get_linear_layers(model):
    layers = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            layers[name] = module.weight.data.detach().cpu()

    return layers