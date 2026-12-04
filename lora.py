"""Low-rank language adaptation of existing Evo 2 linear projections."""
import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        base = self.base(x)
        delta = self.b(self.a(x.float())) * self.scale
        return base + delta.to(base.dtype)


def install_lora(model, rank, layers, alpha):
    if not isinstance(rank, int) or not 1 <= rank <= 128:
        raise ValueError('LoRA rank must be in [1, 128]')
    if not isinstance(layers, int) or not 1 <= layers <= len(model.backbone.layers):
        raise ValueError('LoRA layer count is invalid')
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('LoRA alpha must be finite and positive')
    config = dict(rank=rank, layers=layers, alpha=float(alpha))
    existing = getattr(model, '_lora_config', None)
    if existing is not None:
        if existing != config:
            raise ValueError('Existing LoRA configuration differs')
        return existing
    targets = []
    start = len(model.backbone.layers) - layers
    for index in range(start, len(model.backbone.layers)):
        layer = model.backbone.layers[index]
        for prefix in ('mixer', 'mlp'):
            module = getattr(layer, prefix)
            matches = [(name, child) for name, child in module.named_modules() if isinstance(child, nn.Linear)]
            if not matches:
                raise ValueError(f'No linear projections in layer {index}.{prefix}')
            for name, child in matches:
                path = f'layers.{index}.{prefix}' + (f'.{name}' if name else '')
                if rank > min(child.in_features, child.out_features):
                    raise ValueError(f'LoRA rank exceeds projection dimensions: {path}')
                targets.append((path, child))
    for path, child in targets:
        parent, _, leaf = path.rpartition('.')
        setattr(model.backbone.get_submodule(parent), leaf, LoRALinear(child, rank, alpha))
    model._lora_config = config
    return config


def _parameters(model):
    return {f'{name}.{part}.weight': getattr(module, part).weight
            for name, module in model.backbone.named_modules() if isinstance(module, LoRALinear)
            for part in ('a', 'b')}


def export_lora(model):
    config = getattr(model, '_lora_config', None)
    if config is None:
        return None
    return {'config': dict(config), 'weights': {name: p.detach().cpu().clone() for name, p in _parameters(model).items()}}


def restore_lora(model, state):
    if state is None:
        if getattr(model, '_lora_config', None) is not None:
            raise ValueError('Missing LoRA state for adapted model')
        return
    install_lora(model, **state['config'])
    params = _parameters(model)
    weights = state['weights']
    if set(params) != set(weights):
        raise ValueError('LoRA checkpoint projection names differ')
    for name, p in params.items():
        value = weights[name]
        if value.shape != p.shape or not torch.isfinite(value).all():
            raise ValueError(f'Invalid LoRA weight: {name}')
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])
