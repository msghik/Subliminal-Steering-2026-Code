"""Activation recomputation on part of a model (used by finetune.py)."""
import torch
from torch.utils.checkpoint import checkpoint


def checkpoint_first_layers(model, n):
    """Recompute the activations of the first n decoder layers only (FT_CKPT_LAYERS=n, instead of FT_GRAD_CKPT=1 for
    all of them): same math and dropout masks, less memory than none, faster than all. Returns the layers changed."""
    model.config.use_cache = False          # a KV cache would be filled twice by the recomputation
    lists = [m for name, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers"]
    if len(lists) != 1:
        raise RuntimeError(f"expected one decoder layer list, found {len(lists)}")
    layers = list(lists[0])[:n]
    for layer in layers:
        def forward(*args, _f=layer.forward, **kwargs):
            if not torch.is_grad_enabled():
                return _f(*args, **kwargs)
            return checkpoint(_f, *args, use_reentrant=False, **kwargs)
        layer.forward = forward
    return len(layers)
