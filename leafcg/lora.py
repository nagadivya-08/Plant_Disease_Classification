"""LoRA for the ViT: W_effective = W + B A (B starts at zero)."""
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from . import config


class LoRA(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        out_dim, in_dim = weight.shape
        self.A = nn.Parameter(torch.randn(rank, in_dim, device=weight.device) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_dim, rank, device=weight.device))

    def forward(self, w):
        return w + self.B @ self.A


def _targets(encoder):
    for block in encoder.vit.encoder.layers:
        yield block.self_attention, "in_proj_weight"     # q, k, v
        yield block.self_attention.out_proj, "weight"
        yield block.mlp[0], "weight"
        yield block.mlp[3], "weight"


def add_lora(encoder, rank=config.LORA_RANK):
    """Freeze the encoder, attach LoRA, return the trainable parameters."""
    encoder.requires_grad_(False)
    params = []
    for module, name in _targets(encoder):
        lora = LoRA(getattr(module, name), rank)
        parametrize.register_parametrization(module, name, lora)
        params += [lora.A, lora.B]
    return params


def merge_lora(encoder):
    """Eq. 9: fold the adaptation into the backbone weights."""
    for module, name in _targets(encoder):
        parametrize.remove_parametrizations(module, name, leave_parametrized=True)
