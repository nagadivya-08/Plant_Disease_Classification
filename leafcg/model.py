"""ViT encoder with overlapping patches and the Multi-Level Contrast (MLC) pooling."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.vision_transformer import ViT_B_16_Weights, VisionTransformer

from . import config

ARCHS = {  # layers, heads, hidden, mlp
    "vit_b_16": (12, 12, 768, 3072),
    "tiny": (4, 3, 192, 384),     # for quick CPU trials only
}


class Encoder(nn.Module):
    def __init__(self, arch="vit_b_16", pretrained=False):
        super().__init__()
        layers, heads, dim, mlp = ARCHS[arch]
        vit = VisionTransformer(224, config.PATCH, layers, heads, dim, mlp)
        if pretrained and arch == "vit_b_16":
            vit.load_state_dict(ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=True))
        vit.heads = nn.Identity()
        # Stride 11 gives overlapping patches; resize position embeddings to match
        vit.conv_proj.stride = (config.STRIDE, config.STRIDE)
        side = (config.IMAGE_SIZE - config.PATCH) // config.STRIDE + 1
        pos = vit.encoder.pos_embedding.data
        cls_pos, grid = pos[:, :1], pos[:, 1:]
        old = int(grid.shape[1] ** 0.5)
        grid = grid.transpose(1, 2).reshape(1, dim, old, old)
        grid = F.interpolate(grid, (side, side), mode="bicubic", align_corners=False)
        vit.encoder.pos_embedding = nn.Parameter(
            torch.cat([cls_pos, grid.flatten(2).transpose(1, 2)], 1))
        self.vit, self.arch, self.side = vit, arch, side
        self.phi = nn.Sequential(nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1))

    def forward(self, x):
        """Returns (CLS embedding, patch embeddings)."""
        t = self.vit.conv_proj(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.vit.class_token.expand(len(x), -1, -1), t], 1)
        t = self.vit.encoder(t)
        return t[:, 0], t[:, 1:]

    def embed(self, x):
        """Returns (global, weighted local, mean local) vectors used by MLC."""
        cls, patches = self(x)
        z = F.normalize(patches, dim=-1)
        w = torch.softmax(self.phi(patches), dim=1)      # eq. 2
        return F.normalize(cls, dim=-1), (w * z).sum(1), z.mean(1)


def save_encoder(path, encoder, task, alpha, meta=None):
    payload = {"state_dict": encoder.state_dict(), "arch": encoder.arch,
               "task": task, "alpha": alpha}
    if meta:
        payload.update(meta)
    torch.save(payload, path)


def load_encoder(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    enc = Encoder(ckpt["arch"])
    enc.load_state_dict(ckpt["state_dict"])
    return enc.to(device).eval(), ckpt
