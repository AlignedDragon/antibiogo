"""Frozen DINOv3 ViT-H+/16 and one radius token that reads its layers from last to first."""
import torch
import torch.nn as nn
from transformers import AutoModel

from targets import BINS

DINO = "/cluster/scratch/msayfiddinov/dinov3-vith16plus"


class Block(nn.Module):
    """Attention from the token to one DINO layer, then an MLP."""

    def __init__(self, d, d_dino, heads=8, drop=0.1):
        super().__init__()
        self.nf, self.nq, self.nm = nn.LayerNorm(d_dino), nn.LayerNorm(d), nn.LayerNorm(d)
        self.k, self.v = nn.Linear(d_dino, d), nn.Linear(d_dino, d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, q, f, pos):
        f = self.nf(f)
        q = q + self.attn(self.nq(q), self.k(f) + pos, self.v(f) + pos, need_weights=False)[0]
        return q + self.mlp(self.nm(q))


class RadiusReader(nn.Module):
    def __init__(self, layers=32, d_dino=1280, d=256, patches=256):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, patches, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, d_dino) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, BINS))

    def forward(self, feats):               # first to last DINO layer
        q = self.token.expand(len(feats[0]), -1, -1)
        for block, f in zip(self.blocks, reversed(feats)):
            q = block(q, f, self.pos)
        return self.head(q[:, 0])


class Teacher(nn.Module):
    """Only the reader is trained and saved."""

    def __init__(self, res=256, dino=None):
        super().__init__()
        dino = dino or AutoModel.from_pretrained(DINO, dtype=torch.bfloat16)
        self.frozen = [dino.eval().requires_grad_(False)]   # in a list, so it stays out of state_dict and train()
        c = dino.config
        self.feats, self.skip = [], 1 + c.num_register_tokens
        layers = next(m for m in dino.modules() if isinstance(m, nn.ModuleList) and len(m) == c.num_hidden_layers)
        for layer in layers:
            layer.register_forward_hook(self.keep)
        self.reader = RadiusReader(c.num_hidden_layers, c.hidden_size, patches=(res // c.patch_size) ** 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None], persistent=False)

    def keep(self, layer, args, out):
        out = out[0] if isinstance(out, tuple) else out
        self.feats.append(out[:, self.skip:])               # patches only

    def _apply(self, fn, recurse=True):                     # .to(device) also moves DINO
        self.frozen[0]._apply(fn)
        return super()._apply(fn, recurse)

    def forward(self, x):                                   # x in [0, 1]
        self.feats.clear()
        with torch.no_grad():
            self.frozen[0](pixel_values=((x - self.mean) / self.std).to(self.frozen[0].dtype))
        with torch.autocast(x.device.type, torch.bfloat16):
            out = self.reader(self.feats)
        self.feats.clear()
        return out.float()
