"""Frozen DINOv3 ViT-H+/16 with a trained reader: one token over all layers, or a small conv net over four."""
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

    def forward(self, feats, img):          # first to last DINO layer; the image is not used
        q = self.token.expand(len(feats[0]), -1, -1)
        for block, f in zip(self.blocks, reversed(feats)):
            q = block(q, f, self.pos)
        return self.head(q[:, 0])


class ConvBlock(nn.Module):
    def __init__(self, d, drop=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(8, d), nn.GELU(), nn.Conv2d(d, d, 3, padding=1),
                                  nn.GroupNorm(8, d), nn.GELU(), nn.Dropout2d(drop), nn.Conv2d(d, d, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class ConvReader(nn.Module):
    """Four DINO layers, a few convs on the pixels and the polar position of each patch, mixed by a conv net."""

    def __init__(self, layers=32, d_dino=1280, d=192, side=16, heads=8, c=96):
        super().__init__()
        self.use = [max(1, round(layers * f)) - 1 for f in (1 / 8, 3 / 8, 11 / 16, 1)]    # 4, 12, 22, 32 of 32
        self.side = side
        self.norms = nn.ModuleList(nn.LayerNorm(d_dino) for _ in self.use)
        self.down = nn.ModuleList(nn.Linear(d_dino, c) for _ in self.use)
        self.stem = nn.Sequential(nn.Conv2d(3, c, 5, 2, 2), nn.GELU(), nn.Conv2d(c, c, 3, 2, 1), nn.GELU(),
                                  nn.Conv2d(c, c, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(side))
        self.register_buffer("polar", polar(side), persistent=False)
        self.mix = nn.Conv2d((len(self.use) + 1) * c + len(self.polar), d, 1)
        self.blocks = nn.Sequential(*(ConvBlock(d) for _ in range(4)), nn.GroupNorm(8, d), nn.GELU())
        self.score = nn.Conv2d(d, heads, 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d * heads, BINS))

    def forward(self, feats, img):
        maps = [down(norm(feats[i])).transpose(1, 2).unflatten(2, (self.side, self.side))
                for i, norm, down in zip(self.use, self.norms, self.down)]
        x = self.mix(torch.cat([*maps, self.stem(img), self.polar.expand(len(img), -1, -1, -1)], 1))
        x = self.blocks(x)
        weight = self.score(x).flatten(2).softmax(2)            # where each head looks
        return self.head((weight @ x.flatten(2).transpose(1, 2)).flatten(1))


def polar(side):
    """Waves of the distance to the centre, and the direction, for each patch."""
    u = (torch.arange(side) + 0.5) / side * 2 - 1
    y, x = torch.meshgrid(u, u, indexing="ij")
    r = (x ** 2 + y ** 2).sqrt()
    waves = [f(k * torch.pi * r) for k in (0.5, 1, 2, 4, 8) for f in (torch.sin, torch.cos)]
    return torch.stack([*waves, x / r, y / r])


class Teacher(nn.Module):
    """Only the reader is trained and saved."""

    def __init__(self, res=256, dino=None, conv=False):
        super().__init__()
        dino = dino or AutoModel.from_pretrained(DINO, dtype=torch.bfloat16)
        self.frozen = [dino.eval().requires_grad_(False)]   # in a list, so it stays out of state_dict and train()
        c = dino.config
        self.feats, self.skip = [], 1 + c.num_register_tokens
        layers = next(m for m in dino.modules() if isinstance(m, nn.ModuleList) and len(m) == c.num_hidden_layers)
        for layer in layers:
            layer.register_forward_hook(self.keep)
        side = res // c.patch_size
        if conv:
            self.reader = ConvReader(c.num_hidden_layers, c.hidden_size, side=side)
        else:
            self.reader = RadiusReader(c.num_hidden_layers, c.hidden_size, patches=side ** 2)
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
        x = (x - self.mean) / self.std
        with torch.no_grad():
            self.frozen[0](pixel_values=x.to(self.frozen[0].dtype))
        with torch.autocast(x.device.type, torch.bfloat16):
            out = self.reader(self.feats, x)
        self.feats.clear()
        return out.float()
