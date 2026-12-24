"""A large pretrained CNN from timm, fine-tuned end to end: crop in, 181 bins out."""
import timm
import torch
import torch.nn as nn

from targets import BINS


class BigCNN(nn.Module):
    def __init__(self, name, drop_path=0.2, pretrained=True):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=BINS, drop_path_rate=drop_path)
        self.net.set_grad_checkpointing()       # slower, but fits a 32 GB GPU
        for k in ("mean", "std"):
            self.register_buffer(k, torch.tensor(self.net.pretrained_cfg[k])[:, None, None], persistent=False)

    def groups(self, lr, wd, levels=10, first=0.1):
        """Optimiser groups: the learning rate grows from first * lr at the input to lr at the head."""
        groups, params = {}, list(self.net.parameters())
        for i, p in enumerate(params):
            level = i * levels // len(params)
            g = groups.setdefault((level, p.ndim > 1), dict(
                params=[], lr=lr * first ** (1 - level / (levels - 1)), weight_decay=wd * (p.ndim > 1)))
            g["params"].append(p)
        return list(groups.values())

    def forward(self, x):                                   # x in [0, 1]
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, torch.bfloat16):
            return self.net(x).float()
