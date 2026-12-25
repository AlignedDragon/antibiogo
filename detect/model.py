"""YOLOX with three classes, and the reading of its output: one dish and its disks."""
import os, sys

import torch
import torch.nn as nn

# github.com/Megvii-BaseDetection/YOLOX at commit 6ddff48, and its published weights
YOLOX_DIR = os.environ.get("YOLOX_DIR", os.path.expanduser("~/antibiogo_models/yolox"))
sys.path.append(f"{YOLOX_DIR}/YOLOX")
from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

SIZES = {"nano": (0.33, 0.25, True), "tiny": (0.33, 0.375, False)}      # depth, width, depthwise
MAX_DISKS = 20


class Detector(nn.Module):
    def __init__(self, size, weights=None):
        super().__init__()
        depth, width, depthwise = SIZES[size]
        parts = dict(in_channels=[256, 512, 1024], act="silu", depthwise=depthwise)
        self.net = YOLOX(YOLOPAFPN(depth, width, **parts), YOLOXHead(3, width, **parts))
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        self.net.head.initialize_biases(1e-2)
        self.net.head.use_l1 = True                 # precise boxes matter more here than on COCO
        if weights:
            new = self.net.state_dict()
            old = {k: v for k, v in torch.load(weights, map_location="cpu")["model"].items() if v.shape == new[k].shape}
            assert len(new) - len(old) == 6         # only the three class outputs differ
            self.net.load_state_dict(old, strict=False)

    def forward(self, img, shapes=None):
        """Training: the losses. Otherwise (n, places, 8): x, y, width, height, object, three classes."""
        img = img.flip(1) * 255                     # YOLOX was trained on BGR in 0..255
        if shapes is None:
            return self.net(img)
        # YOLOX takes the first rows as the real boxes and expects zeros after them.
        real = shapes[..., 0] >= 0
        order = real.int().argsort(dim=1, descending=True, stable=True)
        return self.net(img, (shapes * real[..., None]).gather(1, order[..., None].expand_as(shapes)))


def read(out, threshold):
    """One photo's output (places, 8) as dish (class, x, y, w, h, score) and disks (n, 4): x, y, radius, score."""
    score = out[:, 4:5] * out[:, 5:]
    best = score[:, 1:].max(1).values.argmax()
    sure, kind = score[best, 1:].max(0)
    dish = torch.cat([1 + kind[None], out[best, :4], sure[None]])
    x, y, w, h = out[:, :4].T
    inside = ((x - dish[1]).abs() < dish[3] / 2) & ((y - dish[2]).abs() < dish[4] / 2)
    keep = torch.where((score[:, 0] > threshold) & inside)[0]
    found = torch.stack([x, y, (w + h) / 4, score[:, 0]], 1)[keep]
    found = found[found[:, 3].argsort(descending=True)]
    disks = []
    while len(found) and len(disks) < MAX_DISKS:    # disks never overlap: drop everything within 1.5 radii of a surer one
        disks.append(found[0])
        found = found[(found[:, :2] - found[0, :2]).norm(dim=1) > 1.5 * found[0, 2]]
    return dish, torch.stack(disks) if disks else found
