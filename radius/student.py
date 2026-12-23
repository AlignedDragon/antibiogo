"""The repo's phone CNN: Keras MobileNetV3-Small with the same layer widths, in PyTorch."""
import torch.nn as nn
import torch.nn.functional as F


def depth(v):
    new = max(8, int(v + 4) // 8 * 8)
    return new + 8 if new < 0.9 * v else new


class ConvBN(nn.Sequential):
    def __init__(self, c_in, c_out, k=1, stride=1, groups=1, act=None):
        # Keras pads strided layers one pixel less on the top and left.
        pad = nn.ZeroPad2d((k // 2 - 1, k // 2) * 2) if stride == 2 else nn.Identity()
        super().__init__(pad, nn.Conv2d(c_in, c_out, k, stride, 0 if stride == 2 else k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01), act() if act else nn.Identity())


class SqueezeExcite(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.down, self.up = nn.Conv2d(c, depth(c / 4), 1), nn.Conv2d(depth(c / 4), c, 1)

    def forward(self, x):
        return x * F.hardsigmoid(self.up(F.relu(self.down(x.mean((2, 3), keepdim=True)))))


class Block(nn.Module):
    def __init__(self, c_in, c_out, expand, k, stride, se, act, first=False):
        super().__init__()
        c = c_in if first else depth(c_in * expand)
        self.body = nn.Sequential(
            nn.Identity() if first else ConvBN(c_in, c, act=act),
            ConvBN(c, c, k, stride, groups=c, act=act),
            SqueezeExcite(c) if se else nn.Identity(),
            ConvBN(c, c_out))
        self.skip = stride == 1 and c_in == c_out

    def forward(self, x):
        return x + self.body(x) if self.skip else self.body(x)


class SmallCNN(nn.Module):
    def __init__(self, outputs, alpha=0.1):
        super().__init__()
        relu, hs = nn.ReLU, nn.Hardswish
        layers, c = [ConvBN(3, 16, 3, 2, act=hs)], 16
        for i, (expand, width, k, stride, se, act) in enumerate([
                (1, 16, 3, 2, True, relu), (72 / 16, 24, 3, 2, False, relu), (88 / 24, 24, 3, 1, False, relu),
                (4, 40, 5, 2, True, hs), (6, 40, 5, 1, True, hs), (6, 40, 5, 1, True, hs),
                (3, 48, 5, 1, True, hs), (3, 48, 5, 1, True, hs),
                (6, 96, 5, 2, True, hs), (6, 96, 5, 1, True, hs), (6, 96, 5, 1, True, hs)]):
            layers.append(Block(c, depth(width * alpha), expand, k, stride, se, act, first=i == 0))
            c = depth(width * alpha)
        self.features = nn.Sequential(*layers, ConvBN(c, depth(6 * c), act=hs))
        self.head = nn.Linear(depth(6 * c), outputs)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):                   # x in [0, 1]
        return self.head(self.features(2 * x - 1).amax((2, 3)))
