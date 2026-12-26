"""Run with: python -m pytest test_radius.py (needs the data zip, no GPU)."""
import math

import pytest
import torch
import torch.nn.functional as F

from data import DISK_R, Zones
from student import SmallCNN
from targets import BINS, SCALE, distill_loss, readouts, target
from train import parse


@pytest.fixture(scope="module")
def zones():
    z = Zones("val", device="cpu", limit=2)
    yy, xx = torch.meshgrid(torch.arange(1024) + 0.5, torch.arange(1024) + 0.5, indexing="ij")
    z.plates = torch.zeros_like(z.plates)       # draw zone 0 as a white circle
    z.plates[0][(xx - z.x[0]) ** 2 + (yy - z.y[0]) ** 2 < z.r[0] ** 2] = 255
    return z


def area_radius(img):
    return math.sqrt(img[0].mean(0).sum() / math.pi)


def test_crop_scale(zones):
    i = torch.tensor([0])
    img, true, visible = zones.crops(i)
    assert area_radius(img) == pytest.approx(true.item(), rel=0.02)
    assert true.item() == pytest.approx((zones.r[0] / zones.disk[0] * DISK_R).item())
    img, true, visible = zones.crops(i, noise=0.1, gen=torch.Generator().manual_seed(1))
    assert abs(visible - true) > 0.5
    assert area_radius(img) == pytest.approx(visible.item(), rel=0.02)
    img, _, visible = zones.crops(i, disk_norm=False)
    assert visible.item() == zones.r[0] and area_radius(img) == pytest.approx(visible.item(), rel=0.02)


def test_targets():
    r = torch.tensor([1.0, 57.4, 181.0])
    assert (target(r) + 1).tolist() == [1, 57, 181]
    assert all(v.tolist() == [1, 57, 181] for v in readouts(F.one_hot(target(r), BINS) * 100.0).values())
    assert readouts(torch.zeros(1, 2))["mean"].item() == pytest.approx(SCALE)


def test_student_size():
    assert sum(p.numel() for p in SmallCNN(2).parameters()) + sum(
        b.numel() for n, b in SmallCNN(2).named_buffers() if "running" in n) == 45530
    assert SmallCNN(BINS)(torch.rand(2, 3, 256, 256)).shape == (2, BINS)


def test_big():
    from big import BigCNN
    model = BigCNN("tf_efficientnetv2_b0", pretrained=False)
    assert model(torch.rand(2, 3, 64, 64)).shape == (2, BINS)
    groups = model.groups(1.0, 0.05)
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(p.numel() for p in model.parameters())
    assert min(g["lr"] for g in groups) == pytest.approx(0.1) and groups[-1]["lr"] == 1


def test_distill():
    z, y = torch.randn(4, BINS), torch.arange(4)
    assert distill_loss(z, z + 5, y).item() == pytest.approx(0.3 * F.cross_entropy(z, y).item(), rel=1e-4)
    assert distill_loss(z, -z, y) > distill_loss(z, z, y)


def test_same_draws_give_the_same_crop(zones):
    draws, i = zones.draw(len(zones)), torch.tensor([3, 0, 2])
    kw = dict(augment=True, noise=0.03, shift=1.0)
    small, large = (zones.crops(i, res, draws=draws[:, i], **kw)[0] for res in (256, 512))
    assert (small - F.avg_pool2d(large, 2)).abs().mean() < 1e-3


def test_odd_resolution_is_refused(zones):
    with pytest.raises(AssertionError):
        zones.crops(torch.tensor([0]), 384)


@pytest.mark.parametrize("options", ["--model x --output gaussian", "--teacher x --legacy", "--teacher x --label visible"])
def test_clashing_options_are_refused(options, monkeypatch):
    monkeypatch.setattr("sys.argv", ["train.py", "--name", "x", *options.split()])
    with pytest.raises(SystemExit):
        parse()
