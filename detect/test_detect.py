"""Run with: python -m pytest test_detect.py (needs the data zip and YOLOX, no GPU)."""
import torch

from evaluate import perfect, score
from model import read
from plates import SIZE, Plates


def as_output(shapes):
    """What a flawless detector would give for these shapes."""
    out = torch.zeros(len(shapes), 21, 8)
    out[..., :4] = shapes[..., 1:5]
    out[..., 4] = (shapes[..., 0] >= 0).float()
    for c in range(3):
        out[..., 5 + c] = (shapes[..., 0] == c).float()
    return out


plates = Plates("train", "cpu", 6)
every = torch.arange(len(plates))


def test_plain_batch_keeps_labels():
    _, shapes = plates.batch(every, SIZE // 2)
    real = shapes[..., 0] >= 0
    assert torch.allclose(shapes[real][:, 1:] * 2, plates.shapes[real][:, 1:5], atol=1e-2)


def test_flawless_output_is_perfect():
    rows, matches = score(as_output(plates.shapes), plates)
    assert all(map(perfect, rows)) and abs(matches[:, 2:]).max() < 1e-3


def test_mistakes_are_counted():
    out = as_output(plates.shapes)
    out[0, 1, 4] = 0                                            # a missed disk
    out[1, 20] = out[1, 0] * torch.tensor([1, 1, .05, .05, 1, 0, 0, 0])
    out[1, 20, 5] = 1                                           # an extra one, in the middle of the dish
    out[2, 0, 5:] = out[2, 0, 5:].flip(0) if out[2, 0, 5] else out[2, 0, [5, 7, 6]]      # the wrong dish shape
    rows, _ = score(out, plates)
    assert rows[0]["missed"] == 1 and rows[1]["extra"] == 1 and not rows[2]["shape_ok"]
    assert [perfect(r) for r in rows] == [False] * 3 + [True] * 3


def test_double_and_outside_disks_are_dropped():
    out = as_output(plates.shapes[:1])[0]
    n = len(read(out, 0.5)[1])
    twice = out[1:2].clone() + torch.tensor([2, 0, 0, 0, 0, 0, 0, 0])
    outside = out[1:2] * torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])
    assert len(read(torch.cat([out, twice, outside]), 0.5)[1]) == n


def test_lost_disk_loses_its_label():
    torch.manual_seed(0)
    first = lambda lo, hi, *s: torch.full((len(plates), *s), lo + (hi - lo) * 0.2)       # 0.2 < 1/3: all lose one
    u = torch.arange(SIZE) + 0.5
    grid = torch.stack(torch.meshgrid(u, u, indexing="xy"), -1).expand(len(plates), -1, -1, -1)
    shapes, xy, _ = plates.lose_disk(plates.shapes, grid, first)
    count = lambda s: (s[..., 0] == 0).sum(1)
    assert (count(plates.shapes) - count(shapes) == 1).all() and (shapes[:, 0] == plates.shapes[:, 0]).all()
    assert ((xy != grid).any(-1).flatten(1).sum(1) > 0).all()
