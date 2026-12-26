"""Zone crops cut on the GPU from full plates, scaled so the 6 mm disk always has the same size."""
import io, json, math, os, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ZIP = os.environ.get("ANTIDATA", os.path.expanduser("~/antidata.zip"))
CROP = 256          # crop width in crop pixels
DISK_R = 16         # disk radius in crop pixels, after scaling
MM = 3 / DISK_R     # mm per crop pixel (the disk radius is 3 mm)
SPLITS = ["test", "val", "train"]    # most held-out first
NOISE, SHIFT = 0.03, 1.0             # detector mistakes imitated in training, see Zones.crops


def plate_split(z):
    """{plate: split}. Of byte-identical photos only the most held-out copy is kept.

    Other photos of a training dish remain in val and test (about a third and a quarter of the plates), so report
    dishes unseen in training separately, as in ~/antibiogo_models/final_test.
    """
    paths = [n for n in z.namelist() if n.startswith("antidata/yolo_database/") and n.endswith(".jpg")]
    paths.sort(key=lambda n: (SPLITS.index(n.split("/")[2]), n))
    split, seen = {}, set()
    for path in paths:
        name = os.path.basename(path)
        info = z.getinfo(f"antidata/complete/images/{name}")
        content = info.CRC, info.file_size
        if content not in seen:
            split[name] = path.split("/")[2]
        seen.add(content)
    return split


def load(split, limit, *labels):
    """Names and photos (N, 1024, 1024, 3) of one split, and the label files asked for."""
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n, s in plate_split(z).items() if s == split][:limit]
        files = [json.loads(z.read(f"antidata/complete/{f}_1024.json")) for f in labels]
        blobs = [z.read(f"antidata/complete/images/{n}") for n in names]
    with ThreadPoolExecutor(8) as pool:
        photos = list(pool.map(lambda b: np.array(Image.open(io.BytesIO(b)).convert("RGB")), blobs))
    return names, torch.from_numpy(np.stack(photos)), *files


class Zones:
    """All zones of one split: plates (N, 1024, 1024, 3) and one row of labels per zone."""

    def __init__(self, split, device="cuda", limit=None):
        names, plates, circles, disks = load(split, limit, "ihz", "pellets")
        self.plates = plates.to(device)
        # Zone i and disk i of a plate share the same centre.
        rows = [(p, x, y, r, disks[n][i][2]) for p, n in enumerate(names) for i, (x, y, r) in enumerate(circles[n])]
        self.keys = [f"{n[:-4]}_{i}" for n in names for i in range(len(circles[n]))]
        self.plate, self.x, self.y, self.r, self.disk = torch.tensor(rows, device=device).float().T
        self.plate = self.plate.long()

    def __len__(self):
        return len(self.r)

    def keep(self, n):
        """Drop all but the first n zones."""
        self.keys = self.keys[:n]
        for k in ("plate", "x", "y", "r", "disk"):
            setattr(self, k, getattr(self, k)[:n])

    def draw(self, n, augment=True, gen=None):
        """The random numbers behind n crops (7, n): disk size, turn, mirror, shift x and y, contrast, brightness."""
        normal = lambda *s: torch.randn(*s, device=self.r.device, generator=gen).clamp(-3, 3)
        uniform = lambda *s: torch.rand(*s, device=self.r.device, generator=gen)
        draws = [normal(1, n), uniform(1, n), uniform(1, n), normal(2, n)]
        draws += [uniform(1, n), uniform(1, n)] if augment else [torch.zeros(2, n, device=self.r.device)]
        return torch.cat(draws)

    def crops(self, i, res=CROP, disk_norm=True, augment=False, noise=0.0, shift=0.0,
              gen=None, draws=None):
        """Images in [0, 1], plus the true and the visible zone radius in crop pixels.

        noise, shift: size of the simulated detector mistakes, as the standard deviation
        of the relative disk size and of the disk centre in crop pixels.
        draws: random numbers from draw(), to repeat the same crops.
        """
        device, n = self.r.device, len(i)
        size, turn, mirror, dx, dy, contrast, brightness = self.draw(n, augment, gen) if draws is None else draws
        true_step = self.disk[i] / DISK_R if disk_norm else torch.ones(n, device=device)
        step = true_step * (1 + noise * size)      # plate pixels per crop pixel

        fine = max(res, 2 * CROP)       # sample finely, then average, to avoid aliasing
        assert fine % res == 0, "the resolution must divide 512, or be at least 512"
        u = (torch.arange(fine, device=device) + 0.5) * CROP / fine - CROP / 2
        v, u = torch.meshgrid(u, u, indexing="ij")
        angle = turn * 2 * math.pi * augment
        flip = 1 - 2 * ((mirror < 0.5) & augment).float()
        cos, sin = (a[:, None, None] for a in (angle.cos(), angle.sin()))
        fu = u * flip[:, None, None]
        dx, dy = (shift * a[:, None, None] for a in (dx, dy))
        s = step[:, None, None]
        img = self.sample(self.plate[i], self.x[i][:, None, None] + s * (cos * fu - sin * v + dx),
                          self.y[i][:, None, None] + s * (sin * fu + cos * v + dy))
        img = F.avg_pool2d(img, fine // res) / 255
        if augment:
            contrast, brightness = (a[:, None, None, None] for a in (0.8 + 0.4 * contrast, 0.2 * brightness - 0.1))
            img = ((img - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)
        return img, self.r[i] / true_step, self.r[i] / step

    def sample(self, plate, x, y):
        """Bilinear lookup in the uint8 plates; black outside."""
        size = self.plates.shape[1]
        x, y = x - 0.5, y - 0.5
        x0, y0 = x.floor(), y.floor()
        out = 0
        for xi, wx in ((x0, x0 + 1 - x), (x0 + 1, x - x0)):
            for yi, wy in ((y0, y0 + 1 - y), (y0 + 1, y - y0)):
                inside = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
                px = self.plates[plate[:, None, None], yi.clamp(0, size - 1).long(), xi.clamp(0, size - 1).long()]
                out = out + px * (wx * wy * inside)[..., None]
        return out.permute(0, 3, 1, 2)
