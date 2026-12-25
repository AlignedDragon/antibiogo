"""Plates with their disks and dish, warped at random on the GPU for the detector."""
import io, json, math, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "radius"))
from data import ZIP, plate_split

SIZE = 1024                                         # width of the stored photos
CORNER = 0.12                                       # corner radius of a rectangular dish, as a share of its width


class Plates:
    """All plates of one split: photos (N, 1024, 1024, 3), shapes (N, 21, 6) and plate names.

    A shape is class (0 disk, 1 round dish, 2 rectangular dish, -1 empty row), centre x, y, width, height and
    corner radius, in photo pixels. Row 0 is the dish. A circle is a rectangle whose corner radius is half its width.
    """

    def __init__(self, split, device="cuda", limit=None):
        with zipfile.ZipFile(ZIP) as z:
            self.names = [n for n, s in plate_split(z).items() if s == split][:limit]
            dishes, disks = (json.loads(z.read(f"antidata/complete/{f}_1024.json")) for f in ("DishBoxes", "pellets"))
            blobs = [z.read(f"antidata/complete/images/{n}") for n in self.names]
        with ThreadPoolExecutor(8) as pool:
            photos = list(pool.map(lambda b: np.array(Image.open(io.BytesIO(b)).convert("RGB")), blobs))
        self.photos = torch.from_numpy(np.stack(photos)).to(device)
        self.shapes = torch.full((len(self.names), 21, 6), -1.0)
        for i, n in enumerate(self.names):
            x, y, w, h, is_round = dishes[n]
            rows = [(1, x, y, w, h, (w + h) / 4) if is_round else (2, x, y, w, h, CORNER * w)]
            rows += [(0, x, y, 2 * r, 2 * r, r) for x, y, r in disks[n]]
            self.shapes[i, :len(rows)] = torch.tensor(rows)
        self.shapes = self.shapes.to(device)

    def __len__(self):
        return len(self.names)

    def batch(self, i, res, augment=False):
        """Images (n, 3, res, res) in [0, 1] and shapes in their pixels: class, x, y, width, height."""
        dev, n = self.photos.device, len(i)
        rand = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(n, *s, device=dev)
        shapes = self.shapes[i]
        M = torch.eye(2, device=dev).repeat(n, 1, 1) * res / SIZE        # photo pixels to output pixels
        shift = torch.full((n, 2), res / 2, device=dev)
        if augment:
            quarter = torch.randint(4, (n,), device=dev) * math.pi / 2
            free = torch.where(rand(0, 1) < 0.2, rand(-1, 1) * math.pi / 4, rand(-1, 1) * math.pi / 15)
            angle, flip = quarter + free, 1 - 2 * (rand(0, 1) < 0.5).float()
            cos, sin = angle.cos(), angle.sin()
            turn = torch.stack([torch.stack([cos * flip, -sin], 1), torch.stack([sin * flip, cos], 1)], 1)
            tilt = torch.eye(2, device=dev) + rand(-0.04, 0.04, 2, 2)
            M = M @ tilt @ turn * rand(math.log(0.45), math.log(1.35)).exp()[:, None, None]
            shift = shift + rand(-0.15, 0.15, 2) * res

        fine = 2 * res                                                  # sample finely, then average
        u = (torch.arange(fine, device=dev) + 0.5) / 2
        out = torch.stack(torch.meshgrid(u, u, indexing="xy"), -1).view(1, -1, 2)
        photo_xy = ((out - shift[:, None]) @ torch.linalg.inv(M).mT + SIZE / 2).view(n, fine, fine, 2)
        if augment:
            shapes, photo_xy, rim = self.lose_disk(shapes, photo_xy, rand)
        photos = self.photos[i].permute(0, 3, 1, 2).float() / 255
        img = F.grid_sample(photos, photo_xy * 2 / SIZE - 1, align_corners=False)
        if augment:
            img = img + rim
            img = self.new_background(img, photo_xy, shapes[:, 0], rand)
        img = F.avg_pool2d(img, 2)
        if augment:
            img = colours(img, rand)

        cls, xy, wh, corner = shapes.split([1, 2, 2, 1], 2)
        xy = (xy - SIZE / 2) @ M.mT + shift[:, None]
        # Half width of the warped shape: its inner rectangle, plus its corner circle.
        half = (wh / 2 - corner) @ M.abs().mT + corner * M.norm(dim=2)[:, None]
        lo, hi = (xy - half).clamp(0, res), (xy + half).clamp(0, res)
        seen = ((hi - lo) / (2 * half)).prod(2, keepdim=True)
        cls = torch.where(seen > 0.5, cls, -1)
        return img, torch.cat([cls, (lo + hi) / 2, hi - lo], 2)

    @staticmethod
    def lose_disk(shapes, photo_xy, rand):
        """Take one disk off in a third of the images. Its print, often with a bright broken rim, is not a disk."""
        n, res = len(shapes), photo_xy.shape[1]
        row = torch.where(shapes[..., 0] == 0, rand(0, 1, shapes.shape[1]), -1).argmax(1)
        disk = shapes[torch.arange(n), row]
        lost = (disk[:, 0] == 0) & (rand(0, 1) < 1 / 3)
        shapes = shapes.clone()
        shapes[torch.arange(n)[lost.cpu()], row[lost], 0] = -1
        centre, r = disk[:, None, None, 1:3], disk[:, None, None, 3:4] / 2
        away = photo_xy - centre
        d = away.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        hole = (d < 1.12 * r) & lost[:, None, None, None]
        photo_xy = torch.where(hole, centre + away / d * (2.4 * r - d), photo_xy)      # mirror the agar around it
        width, size = rand(0.03, 0.15, 1, 1, 1), rand(0.75, 1, 1, 1, 1)
        ring = (1 - ((d / r - size) / width).abs()).clamp(0, 1)
        speckle = F.interpolate(rand(-1, 1, 1, res // 5, res // 5), res, mode="bilinear").permute(0, 2, 3, 1)
        rim = ring * (speckle + rand(-0.3, 0.7, 1, 1, 1)).clamp(0, 1) * rand(-0.2, 0.7, 1, 1, 1) * hole
        return shapes, photo_xy, rim.permute(0, 3, 1, 2)

    @staticmethod
    def new_background(img, photo_xy, dish, rand):
        """Replace what lies outside the dish in half of the images: the photos all have a dark cloth."""
        _, x, y, w, h, corner = (a[:, None, None] for a in dish.T)
        dx, dy = ((photo_xy[..., k] - c).abs() - s / 2 + corner for k, c, s in ((0, x, w), (1, y, h)))
        distance = torch.hypot(dx.clamp(min=0), dy.clamp(min=0)) - corner      # to the edge of the dish
        outside = ((distance - 0.02 * w) / 4).clamp(0, 1)[:, None]
        res = img.shape[-1]
        paint = rand(0, 1, 3, 1, 1)
        for cells, strength in ((3, 0.4), (40, 0.15), (300, 0.1)):              # light, stains, grain
            noise = rand(-1, 1, 1, cells, cells) * rand(0, strength, 1, 1, 1)
            paint = paint + F.interpolate(noise, res, mode="bilinear")
        keep = rand(0, 0.5, 1, 1, 1) * (rand(0, 1, 1, 1, 1) < 0.5)
        new = keep * img + (1 - keep) * paint.clamp(0, 1)
        return torch.where(rand(0, 1, 1, 1, 1) < 0.5, img + outside * (new - img), img)


def colours(img, rand):
    img = img.clamp(1e-4, 1) ** rand(math.log(0.6), math.log(1.6), 1, 1, 1).exp()
    img = img * rand(0.6, 1.7, 1, 1, 1) * rand(0.85, 1.15, 3, 1, 1)
    grey = img.mean(1, keepdim=True)
    img = grey + (img - grey) * rand(0.3, 1.6, 1, 1, 1)
    light = F.interpolate(rand(-0.15, 0.15, 1, 2, 2), img.shape[-1], mode="bilinear", align_corners=True)
    img = img + light
    blur = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, 1)
    img = img + rand(-0.5, 1, 1, 1, 1) * (blur - img)                          # from sharpened to blurred
    return (img + torch.randn_like(img) * rand(0, 0.03, 1, 1, 1)).clamp(0, 1)
