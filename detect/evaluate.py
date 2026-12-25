"""Score a detector plate by plate. A plate is perfect if the dish, its shape and all disks are found, and nothing else."""
import numpy as np
import torch

from model import read


@torch.no_grad()
def predict(model, plates, res, batch=16):
    """Outputs with boxes in photo pixels (n, places, 8), in exact 32 bits as on a phone's processor."""
    torch.backends.cudnn.allow_tf32 = False         # the GPU's fast mode moves boxes by up to a pixel
    model.eval()
    index = torch.arange(len(plates), device=plates.photos.device)
    out = torch.cat([model(plates.batch(i, res)[0]).float() for i in index.split(batch)])
    out[..., :4] *= plates.photos.shape[1] / res
    return out.cpu()


def iou(a, b):
    """Two boxes as x, y, width, height."""
    lo, hi = np.maximum(a[:2] - a[2:] / 2, b[:2] - b[2:] / 2), np.minimum(a[:2] + a[2:] / 2, b[:2] + b[2:] / 2)
    both = np.prod(np.clip(hi - lo, 0, None))
    return both / (np.prod(a[2:]) + np.prod(b[2:]) - both)


def score(out, plates, threshold=0.5):
    """One row per plate, and one row per found disk: plate, true row, shift in mm, size error, pooled size error."""
    rows, matches = [], []
    for p, shapes in enumerate(plates.shapes.cpu().numpy()):
        dish, disks = (v.numpy() for v in read(out[p], threshold))
        true = shapes[shapes[:, 0] == 0][:, 1:]
        gap = np.hypot(*(disks[:, None, :2] - true[None, :, :2]).transpose(2, 0, 1))
        hit = gap < true[:, 2] / 4                              # centres within half a radius
        pooled = np.median(disks[:, 2]) if len(disks) else np.nan     # all disks of a plate are 6 mm wide
        for t in np.where(hit.any(0))[0]:
            d, r = gap[:, t].argmin(), true[t, 2] / 2
            matches.append((p, t, 3 * gap[d, t] / r, disks[d, 2] / r - 1, pooled / r - 1))
        rows.append(dict(plate=plates.names[p], disks=len(true), missed=int((~hit.any(0)).sum()),
                         extra=int((~hit.any(1)).sum()), shape_ok=bool(dish[0] == shapes[0, 0]),
                         iou=float(iou(dish[1:5], shapes[0, 1:5]))))
    return rows, np.array(matches)


def perfect(row):
    return not row["missed"] and not row["extra"] and row["shape_ok"] and row["iou"] > 0.9


def summary(rows, matches):
    get = lambda k: np.array([r[k] for r in rows])
    pct = lambda v, q: np.percentile(np.abs(v), q)
    shift, size, pooled = matches[:, 2:].T if len(matches) else np.full((3, 1), np.nan)
    return (f"perfect plates {sum(map(perfect, rows))}/{len(rows)}, disks missed {get('missed').sum()}/{get('disks').sum()}, "
            f"extra {get('extra').sum()}, wrong dish shape {(~get('shape_ok')).sum()}, dish overlap mean {get('iou').mean():.3f} "
            f"worst {get('iou').min():.3f}\n     centre error mm median {pct(shift, 50):.2f} 99% {pct(shift, 99):.2f} max {shift.max():.2f}; "
            f"disk size error % median {100 * pct(size, 50):.1f} 99% {100 * pct(size, 99):.1f} max {100 * pct(size, 100):.1f}, "
            f"plate median {100 * pct(pooled, 50):.1f} / {100 * pct(pooled, 99):.1f} / {100 * pct(pooled, 100):.1f}")
