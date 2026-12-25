"""Score a detector plate by plate. A plate is perfect if the dish, its shape and all disks are found, and nothing else."""
import numpy as np
import torch
from torchvision.ops import box_iou

from model import read


@torch.no_grad()
def predict(model, plates, res, batch=16):
    """Outputs with boxes in photo pixels (n, places, 8), in exact 32 bits as on a phone's processor."""
    torch.backends.cudnn.allow_tf32 = False         # the fast mode moves boxes by up to a pixel; it stays off afterwards
    model.eval()
    index = torch.arange(len(plates), device=plates.photos.device)
    out = torch.cat([model(plates.batch(i, res)[0]).float() for i in index.split(batch)])
    out[..., :4] *= plates.photos.shape[1] / res
    return out.cpu()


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
                         iou=box_iou(torch.tensor(dish[None, 1:5]), torch.tensor(shapes[:1, 1:5]), fmt="cxcywh").item()))
    return rows, np.array(matches)


def perfect(row):
    return not row["missed"] and not row["extra"] and row["shape_ok"] and row["iou"] > 0.9


def summary(rows, matches):
    get = lambda k: np.array([r[k] for r in rows])
    errors = np.abs(matches[:, 2:]) if len(matches) else np.full((1, 3), np.nan)
    shift, size, pooled = np.percentile(errors, [50, 99, 100], axis=0).T        # median, 99%, largest
    size, pooled = 100 * size, 100 * pooled
    return (f"perfect plates {sum(map(perfect, rows))}/{len(rows)}, disks missed {get('missed').sum()}/{get('disks').sum()}, "
            f"extra {get('extra').sum()}, wrong dish shape {(~get('shape_ok')).sum()}, dish overlap mean {get('iou').mean():.3f} "
            f"worst {get('iou').min():.3f}\n     centre error mm median {shift[0]:.2f} 99% {shift[1]:.2f} max {shift[2]:.2f}; "
            f"disk size error % median {size[0]:.1f} 99% {size[1]:.1f} max {size[2]:.1f}, "
            f"plate median {pooled[0]:.1f} / {pooled[1]:.1f} / {pooled[2]:.1f}")
