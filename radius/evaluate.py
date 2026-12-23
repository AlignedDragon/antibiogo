"""Diameter error in mm. Usage: python evaluate.py preds1.npz preds2.npz ..."""
import sys

import numpy as np

EDGES_MM = [0, 4, 8, 12, 16, 20, 100]     # true zone radius


def metrics(err):
    a = np.abs(err)
    return {"mean": a.mean(), "median": np.median(a), **{f">{t}mm": 100 * (a > t).mean() for t in (1, 2, 3)}}


def plate_interval(err, plate, draws=1000):
    """95% range of the mean error, resampling whole plates."""
    _, plate = np.unique(plate, return_inverse=True)
    total, count = np.bincount(plate, np.abs(err)), np.bincount(plate)
    pick = np.random.default_rng(0).integers(len(count), size=(draws, len(count)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def line(name, err):
    m = metrics(err)
    return f"{name:34s}{len(err):6d}" + "".join(f"{v:9.2f}" for v in m.values())


if __name__ == "__main__":
    print(f"{'':34s}{'zones':>6s}" + "".join(f"{k:>9s}" for k in ("mean", "median", ">1mm %", ">2mm %", ">3mm %")))
    for path in sys.argv[1:]:
        d = np.load(path)
        err = 2 * (d["pred_mm"] - d["true_mm"])
        print(line(path.split("/")[-1][:-4], err) + "   95%% range %.2f-%.2f" % tuple(plate_interval(err, d["plate"])))
        for lo, hi in zip(EDGES_MM, EDGES_MM[1:]):
            m = (d["true_mm"] >= lo) & (d["true_mm"] < hi)
            if m.any():
                print(line(f"    radius {lo}-{hi} mm", err[m]))
