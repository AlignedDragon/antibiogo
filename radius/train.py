"""Train one model. Example: python train.py --name B_s0"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn.functional as F
from timm.utils import ModelEmaV3

from big import BigCNN
from data import MM, NOISE, SHIFT, Zones
from evaluate import metrics
from student import SmallCNN
from targets import BINS, distill_loss, gaussian_nll, readouts, target

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULTS = {"cnn": dict(epochs=150, batch=128, lr=3e-3, wd=0.01),
            "big": dict(epochs=20, batch=32, lr=3e-4, wd=0.05)}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="/cluster/scratch/msayfiddinov/antibiogo_runs")
    p.add_argument("--model", default="cnn", help="cnn, or the name of a timm model")
    p.add_argument("--res", type=int, default=256, help="input pixels; the crop always covers the same area")
    p.add_argument("--output", choices=["gaussian", "bins"], default="bins")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, help="default: see DEFAULTS, as for batch, lr and wd")
    p.add_argument("--batch", type=int)
    p.add_argument("--stop", type=int, help="end after this many epochs, without changing the schedule")
    p.add_argument("--drop-path", type=float, default=0.2, help="timm models only")
    p.add_argument("--lr", type=float)
    p.add_argument("--wd", type=float)
    p.add_argument("--noise", type=float, default=NOISE, help="relative error of the disk size")
    p.add_argument("--shift", type=float, default=SHIFT, help="error of the disk centre, crop pixels")
    p.add_argument("--label", choices=["true", "visible"], default="true",
                   help="with a wrong disk size: predict the true radius, or the one seen in the crop")
    p.add_argument("--teacher", help="file from teacher.py: learn from these outputs too, on the same crops")
    p.add_argument("--legacy", action="store_true", help="old setup: unscaled crops, no augmentation")
    p.add_argument("--limit", type=int, help="use only this many plates (for tests)")
    p.add_argument("--overfit", type=int, help="train and evaluate on this many zones, to test the code")
    a = p.parse_args()
    for k, v in DEFAULTS.get(a.model, DEFAULTS["big"]).items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.overfit:
        a.teacher = None                # its outputs belong to the whole training set
    if a.output == "gaussian" and a.model != "cnn":
        p.error("--output gaussian works only with --model cnn")
    if a.teacher and (a.legacy or a.label == "visible" or a.output == "gaussian"):
        p.error("--teacher needs scaled crops, true labels and bins, like the teacher itself")
    return a


@torch.no_grad()
def predict(model, zones, a, noisy=False):
    """Model output for every zone."""
    model.eval()
    gen = torch.Generator(zones.r.device).manual_seed(0)
    mistakes = dict(noise=a.noise, shift=a.shift) if noisy else {}
    return torch.cat([model(zones.crops(i, a.res, disk_norm=not a.legacy, gen=gen, **mistakes)[0])
                      for i in torch.arange(len(zones), device=zones.r.device).split(a.batch)])


def radius_mm(out, zones, a):
    """Radius in mm, for each readout."""
    mm = 3 / zones.disk if a.legacy else MM
    return {k: (r * mm).cpu().numpy() for k, r in readouts(out).items()}


def main():
    a = parse()
    torch.manual_seed(a.seed)
    folder = f"{a.out}/{a.name}"
    os.makedirs(folder)                 # fails if the run exists, so nothing is overwritten
    json.dump(vars(a), open(f"{folder}/config.json", "w"), indent=1)
    train, val = Zones("train", DEVICE, a.limit), Zones("val", DEVICE, a.limit)
    if a.overfit:
        train.keep(a.overfit)
        val = train
    a.batch = min(a.batch, len(train))
    true_mm = (val.r * 3 / val.disk).cpu().numpy()

    big = a.model != "cnn"
    model = BigCNN(a.model, a.drop_path) if big else SmallCNN(2 if a.output == "gaussian" else BINS)
    if big:
        model.net.set_grad_checkpointing()      # slower, but fits a 32 GB GPU
    model.to(DEVICE)
    ema = ModelEmaV3(model, decay=0.999, use_warmup=True) if big else None
    final = ema.module if big else model        # the model we evaluate and save
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M trained parameters", flush=True)
    opt = torch.optim.AdamW(model.groups(a.lr, a.wd) if big else model.parameters(), a.lr, weight_decay=a.wd)
    steps = a.epochs * (len(train) // a.batch)
    warmup = 0.05 * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))

    mistakes = {} if a.overfit or a.legacy else dict(augment=True, noise=a.noise, shift=a.shift)
    if a.teacher:
        views = torch.load(a.teacher, map_location=DEVICE)
        assert views["keys"] == train.keys and (views["noise"], views["shift"]) == (a.noise, a.shift)
        view_order = torch.randperm(len(views["draws"])).tolist()
    best, start = float("inf"), time.time()
    for epoch in range(a.stop or a.epochs):
        model.train()
        total = 0
        batches = torch.randperm(len(train), device=DEVICE).split(a.batch)[:len(train) // a.batch]
        if a.teacher:
            view = view_order[epoch % len(view_order)]
            draws, teacher = views["draws"][view], views["logits"][view]
        for i in batches:
            img, true, visible = train.crops(i, a.res, disk_norm=not a.legacy, **mistakes,
                                             draws=draws[:, i] if a.teacher else None)
            r = true if a.label == "true" else visible
            out = model(img)
            if a.teacher:
                loss = distill_loss(out, teacher[i].float(), target(r))
            else:
                loss = gaussian_nll(out, r) if a.output == "gaussian" else F.cross_entropy(out, target(r))
            opt.zero_grad()
            loss.backward()
            if big:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if big:
                ema.update(model, step=sched.last_epoch)
            total += loss.detach()
        pred = radius_mm(predict(final, val, a), val, a)
        errors = {k: metrics(2 * (v - true_mm)) for k, v in pred.items()}
        mean = min(e["mean"] for e in errors.values())
        print(f"{epoch:4d} loss {total / len(batches):.3f} " + " ".join(
            f"{k} {e['mean']:.3f}/{e['median']:.3f}" for k, e in errors.items()) + f" {time.time() - start:.0f}s", flush=True)
        if mean < best:
            best = mean
            torch.save(final.state_dict(), f"{folder}/best.pt")

    final.load_state_dict(torch.load(f"{folder}/best.pt"))
    plate = np.array([k.split("_")[0] for k in val.keys])
    for tag, noisy in (("clean", False), ("noisy", True)):
        out = predict(final, val, a, noisy)
        np.save(f"{folder}/{tag}_outputs.npy", out.cpu().numpy())
        for k, v in radius_mm(out, val, a).items():
            np.savez(f"{folder}/{a.name}_{tag}_{k}.npz", pred_mm=v, true_mm=true_mm, plate=plate, key=val.keys)


if __name__ == "__main__":
    main()
