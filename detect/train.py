"""Train the disk and dish detector. Example: python train.py --name nano_640 --size nano --res 640"""
import argparse, json, math, os, time

import torch
from timm.utils import ModelEmaV3

from evaluate import predict, score, summary
from model import Detector
from plates import Plates


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="/cluster/scratch/msayfiddinov/antibiogo_runs/detect")
    p.add_argument("--size", choices=["nano", "tiny"], default="nano")
    p.add_argument("--weights", default="/cluster/home/msayfiddinov/antibiogo_models/yolox/weights/yolox_{}.pth")
    p.add_argument("--res", type=int, default=640)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overfit", type=int, help="train and evaluate on this many plates, to test the code")
    return p.parse_args()


def main():
    a = parse()
    torch.manual_seed(a.seed)
    folder = f"{a.out}/{a.name}"
    os.makedirs(folder)                 # fails if the run exists, so nothing is overwritten
    json.dump(vars(a), open(f"{folder}/config.json", "w"), indent=1)
    train = Plates("train", limit=a.overfit)
    val = train if a.overfit else Plates("val")
    model = Detector(a.size, a.weights.format(a.size)).cuda()
    ema = ModelEmaV3(model, decay=0.999, use_warmup=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {len(train)} plates", flush=True)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([dict(params=decay, weight_decay=5e-4), dict(params=rest)], a.lr, momentum=0.9, nesterov=True)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.05 * steps), 0.02 + 0.49 * (1 + math.cos(math.pi * s / steps))))
    start = time.time()
    for epoch in range(a.epochs):
        model.train()
        total = 0
        for i in torch.randperm(len(train), device="cuda").split(a.batch)[:len(train) // a.batch]:
            img, shapes = train.batch(i, a.res, augment=not a.overfit)
            loss = model(img, shapes)["total_loss"]         # no autocast: 16 bits round the box positions
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
            opt.step()
            sched.step()
            ema.update(model, step=sched.last_epoch)
            total += loss.detach()
        if (epoch + 1) % max(1, a.epochs // 10) == 0:
            print(f"{epoch + 1:4d} loss {total / (len(train) // a.batch):.2f} {time.time() - start:.0f}s "
                  + summary(*score(predict(ema.module, val, a.res), val)), flush=True)
    torch.save(ema.module.state_dict(), f"{folder}/last.pt")        # the last weights: nothing is picked on val
    torch.save(predict(ema.module, val, a.res), f"{folder}/val_outputs.pt")


if __name__ == "__main__":
    main()
