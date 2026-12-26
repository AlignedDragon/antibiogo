"""Save the teacher's outputs on random views of every training zone.

Example: python teacher.py views.pt --res 512 tf_efficientnetv2_xl.in21k=RUN/best.pt convnext_xxlarge.clip_laion2b_soup_ft_in12k=RUN/best.pt
Several models are averaged as probabilities. Students then train on exactly these crops (train.py --teacher).
"""
import argparse, json, os

import torch

from big import BigCNN
from data import NOISE, SHIFT, Zones


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("models", nargs="+", help="timm name=weights")
    p.add_argument("--views", type=int, default=30)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--noise", type=float, default=NOISE, help="as in train.py")
    p.add_argument("--shift", type=float, default=SHIFT, help="as in train.py")
    p.add_argument("--limit", type=int, help="use only this many plates (for tests)")
    a = p.parse_args()
    assert not os.path.exists(a.out)
    zones = Zones("train", limit=a.limit)
    models = []
    for m in a.models:
        name, weights = m.split("=")
        with open(f"{os.path.dirname(weights)}/config.json") as f:
            assert json.load(f)["res"] == a.res, f"{weights} was trained at another resolution"
        model = BigCNN(name, pretrained=False).cuda().eval()
        model.load_state_dict(torch.load(weights))
        models.append(model)

    gen = torch.Generator("cuda").manual_seed(0)
    draws, logits = [], []
    for view in range(a.views):
        d = zones.draw(len(zones), gen=gen)
        out = []
        for i in torch.arange(len(zones), device="cuda").split(a.batch):
            img = zones.crops(i, a.res, augment=True, noise=a.noise, shift=a.shift, draws=d[:, i])[0]
            out.append((sum(m(img).softmax(1) for m in models) / len(models)).clamp(min=1e-30).log().half())
        draws.append(d.cpu())
        logits.append(torch.cat(out).cpu())
        print(view, flush=True)
    torch.save(dict(draws=torch.stack(draws), logits=torch.stack(logits), keys=zones.keys, noise=a.noise,
                    shift=a.shift, models=a.models), a.out)


if __name__ == "__main__":
    main()
