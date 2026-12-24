"""Turning radii into training targets, and model outputs back into radii."""
import math

import torch
import torch.nn.functional as F

BINS = 181                              # one bin per pixel of radius, 1..181
SCALE = math.sqrt(2) * 255 / 4          # the repo's scaling of the two Gaussian outputs


def target(r):
    """Bin index of a radius in pixels."""
    return r.round().clamp(1, BINS).long() - 1


def gaussian_nll(out, r):
    """The repo's loss: outputs are a scaled mean and a scaled log sigma."""
    log_sigma = (4 * out[:, 1] - 3).clamp(-7, 1) + math.log(SCALE)
    return (log_sigma + 0.5 * ((r - (out[:, 0] + 1) * SCALE) / log_sigma.exp()) ** 2).mean()


def readouts(out):
    """Radius in pixels from the model output, one entry per way of reading it."""
    if out.shape[1] == 2:
        return {"mean": (out[:, 0] + 1) * SCALE}
    p = out.softmax(1)
    k = torch.arange(1, BINS + 1, device=out.device).float()
    return {"mean": p @ k, "median": (p.cumsum(1) < 0.5).sum(1) + 1.0, "peak": p.argmax(1) + 1.0}


def distill_loss(student, teacher, y, T=2.0, a=0.3):
    """Hinton et al.'s distillation: a is the weight of the true label, T softens both outputs."""
    soft = F.kl_div(F.log_softmax(student / T, 1), F.log_softmax(teacher / T, 1), reduction="batchmean", log_target=True)
    return a * F.cross_entropy(student, y) + (1 - a) * T * T * soft
