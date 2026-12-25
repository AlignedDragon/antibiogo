"""Phone export in two steps, because PyTorch and TensorFlow live in separate environments.

  python export.py trace MODEL best.pt net.pkl        (PyTorch; MODEL as in train.py --model)
  python export.py tflite net.pkl net.tflite          (TensorFlow; also checks the outputs)
The TFLite model takes a (1, res, res, 3) crop, with res as in training (256), in [0, 1]
and returns the probabilities of the 181 radii.
"""
import json, os, pickle, sys

import numpy as np

from convert import convert, play, steps


def trace(name, weights, out):
    """Save the layers in order, with their weights, and the outputs for a few random images."""
    import torch
    from big import BigCNN
    from student import SmallCNN
    from targets import BINS

    if name == "cnn":
        model = net = SmallCNN(BINS)
        mean, std = np.float32([0]), np.float32([1])
    else:
        model = BigCNN(name, pretrained=False)
        net, mean, std = model.net, model.mean.flatten().numpy(), model.std.flatten().numpy()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with open(os.path.join(os.path.dirname(weights), "config.json")) as f:
        res = json.load(f).get("res", 256)       # the first runs did not record it
    x = torch.rand(8, 3, res, res, generator=torch.Generator().manual_seed(0))
    x = torch.nn.functional.avg_pool2d(x, 9, 1, 4) * torch.linspace(0.2, 1.8, 8)[:, None, None, None]
    x = x.permute(0, 2, 3, 1).numpy()
    with torch.no_grad():
        scaled = torch.from_numpy((x - mean) / std).permute(0, 3, 1, 2)
        y = net(scaled).softmax(1).numpy()                  # not model(x): that rounds to 16 bits
    with open(out, "wb") as f:
        pickle.dump(dict(steps=steps(net), mean=mean, std=std, x=x, y=y), f)


def tflite(net, out):
    import tensorflow as tf
    with open(net, "rb") as f:
        net = pickle.load(f)
    model = lambda x: tf.nn.softmax(play(tf, net["steps"], (x - net["mean"]) / net["std"]))
    phone = convert(tf, model, net["x"].shape[1], out)
    worst = max(np.abs(phone(x) - y).max() for x, y in zip(net["x"], net["y"]))
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, largest difference in probability {worst:.1e}")
    assert worst < 1e-4, "the TFLite model does not match the PyTorch model"


if __name__ == "__main__":
    {"trace": trace, "tflite": tflite}[sys.argv[1]](*sys.argv[2:])
