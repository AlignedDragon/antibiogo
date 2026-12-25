"""Phone export in two steps, like radius/export.py.

  python export.py trace nano 640 last.pt net.pkl     (PyTorch)
  python export.py tflite net.pkl net.tflite          (TensorFlow; also checks the outputs)
The TFLite model takes a (1, res, res, 3) photo in [0, 1] and returns (1, places, 8): x, y, width and height in
input pixels, the score of any object, and those of disk, round dish and rectangular dish. See read() in model.py.
Run it on the phone's processor: in 16 bits, as on its GPU, 2 of the 326 validation plates fail.
"""
import os, pickle, sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "radius"))
from convert import convert, play, steps

STRIDES = 8, 16, 32


def trace(size, res, weights, out):
    import torch
    import torch.nn as nn
    from model import Detector
    from plates import Plates

    class Maps(nn.Module):
        """The network up to its three output maps: box, object and classes."""
        def __init__(self, net):
            super().__init__()
            self.backbone, self.head = net.backbone, net.head

        def forward(self, x):
            maps, h = [], self.head
            for k, y in enumerate(self.backbone(x)):
                y = h.stems[k](y)
                box = h.reg_convs[k](y)
                maps.append(torch.cat([h.reg_preds[k](box), h.obj_preds[k](box), h.cls_preds[k](h.cls_convs[k](y))], 1))
            return maps

    model = Detector(size)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    x = Plates("train", "cpu", 8).batch(torch.arange(8), int(res))[0]
    with torch.no_grad():
        y = model(x).numpy()
    with open(out, "wb") as f:
        pickle.dump(dict(steps=steps(Maps(model.net)), x=x.permute(0, 2, 3, 1).numpy(), y=y), f)


def tflite(net, out):
    import tensorflow as tf
    with open(net, "rb") as f:
        net = pickle.load(f)
    res = net["x"].shape[1]

    def boxes(y, stride):
        side = res // stride
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).astype("float32")
        y = tf.concat([(y[..., :2] + grid) * stride, tf.exp(y[..., 2:4]) * stride, tf.sigmoid(y[..., 4:])], 3)
        return tf.reshape(y, [1, side * side, 8])

    def model(x):
        maps = play(tf, net["steps"], tf.reverse(x, [3]) * 255)     # RGB in 0..1 to BGR in 0..255
        return tf.concat([boxes(y, s) for y, s in zip(maps, STRIDES)], 1)

    phone = convert(tf, model, res, out)
    box, prob = 0, 0
    for x, y in zip(net["x"], net["y"]):
        diff = np.abs(phone(x) - y)
        sure = y[:, 4] * y[:, 5:].max(1) > 0.1      # empty places have meaningless boxes
        box, prob = max(box, diff[sure, :4].max()), max(prob, diff[:, 4:].max())
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, largest difference {box:.1e} pixels and {prob:.1e} in score")
    assert box < 0.01 and prob < 1e-3, "the TFLite model does not match the PyTorch model"


if __name__ == "__main__":
    {"trace": trace, "tflite": tflite}[sys.argv[1]](*sys.argv[2:])
