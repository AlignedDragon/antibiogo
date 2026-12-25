"""Phone export in two steps, like radius/export.py.

  python export.py trace nano 416 last.pt net.pkl     (PyTorch)
  python export.py tflite net.pkl net.tflite          (TensorFlow; also checks the outputs)
The TFLite model takes a (1, res, res, 3) photo in [0, 1] and returns (1, places, 8): x, y, width and height in
input pixels, the score of any object, and those of disk, round dish and rectangular dish. See read() in model.py.
Run it on the phone's processor: in 16 bits, as on its GPU, 2 of the 326 validation plates fail.
"""
import importlib.util, os, pickle, sys

import numpy as np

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
    traced = torch.fx.symbolic_trace(Maps(model.net))
    modules, steps = dict(traced.named_modules()), []

    def names(a):
        if isinstance(a, (list, tuple)):            # as plain lists: TensorFlow's environment has no torch
            return [names(b) for b in a]
        return a.name if isinstance(a, torch.fx.Node) else a

    for n in traced.graph.nodes:
        op, w = getattr(n.target, "__name__", n.target), {}
        if n.op == "call_module":
            m = modules[n.target]
            op, w = type(m).__name__, {k: v.numpy() for k, v in m.state_dict().items()}
            w |= {k: getattr(m, k) for k in ("stride", "padding", "groups", "eps", "kernel_size") if hasattr(m, k)}
            w["act"] = "NoneType"
        steps.append((n.name, op, names(n.args), w))
    x = Plates("train", "cpu", 8).batch(torch.arange(8), int(res))[0]
    with torch.no_grad():
        y = model(x).numpy()
    pickle.dump(dict(steps=steps, x=x.permute(0, 2, 3, 1).numpy(), y=y), open(out, "wb"))


def tflite(net, out):
    import tensorflow as tf
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "radius", "export.py")
    spec = importlib.util.spec_from_file_location("radius_export", path)
    radius = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(radius)
    net = pickle.load(open(net, "rb"))
    res = net["x"].shape[1]

    def layer(op, a, w):
        if op == "SiLU":
            return a[0] * tf.sigmoid(a[0])
        if op == "getitem":                         # x[..., rows, columns] of a channels-first image
            return a[0][:, a[1][1], a[1][2]]
        if op == "cat":
            return tf.concat(a[0], 3)
        if op == "Upsample":
            return tf.image.resize(a[0], [2 * s for s in a[0].shape[1:3]], "nearest")
        if op == "MaxPool2d":                       # same size: stride 1, half a kernel of padding
            return tf.nn.max_pool2d(a[0], w["kernel_size"], 1, "SAME")
        return radius.layer(tf, op, a, w)

    def boxes(y, stride):
        side = res // stride
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).astype("float32")
        y = tf.concat([(y[..., :2] + grid) * stride, tf.exp(y[..., 2:4]) * stride, tf.sigmoid(y[..., 4:])], 3)
        return tf.reshape(y, [1, side * side, 8])

    @tf.function(input_signature=[tf.TensorSpec((1, res, res, 3))])
    def run(x):
        done = {}
        look = lambda a: done.get(a, a) if isinstance(a, str) else [look(b) for b in a] if isinstance(a, list) else a
        for name, op, args, w in net["steps"]:
            if op == "x":
                done[name] = tf.reverse(x, [3]) * 255
            elif op == "output":
                return tf.concat([boxes(y, s) for y, s in zip(look(args[0]), STRIDES)], 1)
            else:
                done[name] = layer(op, look(args), w)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()])
    open(out, "wb").write(converter.convert())
    phone = tf.lite.Interpreter(out)
    phone.allocate_tensors()
    i, o = phone.get_input_details()[0]["index"], phone.get_output_details()[0]["index"]
    box, prob = 0, 0
    for x, y in zip(net["x"], net["y"]):
        phone.set_tensor(i, x[None])
        phone.invoke()
        diff = np.abs(phone.get_tensor(o)[0] - y)
        sure = y[:, 4] * y[:, 5:].max(1) > 0.1      # empty places have meaningless boxes
        box, prob = max(box, diff[sure, :4].max()), max(prob, diff[:, 4:].max())
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, largest difference {box:.1e} pixels and {prob:.1e} in score")


if __name__ == "__main__":
    {"trace": trace, "tflite": tflite}[sys.argv[1]](*sys.argv[2:])
