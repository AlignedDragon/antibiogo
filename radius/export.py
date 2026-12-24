"""Phone export in two steps, because PyTorch and TensorFlow live in separate environments.

  python export.py trace MODEL best.pt net.pkl        (PyTorch; MODEL as in train.py --model)
  python export.py tflite net.pkl net.tflite          (TensorFlow; also checks the outputs)
The TFLite model takes a (1, 256, 256, 3) crop in [0, 1] and returns the probabilities of the 181 radii.
"""
import pickle, sys

import numpy as np


def trace(name, weights, out):
    """Save the layers in order, with their weights, and the outputs for a few random images."""
    import torch
    from timm.layers import BatchNormAct2d
    from big import BigCNN
    from student import SmallCNN
    from targets import BINS

    class Tracer(torch.fx.Tracer):
        def is_leaf_module(self, m, _):
            return isinstance(m, BatchNormAct2d) or not list(m.children())

    model = SmallCNN(BINS) if name == "cnn" else BigCNN(name, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    net, scale = model, (0.0, 1.0)
    if name != "cnn":
        net, scale = model.net, (model.mean.flatten().numpy(), model.std.flatten().numpy())
        net.set_grad_checkpointing(False)
    modules, steps = dict(net.named_modules()), []
    for n in Tracer().trace(net).nodes:
        op, w = getattr(n.target, "__name__", n.target), {}
        if n.op == "call_module":
            m = modules[n.target]
            op, w = type(m).__name__, {k: v.numpy() for k, v in m.state_dict().items()}
            w |= {k: getattr(m, k) for k in ("stride", "padding", "groups", "eps") if hasattr(m, k)}
            w["act"] = type(getattr(m, "act", None)).__name__
        steps.append((n.name, op, [a.name if isinstance(a, torch.fx.Node) else a for a in n.args], w))
    x = torch.rand(8, 3, 256, 256, generator=torch.Generator().manual_seed(0))
    x = torch.nn.functional.avg_pool2d(x, 9, 1, 4) * torch.linspace(0.2, 1.8, 8)[:, None, None, None]
    with torch.no_grad():
        mean, std = (torch.tensor(v).reshape(-1, 1, 1) for v in scale)
        y = net((x - mean) / std).softmax(1).numpy()     # not model(x): that rounds to 16 bits
    pickle.dump(dict(steps=steps, scale=scale, x=x.permute(0, 2, 3, 1).numpy(), y=y), open(out, "wb"))


def layer(tf, op, a, w):
    """One traced step in TensorFlow. Images are (batch, height, width, channels) here."""
    acts = {"ReLU": tf.nn.relu, "Hardswish": lambda x: x * tf.nn.relu6(x + 3) / 6,
            **dict.fromkeys(("Identity", "DropPath", "NoneType"), tf.identity)}
    if op == "Conv2d":
        x, k = a[0], w["weight"].transpose(2, 3, 1, 0)
        (ph, pw), s = w["padding"], [1, *w["stride"], 1]
        if ph or pw:
            x = tf.pad(x, [[0, 0], [ph, ph], [pw, pw], [0, 0]])
        if w["groups"] == 1:
            x = tf.nn.conv2d(x, k, s, "VALID")
        else:
            assert k.shape[2] == 1 and k.shape[3] == w["groups"]
            x = tf.nn.depthwise_conv2d(x, k.transpose(0, 1, 3, 2), s, "VALID")
        return x + w["bias"] if "bias" in w else x
    if op in ("BatchNorm2d", "BatchNormAct2d"):
        g = w["weight"] / np.sqrt(w["running_var"] + w["eps"])
        return acts[w["act"]](a[0] * g + (w["bias"] - w["running_mean"] * g))
    if op == "ZeroPad2d":
        left, right, top, bottom = w["padding"]
        return tf.pad(a[0], [[0, 0], [top, bottom], [left, right], [0, 0]])
    if op == "Linear":
        return tf.matmul(a[0], w["weight"].T) + w["bias"]
    if op in acts:
        return acts[op](a[0])
    return {"add": lambda: a[0] + a[1], "sub": lambda: a[0] - a[1], "mul": lambda: a[0] * a[1],
            "relu": lambda: tf.nn.relu(a[0]), "hardsigmoid": lambda: tf.nn.relu6(a[0] + 3) / 6,
            "mean": lambda: tf.reduce_mean(a[0], [1, 2], keepdims=True), "amax": lambda: tf.reduce_max(a[0], [1, 2]),
            "AdaptiveAvgPool2d": lambda: tf.reduce_mean(a[0], [1, 2], keepdims=True),
            "Flatten": lambda: tf.reshape(a[0], [1, a[0].shape[-1]])}[op]()


def tflite(net, out):
    import tensorflow as tf
    net = pickle.load(open(net, "rb"))

    @tf.function(input_signature=[tf.TensorSpec((1, 256, 256, 3))])
    def run(x):
        done, mean, std = {}, *net["scale"]
        for name, op, args, w in net["steps"]:
            if op == "x":
                y = (x - mean) / std
            elif op == "output":
                return tf.nn.softmax(done[args[0]])
            else:
                y = layer(tf, op, [done.get(a, a) if isinstance(a, str) else a for a in args], w)
            done[name] = y

    converter = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()])
    open(out, "wb").write(converter.convert())
    phone = tf.lite.Interpreter(out)
    phone.allocate_tensors()
    i, o = phone.get_input_details()[0]["index"], phone.get_output_details()[0]["index"]
    worst = 0
    for x, y in zip(net["x"], net["y"]):
        phone.set_tensor(i, x[None])
        phone.invoke()
        worst = max(worst, np.abs(phone.get_tensor(o)[0] - y).max())
    print(f"{out}: {len(open(out, 'rb').read()) / 1e6:.1f} MB, largest difference in probability {worst:.1e}")


if __name__ == "__main__":
    {"trace": trace, "tflite": tflite}[sys.argv[1]](*sys.argv[2:])
