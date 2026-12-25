"""From a PyTorch model to a TFLite file, through a list of layers: the two frameworks live in separate environments."""
import numpy as np


def steps(net):
    """The model's layers in order: name, operation, inputs and weights."""
    import torch
    from timm.layers import BatchNormAct2d

    class Tracer(torch.fx.Tracer):
        def is_leaf_module(self, m, _):
            return isinstance(m, BatchNormAct2d) or not list(m.children())

    def names(a):
        if isinstance(a, (list, tuple)):            # as plain lists: TensorFlow's environment has no torch
            return [names(b) for b in a]
        return a.name if isinstance(a, torch.fx.Node) else a

    modules, found = dict(net.named_modules()), []
    for n in Tracer().trace(net).nodes:
        op, w = getattr(n.target, "__name__", n.target), {}
        if n.op == "call_module":
            m = modules[n.target]
            op, w = type(m).__name__, {k: v.numpy() for k, v in m.state_dict().items()}
            w |= {k: getattr(m, k) for k in ("stride", "padding", "groups", "eps", "kernel_size") if hasattr(m, k)}
            w["act"] = type(getattr(m, "act", None)).__name__
        found.append((n.name, op, names(n.args), w))
    return found


def layer(tf, op, a, w):
    """One layer in TensorFlow. Images are (batch, height, width, channels) here."""
    acts = {"ReLU": tf.nn.relu, "Hardswish": lambda x: x * tf.nn.relu6(x + 3) / 6, "SiLU": lambda x: x * tf.sigmoid(x),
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
            "Flatten": lambda: tf.reshape(a[0], [1, a[0].shape[-1]]),
            "getitem": lambda: a[0][:, a[1][1], a[1][2]],       # x[..., rows, columns] of a channels-first image
            "cat": lambda: tf.concat(a[0], 3),
            "Upsample": lambda: tf.image.resize(a[0], [2 * s for s in a[0].shape[1:3]], "nearest"),
            # Same size: stride 1, half a kernel of padding.
            "MaxPool2d": lambda: tf.nn.max_pool2d(a[0], w["kernel_size"], 1, "SAME")}[op]()


def play(tf, steps, x):
    """Run the layers on x; returns what the model returned."""
    done = {}

    def look(a):
        if isinstance(a, list):
            return [look(b) for b in a]
        return done.get(a, a) if isinstance(a, str) else a

    for name, op, args, w in steps:
        if op == "output":
            return look(args[0])
        done[name] = x if op == "x" else layer(tf, op, look(args), w)


def convert(tf, model, res, out):
    """Write a TFLite file for photos of (1, res, res, 3); returns it as a function of one photo."""
    run = tf.function(model, input_signature=[tf.TensorSpec((1, res, res, 3), name="x")])
    converter = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()])
    with open(out, "wb") as f:
        f.write(converter.convert())
    phone = tf.lite.Interpreter(out)
    phone.allocate_tensors()
    i, o = phone.get_input_details()[0]["index"], phone.get_output_details()[0]["index"]

    def predict(photo):
        phone.set_tensor(i, photo[None])
        phone.invoke()
        return phone.get_tensor(o)[0]
    return predict
