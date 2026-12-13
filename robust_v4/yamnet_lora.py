"""YAMNet's network rebuilt in plain TensorFlow, so LoRA adapters can be added and trained.

The weights come straight from the TF Hub YAMNet saved in tfhub_cache/. The input is one
log-mel patch (96 frames x 64 mel bands, 0.96 s), the output is YAMNet's 1024-number embedding.

LoRA: on chosen layers, the 1x1 ("pointwise") convolution W gets a small trainable add-on,
    W x  ->  W x + (alpha / rank) * B(A(x)),   A: Cin x rank,  B: rank x Cout,  B starts at 0,
so training starts from exactly the original YAMNet. YAMNet's own weights never change.
After training, merge() folds the add-on into W, giving a plain YAMNet with new numbers.
"""
import numpy as np
import tensorflow as tf

# (stride, filters) for YAMNet's 14 layers; layer 1 is a normal 3x3 conv, 2-14 are separable.
LAYERS = [(2, 32), (1, 64), (2, 128), (1, 128), (2, 256), (1, 256), (2, 512),
          (1, 512), (1, 512), (1, 512), (1, 512), (1, 512), (2, 1024), (1, 1024)]
BN_EPS = 1e-4


def load_weights(ckpt):
    """Read YAMNet's numbers from the saved model, in network order."""
    r = tf.train.load_checkpoint(ckpt)
    get = lambda i, k: r.get_tensor(f"_yamnet/layer_with_weights-{i}/{k}/.ATTRIBUTES/VARIABLE_VALUE")
    bn = lambda i: (get(i, "beta"), get(i, "moving_mean"), get(i, "moving_variance"))
    w = {"conv1": get(0, "kernel"), "bn1": bn(1), "sep": []}
    i = 2
    for _ in LAYERS[1:]:
        w["sep"].append({"dw": get(i, "depthwise_kernel"), "bn_dw": bn(i + 1),
                         "pw": get(i + 2, "kernel"), "bn_pw": bn(i + 3)})
        i += 4
    return w


def _bn(x, p):
    beta, mean, var = p
    return (x - mean) * tf.math.rsqrt(var + BN_EPS) + beta


class YamnetLoRA(tf.Module):
    def __init__(self, weights, lora_layers=(), rank=8, alpha=16.0, seed=0):
        super().__init__()
        c = lambda a: tf.constant(a, tf.float32)
        self.w = {"conv1": c(weights["conv1"]), "bn1": [c(a) for a in weights["bn1"]],
                  "sep": [{k: (c(v) if not isinstance(v, tuple) else [c(a) for a in v])
                           for k, v in s.items()} for s in weights["sep"]]}
        self.lora_layers = tuple(lora_layers)          # YAMNet layer numbers, 2..14
        self.scale = alpha / rank
        rng = np.random.default_rng(seed)
        self.A, self.B = {}, {}
        for L in self.lora_layers:
            cin, cout = weights["sep"][L - 2]["pw"].shape[2:]
            self.A[L] = tf.Variable(rng.normal(0, 1 / np.sqrt(cin), (cin, rank)).astype(np.float32),
                                    name=f"lora_A_{L}")
            self.B[L] = tf.Variable(np.zeros((rank, cout), np.float32), name=f"lora_B_{L}")

    @property
    def lora_vars(self):
        return [v for L in self.lora_layers for v in (self.A[L], self.B[L])]

    def run(self, x, start=1, stop=14):
        """Run layers start..stop. Layer 1 takes patches (N, 96, 64); others take feature maps."""
        if start == 1:
            x = tf.reshape(x, (-1, 96, 64, 1))
            x = tf.nn.conv2d(x, self.w["conv1"], 2, "SAME")
            x = tf.nn.relu(_bn(x, self.w["bn1"]))
            start = 2
        for L in range(start, stop + 1):
            s = self.w["sep"][L - 2]
            stride = LAYERS[L - 1][0]
            x = tf.nn.depthwise_conv2d(x, s["dw"], [1, stride, stride, 1], "SAME")
            x = tf.nn.relu(_bn(x, s["bn_dw"]))
            y = tf.nn.conv2d(x, s["pw"], 1, "SAME")
            if L in self.A:
                y = y + self.scale * tf.matmul(tf.matmul(x, self.A[L]), self.B[L])
            x = tf.nn.relu(_bn(y, s["bn_pw"]))
        return x

    def embed(self, x, start=1):
        return tf.reduce_mean(self.run(x, start=start), axis=[1, 2])

    def merged_pointwise(self):
        """{layer: new 1x1 kernel} with the LoRA add-on folded in."""
        out = {}
        for L in self.lora_layers:
            W = self.w["sep"][L - 2]["pw"].numpy()
            d = self.scale * (self.A[L].numpy() @ self.B[L].numpy())
            out[L] = (W + d[None, None]).astype(np.float32)
        return out


def embed_batched(model, patches, start=1, batch=512):
    out = []
    for i in range(0, len(patches), batch):
        out.append(model.embed(tf.constant(patches[i:i + batch], tf.float32), start=start).numpy())
    return np.concatenate(out) if out else np.zeros((0, 1024), np.float32)


def features_batched(model, patches, stop, batch=512):
    """Frozen part of the network (layers 1..stop), computed once and cached."""
    out = []
    for i in range(0, len(patches), batch):
        out.append(model.run(tf.constant(patches[i:i + batch], tf.float32), 1, stop).numpy()
                   .astype(np.float16))
    return np.concatenate(out)
