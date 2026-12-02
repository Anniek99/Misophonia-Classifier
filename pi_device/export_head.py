"""
export_head.py  --  Turn finetuned_model/head.keras into plain numpy weights.

The detector runs the small classifier head in numpy, so the device never needs
Keras to load it. This script needs h5py and numpy only. No TensorFlow.

Run:
    python export_head.py
    python export_head.py --model-dir finetuned_model --verify

Writes head_weights.npz (W1, b1, W2, b2) next to head.keras.
"""

import argparse
import io
import os
import sys
import zipfile

import numpy as np

EMBEDDING_SIZE = 1024   # YAMNet embedding width, the head's input


def read_weight_arrays(keras_path):
    """Return every model weight array in the .keras file as (h5 path, array).

    The file also holds the optimizer's training state (Adam keeps two arrays shaped
    like each weight). Those aren't part of the model, so they're skipped.
    """
    import h5py
    with zipfile.ZipFile(keras_path) as z:
        name = next((n for n in z.namelist() if n.endswith("model.weights.h5")), None)
        if name is None:
            sys.exit(f"{keras_path} has no model.weights.h5 inside. Is it a .keras file?")
        raw = z.read(name)
    arrays = []
    with h5py.File(io.BytesIO(raw), "r") as f:
        def visit(path, obj):
            if "optimizer" in path.split("/")[0].lower():
                return
            if isinstance(obj, h5py.Dataset) and obj.ndim in (1, 2):
                arrays.append((path, np.array(obj, dtype=np.float32)))
        f.visititems(visit)
    return arrays


def find_dense_chain(arrays):
    """Pick out the two Dense layers by shape, so layer names and Keras versions don't matter.

    First kernel has 1024 rows. The next kernel's row count equals the first one's
    column count. Each bias sits in the same h5 group as its kernel.
    """
    def group(path):
        return path.rsplit("/", 1)[0]

    kernels = [(p, a) for p, a in arrays if a.ndim == 2]
    biases = [(p, a) for p, a in arrays if a.ndim == 1]

    def bias_for(kernel_path, width):
        same_group = [a for p, a in biases if group(p) == group(kernel_path) and a.shape[0] == width]
        if same_group:
            return same_group[0]
        any_match = [a for p, a in biases if a.shape[0] == width]
        if len(any_match) == 1:
            return any_match[0]
        sys.exit(f"Couldn't find the bias for {kernel_path}.")

    first = [(p, a) for p, a in kernels if a.shape[0] == EMBEDDING_SIZE]
    if len(first) != 1:
        sys.exit(f"Expected one kernel with {EMBEDDING_SIZE} rows, found {len(first)}.")
    p1, W1 = first[0]
    second = [(p, a) for p, a in kernels if p != p1 and a.shape[0] == W1.shape[1]]
    if len(second) != 1:
        sys.exit(f"Expected one kernel with {W1.shape[1]} rows after the first, found {len(second)}.")
    p2, W2 = second[0]
    return W1, bias_for(p1, W1.shape[1]), W2, bias_for(p2, W2.shape[1])


def head_logits(x, W1, b1, W2, b2):
    """The head in numpy: Dense(relu) then Dense. Dropout does nothing at inference."""
    return np.maximum(x @ W1 + b1, 0.0) @ W2 + b2


def export(model_dir, verify=False):
    keras_path = os.path.join(model_dir, "head.keras")
    classes_path = os.path.join(model_dir, "classes.txt")
    out_path = os.path.join(model_dir, "head_weights.npz")
    if not os.path.exists(keras_path):
        sys.exit(f"Missing {keras_path}")

    W1, b1, W2, b2 = find_dense_chain(read_weight_arrays(keras_path))

    if os.path.exists(classes_path):
        with open(classes_path) as f:
            classes = [line.strip() for line in f if line.strip()]
        if W2.shape[1] != len(classes):
            sys.exit(f"The head has {W2.shape[1]} outputs but classes.txt has {len(classes)} lines.")
    else:
        print(f"Warning: no {classes_path}, so the output width wasn't checked.")

    np.savez(out_path, W1=W1, b1=b1, W2=W2, b2=b2)
    print(f"Wrote {out_path}")
    print(f"   layer 1: {W1.shape[0]} -> {W1.shape[1]} (relu)")
    print(f"   layer 2: {W2.shape[0]} -> {W2.shape[1]} (logits)")

    if verify:
        try:
            import keras
        except ImportError:
            print("Skipped --verify: Keras isn't installed here.")
            return out_path
        model = keras.models.load_model(keras_path)
        x = np.random.default_rng(0).normal(size=(32, EMBEDDING_SIZE)).astype(np.float32)
        want = np.asarray(model(x, training=False))
        got = head_logits(x, W1, b1, W2, b2)
        worst = float(np.abs(want - got).max())
        print(f"   verify: biggest difference from Keras = {worst:.2e}")
        if worst > 1e-4:
            sys.exit("The numpy head doesn't match Keras. Don't use these weights.")
        print("   verify: OK, the numpy head matches Keras.")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="finetuned_model")
    ap.add_argument("--verify", action="store_true",
                    help="also load head.keras with Keras and compare outputs")
    args = ap.parse_args()
    export(args.model_dir, args.verify)


if __name__ == "__main__":
    main()
