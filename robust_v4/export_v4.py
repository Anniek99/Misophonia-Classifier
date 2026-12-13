"""Export the version 4 model for the Pi.
    python export_v4.py runs/r4 lora_own
Writes into the repo's device_model/:
    yamnet_lora.tflite   YAMNet with the LoRA add-ons folded into its weights (same input/output
                         as yamnet_embed.tflite: 15600 samples in, 1024 numbers out)
    trigger_head.npz     the "is it a trigger?" classifier that reads yamnet_lora's numbers
yamnet_embed.tflite and head.npz (version 3, "which trigger?") stay exactly as they were."""
import json
import os
import shutil
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as EX  # noqa: E402
import yamnet_lora as YL  # noqa: E402

sys.path.insert(0, EX.REPO)
import train_device_model as TD  # noqa: E402

run, headname = sys.argv[1], sys.argv[2]
out = os.path.join(EX.REPO, "device_model")
L = dict(np.load(os.path.join(run, "lora.npz")))
layers = [int(x) for x in L["layers"]]
rank = L[f"A{layers[0]}"].shape[1]
w = YL.load_weights(EX.HUB + "/variables/variables")
model = YL.YamnetLoRA(w, lora_layers=layers, rank=rank, alpha=2.0 * rank)
for l in layers:
    model.A[l].assign(L[f"A{l}"])
    model.B[l].assign(L[f"B{l}"])
merged = model.merged_pointwise()

hub = tf.saved_model.load(EX.HUB)
for l, k in merged.items():
    var = getattr(hub._yamnet, f"layer_with_weights-{4 * l - 4}").kernel
    assert tuple(var.shape) == k.shape, (l, var.shape, k.shape)
    var.assign(k)

# check: the changed Google YAMNet now gives the same numbers as the LoRA model
rng = np.random.default_rng(1)
x = (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)
_, e_hub, lm = hub(x)
lm = lm.numpy()
P = np.stack([lm[i * 48:i * 48 + 96] for i in range((len(lm) - 96) // 48 + 1)])
e_lora = YL.embed_batched(model, P)
print("merged vs LoRA max difference:", float(np.abs(e_hub.numpy() - e_lora).max()))

tfl = os.path.join(out, "yamnet_lora.tflite")
TD.export_tflite(hub, tfl)
it = tf.lite.Interpreter(model_path=tfl)
it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], x[:15600])
it.invoke()
e_tfl = it.get_tensor(it.get_output_details()[0]["index"])
print("tflite vs LoRA max difference:", float(np.abs(e_tfl - e_lora[0]).max()))
head = dict(np.load(os.path.join(run, headname + ".npz")))
np.savez(os.path.join(out, "trigger_head.npz"), **head)
print("saved", tfl, os.path.join(out, "trigger_head.npz"))
