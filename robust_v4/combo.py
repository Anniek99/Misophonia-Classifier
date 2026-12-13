"""Combine: LoRA YAMNet for "is it a trigger?" + original YAMNet with the version 3 classifier
for "which trigger?". Layers 1-11 are shared, so on the Pi this costs about one YAMNet run plus
three extra layers.   python combo.py runs/r4 [runs/r3]"""
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as EX   # noqa: E402
import experiment2 as E2  # noqa: E402
import yamnet_lora as YL  # noqa: E402

run = sys.argv[1]
sets = {n: EX.load_set(n) for n in E2.EVAL if E2.have(n)}
w = YL.load_weights(EX.HUB + "/variables/variables")
base = YL.YamnetLoRA(w)
Eb = {n: E2.base_embed(base, n, sets[n]["P"]) for n in sets}
v3 = dict(np.load(os.path.join(EX.REPO, "device_model", "head.npz")))

L = dict(np.load(os.path.join(run, "lora.npz")))
layers = [int(x) for x in L["layers"]]
rank = L[f"A{layers[0]}"].shape[1]
model = YL.YamnetLoRA(w, lora_layers=layers, rank=rank, alpha=2.0 * rank)
for l in layers:
    model.A[l].assign(L[f"A{l}"])
    model.B[l].assign(L[f"B{l}"])
El = {n: YL.embed_batched(model, sets[n]["P"]) for n in sets}

for headname in ("lora_full", "lora_own"):
    p = os.path.join(run, headname + ".npz")
    if not os.path.exists(p):
        continue
    full = dict(np.load(p))
    print(f"\n=== 'trigger?' = LoRA + {headname};  'which?' = original YAMNet + version 3")
    hdr = ["thresh", "valFA", "ESC-FA", "house-FA", "talk-FA", "OVS-all", "OVS-snd", "mytest",
           "chew-new", "neutral/m"]
    print(" ".join(f"{h:>9}" for h in hdr))
    for th in E2.THRESH:
        r = {}

        def st(n):
            s = sets[n]
            Pk = EX.avg_by_src(EX.softmax_head(full, El[n]), s["src"])
            Wk = EX.avg_by_src(EX.softmax_head(v3, Eb[n]), s["src"])
            return Pk[:, :5].sum(1), Wk[:, :5].argmax(1)
        vfa = []
        for n in ("val_everyday", "val_household"):
            s, _ = st(n)
            vfa.append(s[sets[n]["y"] == 6] >= th)
        r["valFA"] = 100 * np.concatenate(vfa).mean()
        s, _ = st("test_everyday")
        esc = np.char.startswith(sets["test_everyday"]["src"].astype(str), "esc:")
        r["ESC-FA"], r["talk-FA"] = 100 * (s[esc] >= th).mean(), 100 * (s[~esc] >= th).mean()
        s, _ = st("test_household")
        r["house-FA"] = 100 * (s >= th).mean()
        for n, key in (("test_ovs", "OVS"), ("test_mytest", "mytest"), ("test_chew_fsd", "chew-new")):
            s, wch = st(n)
            y, loud = sets[n]["y"], sets[n]["loud"].astype(bool)
            ok = (s >= th) & (wch == y)
            if key == "OVS":
                r["OVS-all"], r["OVS-snd"] = 100 * ok.mean(), 100 * ok[loud].mean()
                per = {EX.CLASSES[c]: round(100 * ok[loud & (y == c)].mean()) for c in range(5)}
            else:
                r[key] = 100 * ok[loud].mean()
        s, _ = st("test_neutral")
        r["neutral/m"] = EX.onsets_per_min(s >= th, sets["test_neutral"]["src"])
        print(f"{th:>9.2f} " + " ".join(f"{r[h]:>9.1f}" for h in hdr[1:]) + f"   {per}")
