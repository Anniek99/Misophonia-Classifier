"""Round 2: two-step decision ("is it a trigger?" then "which one?"), more data, LoRA vs frozen.

  python experiment2.py --extra train_fsd,train_sipping --lora-from 12 --rank 4 --epochs 4
"""
import argparse
import json
import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as EX  # noqa: E402
import yamnet_lora as YL  # noqa: E402

CACHE = EX.CACHE
CLASSES = EX.CLASSES
EVAL = ["val_everyday", "val_household", "test_everyday", "test_household", "test_ovs",
        "test_mytest", "test_chew_fsd", "test_neutral"]
THRESH = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]


def have(n):
    return os.path.exists(os.path.join(CACHE, n + ".npz"))


def base_embed(model, name, P):
    p = os.path.join(CACHE, f"emb_base_{name}.npy")
    if os.path.exists(p):
        return np.load(p)
    E = YL.embed_batched(model, P)
    np.save(p, E)
    return E


def which_head(E, y):
    m = y < 5
    return EX.fit_logreg(E[m], y[m], 1.0)


def two_step(full, which, E, src):
    Pk = EX.avg_by_src(EX.softmax_head(full, E), src)
    Wk = EX.avg_by_src(EX.softmax_head(which, E), src)
    return Pk[:, :5].sum(1), Wk[:, :5].argmax(1), Pk.argmax(1)


def curve(tag, full, which, embs, sets, target_fa):
    print(f"\n=== {tag}")
    hdr = ["thresh", "valFA", "ESC-FA", "house-FA", "talk-FA", "OVS-all", "OVS-snd", "mytest",
           "chew-new", "neutral/m"]
    print(" ".join(f"{h:>9}" for h in hdr))
    out = {}
    pick = None
    for th in THRESH:
        row = {}
        vfa = []
        for n in ("val_everyday", "val_household"):
            if n in sets:
                s, _, _ = two_step(full, which, embs[n], sets[n]["src"])
                other = sets[n]["y"] == 6
                vfa.append((s[other] >= th))
        row["valFA"] = 100 * np.concatenate(vfa).mean()
        s, _, _ = two_step(full, which, embs["test_everyday"], sets["test_everyday"]["src"])
        esc = np.char.startswith(sets["test_everyday"]["src"].astype(str), "esc:")
        row["ESC-FA"] = 100 * (s[esc] >= th).mean()
        row["talk-FA"] = 100 * (s[~esc] >= th).mean()
        if "test_household" in sets:
            s, _, _ = two_step(full, which, embs["test_household"], sets["test_household"]["src"])
            row["house-FA"] = 100 * (s >= th).mean()
        else:
            row["house-FA"] = float("nan")
        for n, key in (("test_ovs", "OVS"), ("test_mytest", "mytest"), ("test_chew_fsd", "chew-new")):
            if n not in sets:
                row[key + ("-all" if key == "OVS" else "")] = float("nan")
                continue
            s, w, _ = two_step(full, which, embs[n], sets[n]["src"])
            y, loud = sets[n]["y"], sets[n]["loud"].astype(bool)
            ok = (s >= th) & (w == y)
            if key == "OVS":
                row["OVS-all"] = 100 * ok.mean()
                row["OVS-snd"] = 100 * ok[loud].mean()
            else:
                row[key] = 100 * ok[loud].mean()
        s, _, _ = two_step(full, which, embs["test_neutral"], sets["test_neutral"]["src"])
        row["neutral/m"] = EX.onsets_per_min(s >= th, sets["test_neutral"]["src"])
        print(f"{th:>9.2f} " + " ".join(f"{row[h]:>9.1f}" for h in hdr[1:]))
        out[th] = row
        if pick is None and row["valFA"] <= target_fa:
            pick = th
    if pick is None:
        pick = THRESH[-1]
    s, w, _ = two_step(full, which, embs["test_ovs"], sets["test_ovs"]["src"])
    y, loud = sets["test_ovs"]["y"], sets["test_ovs"]["loud"].astype(bool)
    per = {CLASSES[c]: round(100 * ((s >= pick) & (w == y))[loud & (y == c)].mean(), 1) for c in range(5)}
    print(f"  threshold picked on validation (false alarms <= {target_fa}%): {pick}")
    print(f"  OVS per sound at {pick}: {per}")
    return out, pick, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="")
    ap.add_argument("--weight-power", type=float, default=0.5)
    ap.add_argument("--lora-from", type=int, default=12)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--target-fa", type=float, default=15.0)
    ap.add_argument("--save", default="")
    ap.add_argument("--skip-lora", action="store_true")
    args = ap.parse_args()

    train_names = ["train"] + [n for n in args.extra.split(",") if n]
    sets = {n: EX.load_set(n) for n in EVAL if have(n)}
    tr = [EX.load_set(n) for n in train_names]
    P_tr = np.concatenate([t["P"] for t in tr])
    y_tr = np.concatenate([t["y"] for t in tr]).astype(int)
    print("train:", train_names, dict(zip(CLASSES, np.bincount(y_tr, minlength=7).tolist())), flush=True)

    w = YL.load_weights(EX.HUB + "/variables/variables")
    base = YL.YamnetLoRA(w)
    E_tr = np.concatenate([base_embed(base, n, t["P"]) for n, t in zip(train_names, tr)])
    embs = {n: base_embed(base, n, sets[n]["P"]) for n in sets}

    v3 = dict(np.load(os.path.join(EX.REPO, "device_model", "head.npz")))
    res = {}
    full = EX.fit_logreg(E_tr, y_tr, args.weight_power)
    wh = which_head(E_tr, y_tr)
    res["frozen_v3which"] = curve("FROZEN YAMNet: new 'trigger?' + version 3 'which?'", full, v3, embs, sets, args.target_fa)
    res["frozen_newwhich"] = curve("FROZEN YAMNet: new 'trigger?' + new 'which?'", full, wh, embs, sets, args.target_fa)
    heads = {"frozen_full": full, "frozen_which": wh}

    if not args.skip_lora:
        L0 = args.lora_from
        model = YL.YamnetLoRA(w, lora_layers=range(L0, 15), rank=args.rank, alpha=2.0 * args.rank)
        print(f"\nLoRA on layers {L0}-14, rank {args.rank}: "
              f"{sum(int(np.prod(v.shape)) for v in model.lora_vars):,} trainable numbers", flush=True)
        F = YL.features_batched(model, P_tr, stop=L0 - 1)
        lin = EX.train_lora(model, F, y_tr, full, args.weight_power, args.epochs, args.lr, start=L0)
        del F
        E2_tr = YL.embed_batched(model, P_tr)
        embs2 = {n: YL.embed_batched(model, sets[n]["P"]) for n in sets}
        full2 = EX.fit_logreg(E2_tr, y_tr, args.weight_power)
        wh2 = which_head(E2_tr, y_tr)
        res["lora_own"] = curve(f"LoRA: its own trained 'trigger?' + new 'which?'", lin, wh2, embs2, sets, args.target_fa)
        heads["lora_own"] = lin
        res["lora"] = curve(f"LoRA (layers {L0}-14, rank {args.rank}): new 'trigger?' + new 'which?'",
                            full2, wh2, embs2, sets, args.target_fa)
        heads.update({"lora_full": full2, "lora_which": wh2})
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            np.savez(os.path.join(args.save, "lora.npz"),
                     **{f"A{L}": model.A[L].numpy() for L in model.lora_layers},
                     **{f"B{L}": model.B[L].numpy() for L in model.lora_layers},
                     scale=np.float32(model.scale), layers=np.array(model.lora_layers))
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        for k, h in heads.items():
            np.savez(os.path.join(args.save, k + ".npz"), **h)
        json.dump({"args": vars(args), "results": {k: {"curve": {str(t): r for t, r in v[0].items()},
                                                       "pick": v[1], "ovs_per_sound": v[2]}
                                                   for k, v in res.items()}},
                  open(os.path.join(args.save, "results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
