"""Train and compare TheraPhono models on the sets prep.py built.

  v3        the current 90% model (YAMNet frozen + version 3 classifier), unchanged
  head      YAMNet frozen, new classifier trained on the new set (with "what it isn't" sounds)
  lora      YAMNet post-trained with LoRA adapters on its later layers + new classifier

Usage:  python experiment.py [--weight-power 0.5] [--lora-from 9] [--rank 8] [--epochs 6]
"""
import argparse
import json
import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yamnet_lora as YL  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

REPO = P.REPO
HUB = P.HUB
CACHE = P.CACHE
CLASSES = ["wet_chewing", "gulping", "fork_scraping", "pen_clicking", "sniffling", "speech", "other"]
NT = 5
K = 5          # guesses averaged per decision, like version 3


def load_set(name):
    d = np.load(os.path.join(CACHE, name + ".npz"))
    return {k: d[k] for k in d.files}


def softmax_head(head, E):
    z = ((E - head["mean"]) / head["scale"]) @ head["coef"].T + head["intercept"]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def avg_by_src(P, src, k=K):
    out = np.empty_like(P)
    idx = {}
    for i, s in enumerate(src):
        idx.setdefault(s, []).append(i)
    for s, ii in idx.items():
        q = P[ii]
        out[ii] = np.stack([q[max(0, j - k + 1): j + 1].mean(0) for j in range(len(q))])
    return out


def onsets_per_min(lab_trig, src, hop_sec=0.48):
    starts, n = 0, 0
    idx = {}
    for i, s in enumerate(src):
        idx.setdefault(s, []).append(i)
    for s, ii in idx.items():
        t = lab_trig[ii]
        starts += int(t[0]) + int(np.sum(t[1:] & ~t[:-1]))
        n += len(t)
    return starts / max(n * hop_sec / 60, 1e-9)


def evaluate(name, embed, head, sets, quiet=False):
    r = {}
    # OVS (like version 3)
    s = sets["test_ovs"]
    P = softmax_head(head, embed("test_ovs"))
    Pk = avg_by_src(P, s["src"])
    y, loud = s["y"], s["loud"].astype(bool)
    r["ovs_1_all"] = 100 * np.mean(P.argmax(1) == y)
    r["ovs_k_all"] = 100 * np.mean(Pk.argmax(1) == y)
    r["ovs_k_sound"] = 100 * np.mean(Pk.argmax(1)[loud] == y[loud])
    r["ovs_per_class"] = {CLASSES[c]: round(100 * np.mean(Pk.argmax(1)[loud & (y == c)] == c), 1)
                          for c in range(NT)}
    s = sets["test_mytest"]
    Pk = avg_by_src(softmax_head(head, embed("test_mytest")), s["src"])
    loud = s["loud"].astype(bool)
    r["mytest_k_sound"] = 100 * np.mean(Pk.argmax(1)[loud] == s["y"][loud])
    for setname in ("val_everyday", "test_everyday"):
        s = sets[setname]
        Pk = avg_by_src(softmax_head(head, embed(setname)), s["src"])
        lab = Pk.argmax(1)
        trig = lab < NT
        esc = np.char.startswith(s["src"].astype(str), "esc:")
        tag = setname.split("_")[0]
        r[f"{tag}_esc_trigger_pct"] = 100 * trig[esc].mean()
        r[f"{tag}_esc_gulping_pct"] = 100 * (lab[esc] == 1).mean()
        r[f"{tag}_speech_trigger_pct"] = 100 * trig[~esc].mean()
        r[f"{tag}_starts_per_min"] = onsets_per_min(trig, s["src"])
        if setname == "test_everyday":
            r["test_esc_which"] = {CLASSES[c]: round(100 * (lab[esc] == c).mean(), 1) for c in range(7)}
    s = sets["test_neutral"]
    Pk = avg_by_src(softmax_head(head, embed("test_neutral")), s["src"])
    r["neutral_starts_per_min"] = onsets_per_min(Pk.argmax(1) < NT, s["src"])
    if not quiet:
        print(f"\n=== {name}")
        print(f"  OVS test videos  3-s decisions: {r['ovs_k_all']:.1f}% all pieces, "
              f"{r['ovs_k_sound']:.1f}% sound pieces   (1-s: {r['ovs_1_all']:.1f}%)")
        print(f"  OVS per sound (sound pieces): {r['ovs_per_class']}")
        print(f"  my_test (home recordings):     {r['mytest_k_sound']:.1f}%")
        print(f"  Everyday sounds, NEVER trained on (ESC-50 fold 5): called a trigger "
              f"{r['test_esc_trigger_pct']:.1f}% of the time, gulping {r['test_esc_gulping_pct']:.1f}%")
        print(f"     breakdown: {r['test_esc_which']}")
        print(f"  Talking, never trained on: called a trigger {r['test_speech_trigger_pct']:.1f}%")
        print(f"  Video starts per minute of everyday sound: {r['test_starts_per_min']:.2f}; "
              f"neutral_audio: {r['neutral_starts_per_min']:.2f}")
        print(f"  (validation: everyday {r['val_esc_trigger_pct']:.1f}%, talking {r['val_speech_trigger_pct']:.1f}%)")
    return r


def fit_logreg(E, y, power, C=0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    counts = np.bincount(y, minlength=7)
    w = {i: (counts.sum() / (7 * counts[i])) ** power for i in range(7) if counts[i]}
    sc = StandardScaler().fit(E)
    clf = LogisticRegression(C=C, max_iter=4000, class_weight=w)
    clf.fit(sc.transform(E), y)
    return {"mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
            "coef": clf.coef_.astype(np.float32), "intercept": clf.intercept_.astype(np.float32)}


def train_lora(model, F, y, head0, power, epochs, lr, start, batch=128, seed=0):
    """Train LoRA adapters + a linear classifier on cached frozen features F.
    The classifier works on standardized embeddings (same mean/scale as head0), so dropout
    on its inputs is centered and doesn't throw the outputs off."""
    counts = np.bincount(y, minlength=7)
    cw = tf.constant([(counts.sum() / (7 * max(c, 1))) ** power for c in counts], tf.float32)
    mean = tf.constant(head0["mean"])
    scale = tf.constant(head0["scale"])
    W = tf.Variable(head0["coef"].T.copy())
    b = tf.Variable(head0["intercept"].copy())
    opt = tf.keras.optimizers.Adam(lr)
    vars_ = model.lora_vars + [W, b]
    rng = np.random.default_rng(seed)

    @tf.function(reduce_retracing=True)
    def step(fb, yb):
        with tf.GradientTape() as tape:
            e = (model.embed(fb, start=start) - mean) / scale
            e = tf.nn.dropout(e, 0.1)
            logits = e @ W + b
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(yb, logits)
            loss = tf.reduce_sum(ce * tf.gather(cw, yb)) / tf.reduce_sum(tf.gather(cw, yb))
            loss += 1e-3 * tf.reduce_mean(W ** 2)
        g = tape.gradient(loss, vars_)
        opt.apply_gradients(zip(g, vars_))
        return loss

    n = len(y)
    for ep in range(epochs):
        t0 = time.time()
        order = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, batch):
            ii = order[i:i + batch]
            tot += float(step(tf.constant(F[ii], tf.float32), tf.constant(y[ii], tf.int32))) * len(ii)
        print(f"  epoch {ep + 1}/{epochs}: loss {tot / n:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return {"mean": head0["mean"], "scale": head0["scale"],
            "coef": W.numpy().T.astype(np.float32), "intercept": b.numpy().astype(np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight-power", type=float, default=0.5)
    ap.add_argument("--lora-from", type=int, default=9)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save", default="")
    ap.add_argument("--skip-lora", action="store_true")
    args = ap.parse_args()

    names = ["train", "val_everyday", "test_everyday", "test_ovs", "test_mytest", "test_neutral"]
    sets = {n: load_set(n) for n in names}
    y_tr = sets["train"]["y"].astype(int)
    print("train patches per class:", dict(zip(CLASSES, np.bincount(y_tr, minlength=7).tolist())))

    w = YL.load_weights(HUB + "/variables/variables")
    base = YL.YamnetLoRA(w)
    emb_cache_path = os.path.join(CACHE, "base_embeddings.npz")
    if os.path.exists(emb_cache_path):
        base_E = dict(np.load(emb_cache_path))
    else:
        base_E = {n: YL.embed_batched(base, sets[n]["P"]) for n in names}
        np.savez(emb_cache_path, **base_E)
    embed_base = lambda n: base_E[n]

    v3 = dict(np.load(os.path.join(REPO, "device_model", "head.npz")))
    results = {"v3": evaluate("v3 (current 90% model)", embed_base, v3, sets)}

    head = fit_logreg(base_E["train"], y_tr, args.weight_power)
    results["head"] = evaluate(f"head only (YAMNet frozen), weight power {args.weight_power}",
                               embed_base, head, sets)
    if args.skip_lora:
        return

    L0 = args.lora_from
    model = YL.YamnetLoRA(w, lora_layers=range(L0, 15), rank=args.rank, alpha=2.0 * args.rank)
    print(f"\nLoRA on YAMNet layers {L0}-14, rank {args.rank}: "
          f"{sum(int(np.prod(v.shape)) for v in model.lora_vars):,} trainable numbers "
          f"(YAMNet has 3.2 million, all frozen)")
    t0 = time.time()
    F = YL.features_batched(model, sets["train"]["P"], stop=L0 - 1)
    print(f"  cached frozen layers 1-{L0 - 1}: {F.shape} in {time.time() - t0:.0f} s", flush=True)
    lin = train_lora(model, F, y_tr, head, args.weight_power, args.epochs, args.lr, start=L0)
    del F
    lora_E = {n: YL.embed_batched(model, sets[n]["P"]) for n in names}
    embed_lora = lambda n: lora_E[n]
    results["lora_linear"] = evaluate("LoRA + its own trained classifier", embed_lora, lin, sets)
    head2 = fit_logreg(lora_E["train"], y_tr, args.weight_power)
    results["lora_logreg"] = evaluate("LoRA + refit classifier (same kind as version 3)",
                                      embed_lora, head2, sets)
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        np.savez(os.path.join(args.save, "lora.npz"),
                 **{f"A{L}": model.A[L].numpy() for L in model.lora_layers},
                 **{f"B{L}": model.B[L].numpy() for L in model.lora_layers},
                 scale=np.float32(model.scale), layers=np.array(model.lora_layers))
        np.savez(os.path.join(args.save, "head_linear.npz"), **lin)
        np.savez(os.path.join(args.save, "head_logreg.npz"), **head2)
        np.savez(os.path.join(args.save, "head_frozen.npz"), **head)
        json.dump({k: {kk: (vv if not isinstance(vv, (np.floating, float)) else round(float(vv), 2))
                       for kk, vv in v.items()} for k, v in results.items()},
                  open(os.path.join(args.save, "results.json"), "w"), indent=1, default=float)
        json.dump(vars(args), open(os.path.join(args.save, "args.json"), "w"))


if __name__ == "__main__":
    main()
