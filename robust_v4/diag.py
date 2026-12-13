"""Diagnose the version 3 model: what does it call everyday sounds?

Uses the exact Pi path (detect_live.Detector: yamnet_embed.tflite + head.npz) on
ESC-50 (2000 everyday sounds, 50 kinds) and Annie's neutral_audio recordings.
Each file is played at a live-mic-like level (loudest parts near -22 dB, the level
the device calibrates triggers to) and scored every 0.24 s like the glasses do.
"""
import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
REPO = P.REPO
sys.path.insert(0, REPO)
import detect_live as DL  # noqa: E402

ESC = P.ESC
det = DL.Detector()
classes = det.classes
hop = int(0.24 * DL.SR)


def score_file(x):
    out = []
    for end in range(DL.CHUNK, len(x) + 1, hop):
        out.append(det.scores(x[end - DL.CHUNK:end]))
    return np.array(out)


def level(x, target=-22.0):
    g = float(np.clip(target - DL.p95_db(x), -20, 40))
    return np.clip(x * 10 ** (g / 20), -1, 1).astype(np.float32)


rows = list(csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv"))))
per_cat = collections.defaultdict(collections.Counter)
overall = collections.Counter()
rng = np.random.default_rng(0)
for i, r in enumerate(rows):
    x = DL.read_file_16k(os.path.join(ESC, "audio", r["filename"]))
    # ESC-50 pads clips with digital silence; a real mic never gives exact zeros.
    x = x + rng.normal(0, 10 ** (-70 / 20), len(x)).astype(np.float32)
    P = score_file(level(x))
    lab = [classes[j] for j in P.argmax(1)]
    per_cat[r["category"]].update(lab)
    overall.update(lab)
    if i % 400 == 0:
        print(i, flush=True)

tot = sum(overall.values())
print("\nESC-50, every 0.24 s decision (single guesses):")
for c in classes:
    print(f"  {c:<14} {100 * overall[c] / tot:5.1f}%")
print("\nPer kind of sound, the label it gets most:")
for cat, cnt in sorted(per_cat.items(), key=lambda kv: -kv[1]["gulping"] / sum(kv[1].values())):
    n = sum(cnt.values())
    top = cnt.most_common(2)
    print(f"  {cat:<18} gulping {100 * cnt['gulping'] / n:5.1f}%   top: "
          + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in top))

print("\nneutral_audio (Annie's everyday recordings):")
for f in sorted(os.listdir(os.path.join(REPO, "neutral_audio"))):
    x = DL.read_file_16k(os.path.join(REPO, "neutral_audio", f))
    P = score_file(x)  # raw level, like a mic with gain 0
    c = collections.Counter(classes[j] for j in P.argmax(1))
    n = sum(c.values())
    print(f"  {f:<22} " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in c.most_common(4)))

print("\nQuiet room noise at different levels (computer-made):")
for lv in (-80, -70, -60, -50, -40, -30):
    x = rng.normal(0, 10 ** (lv / 20), 10 * DL.SR).astype(np.float32)
    c = collections.Counter(classes[j] for j in score_file(x).argmax(1))
    print(f"  {lv} dB: " + ", ".join(f"{k} {v}" for k, v in c.most_common(3)))
