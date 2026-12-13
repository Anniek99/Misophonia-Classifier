"""Build the training and test sets for the "what it is vs. what it isn't" model.

Everything becomes YAMNet log-mel patches (0.96 s each) saved in robust_v4/cache/.

TRAIN
  triggers   Annie's training_data + my_recordings (same files as version 3). Each file three
             times: clean, plus 2 copies with a random mic volume, mic tone (bass/treble cut),
             mic hiss, and usually a background sound mixed in (rain, fan, talking, typing...).
             Seconds that are only background (nothing 10 dB over the file's floor) are labeled
             "other", not the trigger. Version 3 labeled them as the trigger.
  other      ESC-50 folds 1-3 (49 kinds of everyday sound; drinking_sipping is left out because
             it's too close to gulping), speech-set background noise, version 3's room tone and
             cafe file, and computer-made electrical hum + fan noise. Random volume and mic tone.
  speech     speech-set words strung into 5 s "sentences" (speakers split train/val/test),
             plus Annie's speech file.
VALIDATION   ESC-50 fold 4 and validation speakers (for choosing settings).
TEST         OVS videos and my_test (same as version 3), ESC-50 fold 5, test speakers,
             neutral_audio. None of these are ever trained on.
"""
import csv
import hashlib
import os
import subprocess
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import scipy.signal as sig
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
REPO = P.REPO
sys.path.insert(0, REPO)
import train_device_model as TD  # noqa: E402
import fine_tune_yamnet as FT    # noqa: E402
import run_test as RT            # noqa: E402

ESC = P.ESC
SC = P.SC
OUT = P.CACHE
HUB = P.HUB
SR = 16000
CLASSES = FT.CLASSES
CI = {c: i for i, c in enumerate(CLASSES)}
TRIGGERS = CLASSES[:5]
EXCLUDE_ESC = {"drinking_sipping"}
BG_KINDS = {"rain", "sea_waves", "crackling_fire", "crickets", "wind", "washing_machine",
            "vacuum_cleaner", "engine", "train", "airplane", "helicopter", "chirping_birds",
            "keyboard_typing", "footsteps", "laughing", "door_wood_knock"}

rng = np.random.default_rng(7)
hub = tf.saved_model.load(HUB)
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- audio helpers
def load(path, loudnorm=False):
    af = ["-af", "loudnorm=I=-23:LRA=7:TP=-2"] if loudnorm else []
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vn", *af, "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], check=True,
                         stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.float32).copy()


def p95_db(x):
    n = int(0.05 * SR)
    fr = x[: len(x) // n * n].reshape(-1, n)
    return float(np.percentile(20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9), 95))


def to_level(x, target):
    return np.clip(x * 10 ** ((target - p95_db(x)) / 20), -1, 1).astype(np.float32)


def hiss(n, db):
    return (rng.standard_normal(n) * 10 ** (db / 20)).astype(np.float32)


def mic_tone(x):
    """A random cheap-mic sound: some bass cut, sometimes treble cut."""
    if rng.random() < 0.7:
        b, a = sig.butter(1, rng.uniform(40, 250) / (SR / 2), "high")
        x = sig.lfilter(b, a, x)
    if rng.random() < 0.5:
        b, a = sig.butter(2, rng.uniform(3500, 7800) / (SR / 2), "low")
        x = sig.lfilter(b, a, x)
    return x.astype(np.float32)


def fit_len(bg, n):
    if len(bg) < n:
        bg = np.tile(bg, int(np.ceil(n / len(bg))))
    s = rng.integers(0, len(bg) - n + 1)
    return bg[s:s + n]


def rms_loud(x):
    n = int(0.05 * SR)
    fr = x[: len(x) // n * n].reshape(-1, n)
    r = np.sqrt((fr ** 2).mean(1))
    return float(np.sqrt(np.mean(np.sort(r)[-max(1, len(r) // 4):] ** 2)) + 1e-9)


def hum_and_fan(seconds):
    t = np.arange(int(seconds * SR)) / SR
    f0 = rng.choice([50.0, 60.0])
    hum = sum(rng.uniform(0.2, 1) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6))
              for k in range(1, 8))
    fan = TD.colored_noise(len(t), rng.uniform(-6, -2), rng)
    x = rng.uniform(0, 1) * hum / (np.abs(hum).max() + 1e-9) + rng.uniform(0.3, 1) * fan / 4
    return (x / (np.abs(x).max() + 1e-9) * 10 ** (rng.uniform(-60, -30) / 20)).astype(np.float32)


# ----------------------------------------------------------------- patches
def logmel(x):
    if len(x) < 15600:
        x = np.concatenate([x, hiss(15600 - len(x), -80)])
    return hub(x.astype(np.float32))[2].numpy()


def patches(x, hop_frames):
    lm = logmel(x)
    n = (len(lm) - 96) // hop_frames + 1
    return np.stack([lm[i * hop_frames:i * hop_frames + 96] for i in range(max(n, 1))])


def loud_mask(x, n, hop_frames):
    """True for each patch with real sound in it (some 50 ms slice 10 dB over the file's floor)."""
    fdb = TD.frame_db(x)
    floor = np.percentile(fdb, 10)
    per = hop_frames * 160 / (0.05 * SR)
    out = []
    for i in range(n):
        s = int(round(i * per))
        seg = fdb[s:s + 20]
        out.append(len(seg) > 0 and seg.max() >= floor + TD.QUIET_MARGIN_DB)
    return np.array(out, bool)


class Bank:
    def __init__(self):
        self.P, self.y, self.src, self.loud = [], [], [], []

    def add(self, P, labels, src, loud=None):
        self.P.append(P.astype(np.float16))
        self.y += list(labels)
        self.src += [src] * len(P)
        self.loud += list(loud if loud is not None else np.ones(len(P), bool))

    def save(self, name):
        np.savez(os.path.join(OUT, name + ".npz"), P=np.concatenate(self.P), y=np.array(self.y),
                 src=np.array(self.src), loud=np.array(self.loud))
        print(f"  saved {name}: {sum(len(p) for p in self.P)} patches", flush=True)


# ----------------------------------------------------------------- sources
esc_rows_all = list(csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv"))))
esc_rows = [r for r in csv.DictReader(open(os.path.join(ESC, "meta", "esc50.csv")))
            if r["category"] not in EXCLUDE_ESC]
esc_path = lambda r: os.path.join(ESC, "audio", r["filename"])


def speaker_split(fname):
    spk = os.path.basename(fname).split("_nohash_")[0].split("_")[-1]
    h = int(hashlib.md5(spk.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


words = {"train": [], "val": [], "test": []}
for d in sorted(os.listdir(SC)):
    if d.startswith("_silence_") or not os.path.isdir(os.path.join(SC, d)):
        continue
    for f in sorted(os.listdir(os.path.join(SC, d))):
        if f.endswith(".wav"):
            words[speaker_split(f)].append(os.path.join(SC, d, f))
silence_files = sorted(os.path.join(SC, "_silence_", f) for f in os.listdir(os.path.join(SC, "_silence_")))
print({k: len(v) for k, v in words.items()}, "silence", len(silence_files))

word_cache = {}


def word(p):
    if p not in word_cache:
        word_cache[p] = load(p)
    return word_cache[p]


def sentence(pool, seconds=5.0):
    """Random words from different speakers strung together with short gaps, like talking."""
    parts, n = [], 0
    while n < seconds * SR:
        w = word(pool[rng.integers(len(pool))])
        w = w * 10 ** (rng.uniform(-6, 6) / 20)
        g = hiss(int(rng.uniform(0.03, 0.25) * SR), -80)
        parts += [w, g]
        n += len(w) + len(g)
    return np.concatenate(parts)[: int(seconds * SR)]


# background pool for mixing into triggers (training folds only)
bg_pool = [esc_path(r) for r in esc_rows if r["fold"] in "123" and r["category"] in BG_KINDS]
bg_cache = {}


def background(n):
    if rng.random() < 0.3:
        return fit_len(sentence(words["train"], max(5.0, n / SR + 0.1)), n)
    p = bg_pool[rng.integers(len(bg_pool))]
    if p not in bg_cache:
        bg_cache[p] = load(p)
    return fit_len(bg_cache[p] + hiss(len(bg_cache[p]), -70), n)


