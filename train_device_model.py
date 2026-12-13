"""
train_device_model.py  --  The improved TheraPhono detector (December 2026).

Builds on fine_tune_yamnet.py. YAMNet is still frozen and still turns each ~1 second
of audio into 1024 numbers. Three changes, each tested on the OVS videos:

  1. Decision window. The device averages its last 5 guesses (about 2.9 seconds of
     sound, refreshed every 0.48 s) instead of trusting a single 1-second guess.
  2. Classifier. One linear classifier (logistic regression) trained on all the
     training audio, instead of the small neural network that held some files out.
  3. Room tone. 30 quiet, computer-made room-noise clips are added to "other", so a
     quiet room is not mistaken for a trigger.

Run:
    python train_device_model.py

Optional folders (make them only if you have the audio):
    my_recordings/<class>/   your own recordings, ADDED to training
    my_test/<class>/         your own recordings kept OUT of training (a second test)
    neutral_audio/           everyday sound with no triggers, for the false-alarm test

Saves device_model/ (what detect_live.py needs) and results_v2.csv.
fine_tune_yamnet.py is unchanged, so the original 65% result can still be reproduced.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TFHUB_CACHE_DIR", os.path.join(HERE, "tfhub_cache"))

import numpy as np

import run_test as RT
import fine_tune_yamnet as FT

CLASSES = FT.CLASSES                 # 5 triggers, then speech and other
TRIGGERS = CLASSES[:5]
SR = 16000
HOP_SEC = 0.48                       # YAMNet makes a new 0.96 s window every 0.48 s
WINDOW_COUNT = 5                     # guesses averaged for each decision
QUIET_MARGIN_DB = 10                 # quiet = loudest 50 ms is within 10 dB of the background
LOGREG_C = 0.05                      # regularization. Results were the same from 0.01 to 0.2
N_ROOM_TONE = 30
ROOM_TONE_DIR = os.path.join(HERE, "room_tone")
MODEL_DIR = os.path.join(HERE, "device_model")
TARGET_P95_DB = -22.0                # loudness the model is used to (see detect_live.py)


# ------------------------------------------------------------------ audio helpers

def frame_db(x, frame=0.05):
    """Level of every 50 ms slice of audio, in dB."""
    n = int(frame * SR)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    fr = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)


def colored_noise(n, slope_db_per_octave, rng):
    """Random noise whose loudness falls by slope dB per octave (white 0, pink -3, brown -6).
    The OVS videos' background measured between -1.7 and -5 dB per octave."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec *= (f / 1000.0) ** (slope_db_per_octave / 20.0 / np.log10(2))
    y = np.fft.irfft(spec, n)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def make_room_tone(folder, n, seed):
    """Write n quiet room-noise clips (3 to 8 s, -65 to -35 dB, pink-to-brown)."""
    import soundfile as sf
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        slope = rng.uniform(-6, -1)
        level = rng.uniform(-65, -35)
        dur = rng.uniform(3, 8)
        x = colored_noise(int(dur * SR), slope, rng) * 10 ** (level / 20)
        sf.write(os.path.join(folder, f"ROOMTONE_{i:02d}.wav"), x, SR, subtype="FLOAT")


def load_16k(ffmpeg, path, tmp, loudnorm=True):
    """Any audio or video file -> 16 kHz mono numbers. Same loudness step as fine_tune_yamnet.py,
    except room tone, which keeps its quiet level."""
    import librosa
    wav_path = os.path.join(tmp, "load_tmp.wav")
    if loudnorm:
        FT.audio_to_16k(ffmpeg, path, wav_path)
    else:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", path, "-vn",
                        "-ac", "1", "-ar", str(SR), wav_path], check=True)
    x, _ = librosa.load(wav_path, sr=SR, mono=True)
    os.remove(wav_path)
    return x.astype(np.float32)


def loud_windows(x, n_windows):
    """True for each YAMNet window that has real sound in it (not just background)."""
    fdb = frame_db(x)
    floor = np.percentile(fdb, 10)
    per = int(round(HOP_SEC / 0.05))
    width = int(round(0.96 / 0.05))
    out = []
    for i in range(n_windows):
        seg = fdb[i * per: i * per + width]
        out.append((seg.max() if len(seg) else fdb[-1]) >= floor + QUIET_MARGIN_DB)
    return np.array(out)


def cut_quiet_gaps(x):
    """For your own recordings: keep only the parts with real sound (loudest 50 ms slices at
    least 10 dB over the clip's background), plus 0.25 s around them. A fixed rule, so the quiet
    gaps between chews or clicks don't get labeled as the trigger."""
    n = int(0.05 * SR)
    fr = x[: len(x) // n * n].reshape(-1, n)
    if not len(fr):
        return x
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    loud = db >= np.percentile(db, 10) + QUIET_MARGIN_DB
    keep = np.convolve(loud.astype(int), np.ones(11, int), mode="same") > 0
    return fr[keep].ravel()


def embed(yamnet, x):
    _, emb, _ = yamnet(x.astype(np.float32))
    return emb.numpy()


# --------------------------------------------------------------------- the model

def train_head(X, y_idx, n_classes):
    """Standardize the 1024 numbers, then logistic regression with rare classes weighted up."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    counts = np.bincount(y_idx, minlength=n_classes)
    weights = {i: counts.sum() / (n_classes * counts[i]) for i in range(n_classes) if counts[i]}
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=LOGREG_C, max_iter=3000, class_weight=weights)
    clf.fit(scaler.transform(X), y_idx)
    return {"mean": scaler.mean_.astype(np.float32), "scale": scaler.scale_.astype(np.float32),
            "coef": clf.coef_.astype(np.float32), "intercept": clf.intercept_.astype(np.float32)}


def predict_proba(head, E):
    """Same math detect_live.py uses on the Pi: standardize, multiply, softmax."""
    z = ((E - head["mean"]) / head["scale"]) @ head["coef"].T + head["intercept"]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def average_last(P, k):
    """Each decision = average of the current guess and the k-1 before it (no peeking ahead)."""
    return np.stack([P[max(0, i - k + 1): i + 1].mean(0) for i in range(len(P))])


# -------------------------------------------------------------------- reporting

def confusion(y_true, y_pred, row_classes, col_classes):
    head = "truth / guess"
    print(f"{head:<16}" + "".join(f"{c[:7]:>9}" for c in col_classes))
    for t in row_classes:
        if not np.any(y_true == t):
            continue
        print(f"{t:<16}" + "".join(f"{int(np.sum((y_true == t) & (y_pred == p))):>9}"
                                   for p in col_classes))
    print()


def score_and_print(title, y_true, y_pred, rows, test, window, subset):
    FT.report(title, y_true, y_pred, TRIGGERS)
    s = FT.score(y_true, y_pred, TRIGGERS)
    for c in s["per_class_f1"]:
        rows.append([test, window, subset, c, s["per_class_n"][c],
                     f"{s['per_class_recall'][c]*100:.1f}", f"{s['per_class_precision'][c]*100:.1f}",
                     f"{s['per_class_f1'][c]:.3f}", ""])
    rows.append([test, window, subset, "ALL", len(y_true), "", "", f"{s['macro_f1']:.3f}",
                 f"{s['accuracy']*100:.1f}"])
    return s


# ------------------------------------------------------------------------- main

def export_tflite(yamnet, path):
    """Save YAMNet as a .tflite that takes 15600 samples (0.975 s) and gives 1024 numbers."""
    import tensorflow as tf
    N = 15600

    @tf.function(input_signature=[tf.TensorSpec([N], tf.float32)])
    def embed_one(wave):
        _, emb, _ = yamnet(wave)
        return emb[0]

    conv = tf.lite.TFLiteConverter.from_concrete_functions(
        [embed_one.get_concrete_function()], yamnet)
    open(path, "wb").write(conv.convert())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=WINDOW_COUNT,
                    help="how many guesses to average per decision (default 5)")
    args = ap.parse_args()
    k = args.windows

    RT.hr()
    print("TheraPhono device model: YAMNet + linear classifier + room tone")
    RT.hr()
    yamnet = FT.load_yamnet()
    ffmpeg = RT.find_ffmpeg()
    tmp = tempfile.mkdtemp(prefix="device_")

    # 1. Room tone for "other". Made once, then reused so results repeat exactly.
    if not os.path.isdir(ROOM_TONE_DIR) or not os.listdir(ROOM_TONE_DIR):
        make_room_tone(ROOM_TONE_DIR, N_ROOM_TONE, seed=123)
        print(f"Made {N_ROOM_TONE} room-tone clips in {ROOM_TONE_DIR}")

    # 2. Training files, by class.
    sources = FT.gather_class_sources()
    sources["other"] += FT.find_files(ROOM_TONE_DIR)
    mine = os.path.join(HERE, "my_recordings")
    for c in CLASSES:
        sources[c] += FT.find_files(os.path.join(mine, c))

    print("\nTurning training audio into YAMNet numbers...")
    X, y = [], []
    for c in CLASSES:
        for p in sources[c]:
            try:
                x = load_16k(ffmpeg, p, tmp, loudnorm="ROOMTONE" not in os.path.basename(p))
                if os.path.abspath(p).startswith(os.path.abspath(mine)):
                    x = cut_quiet_gaps(x)
            except Exception as e:
                print(f"   skipped {os.path.basename(p)}: {e}")
                continue
            if len(x) < 1000:
                continue
            E = embed(yamnet, x)
            X.append(E)
            y += [c] * len(E)
        print(f"   {c:<14} {len(sources[c]):>3} files")
    X = np.concatenate(X)
    y = np.array(y)
    classes = [c for c in CLASSES if c in set(y)]
    idx = {c: i for i, c in enumerate(classes)}
    print(f"   {len(X)} one-second pieces in total\n")

    head = train_head(X, np.array([idx[c] for c in y]), len(classes))
    rows = []

    # 3. The OVS test videos.
    ovs = RT.find_ovs_folder()
    t_all, p1, pk, loud = [], [], [], []
    for f in sorted(os.listdir(ovs)):
        key = RT.video_key(f)
        truth = RT.VIDEO_TO_SOUND.get(key)
        if truth not in TRIGGERS:
            continue
        x = load_16k(ffmpeg, os.path.join(ovs, f), tmp)
        P = predict_proba(head, embed(yamnet, x))
        t_all += [truth] * len(P)
        p1 += [classes[i] for i in P.argmax(1)]
        pk += [classes[i] for i in average_last(P, k).argmax(1)]
        loud += list(loud_windows(x, len(P)))
    t_all, p1, pk, loud = map(np.array, (t_all, p1, pk, loud))

    RT.hr()
    print("OVS TEST VIDEOS (never used in training)")
    RT.hr()
    print("'all pieces' scores every second of each video as its trigger, like the original")
    print("test. 'sound pieces' skips seconds that are only background (no trigger in them).\n")
    score_and_print("1-second decisions, all pieces", t_all, p1, rows, "OVS", 1, "all")
    score_and_print("1-second decisions, sound pieces", t_all[loud], p1[loud], rows, "OVS", 1, "sound")
    score_and_print(f"{k}-window decisions, all pieces", t_all, pk, rows, "OVS", k, "all")
    score_and_print(f"{k}-window decisions, sound pieces", t_all[loud], pk[loud], rows, "OVS", k, "sound")
    print(f"What it confused ({k}-window decisions, sound pieces):")
    confusion(t_all[loud], pk[loud], TRIGGERS, classes)

    # 4. False alarms on fresh room noise (a different random seed from training).
    rng = np.random.default_rng(999)
    fa_total, fa_n = 0, 0
    for level in (-60, -50, -40):
        for slope in (-1.5, -3.5, -5.5):
            noise = colored_noise(20 * SR, slope, rng) * 10 ** (level / 20)
            Pn = average_last(predict_proba(head, embed(yamnet, noise)), k)
            fa_total += int(np.isin(np.array([classes[i] for i in Pn.argmax(1)]), TRIGGERS).sum())
            fa_n += len(Pn)
    RT.hr()
    print("FALSE ALARMS ON QUIET ROOM NOISE (computer-made, not the training clips)")
    RT.hr()
    print(f"   {fa_total} of {fa_n} decisions called a trigger ({fa_total/fa_n*100:.1f}%)\n")
    rows.append(["room_noise", k, "all", "false_alarm_pct", fa_n, "", "", "", f"{fa_total/fa_n*100:.1f}"])

    # 5. Second, independent test: your own recordings kept out of training.
    test2 = os.path.join(HERE, "my_test")
    if os.path.isdir(test2):
        tt, q1, qk, ql = [], [], [], []
        for c in TRIGGERS:
            for p in FT.find_files(os.path.join(test2, c)):
                x = load_16k(ffmpeg, p, tmp)
                if len(x) < 1000:
                    continue
                P = predict_proba(head, embed(yamnet, x))
                tt += [c] * len(P)
                q1 += [classes[i] for i in P.argmax(1)]
                qk += [classes[i] for i in average_last(P, k).argmax(1)]
                ql += list(loud_windows(x, len(P)))
        if tt:
            tt, q1, qk, ql = map(np.array, (tt, q1, qk, ql))
            RT.hr()
            print("SECOND TEST: my_test (your recordings, never used in training)")
            RT.hr()
            score_and_print("1-second decisions, sound pieces", tt[ql], q1[ql], rows, "my_test", 1, "sound")
            score_and_print(f"{k}-window decisions, sound pieces", tt[ql], qk[ql], rows, "my_test", k, "sound")

    # 6. False alarms on everyday audio.
    neutral = FT.find_files(os.path.join(HERE, "neutral_audio"))
    if neutral:
        RT.hr()
        print("FALSE ALARMS ON EVERYDAY AUDIO (neutral_audio)")
        RT.hr()
        alarms, minutes = 0, 0.0
        for p in neutral:
            x = load_16k(ffmpeg, p, tmp)
            if len(x) < 16000:
                continue
            lab = np.array([classes[i] for i in
                            average_last(predict_proba(head, embed(yamnet, x)), k).argmax(1)])
            trig = np.isin(lab, TRIGGERS)
            starts = int(trig[0]) + int(np.sum(trig[1:] & ~trig[:-1]))   # times a video would start
            alarms += starts
            minutes += len(x) / SR / 60
            print(f"   {os.path.basename(p)[:40]:<42} {starts} false alarm(s) in {len(x)/SR/60:.1f} min")
        print(f"   total: {alarms} in {minutes:.1f} minutes = {alarms/max(minutes,1e-9):.2f} per minute\n")
        rows.append(["neutral_audio", k, "all", "false_alarms_per_min", f"{minutes:.1f}", "", "", "",
                     f"{alarms/max(minutes,1e-9):.2f}"])

    # 7. Save everything detect_live.py needs.
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.savez(os.path.join(MODEL_DIR, "head.npz"), **head)
    with open(os.path.join(MODEL_DIR, "classes.txt"), "w") as f:
        f.write("\n".join(classes))
    settings_path = os.path.join(MODEL_DIR, "settings.json")
    settings = {}
    if os.path.exists(settings_path):
        settings = json.load(open(settings_path))
    settings.update({"triggers": TRIGGERS, "target_p95_db": TARGET_P95_DB})
    # how the device decides (see detect_live.py). Kept if you already changed them.
    settings.setdefault("hop_sec", 0.24)            # a new decision every quarter second
    settings.setdefault("span_sec", 2.88)           # averaged answer covers the last ~3 s of sound
    settings.setdefault("quick_start", 0.8)         # start at once if one guess is this sure
    settings.setdefault("gate_margin_db", 10.0)     # only start if the sound is 10 dB over the room
    settings.setdefault("hold_sec", 2.0)            # stop the video after 2 s with no trigger
    settings.setdefault("active_triggers", TRIGGERS)  # the wearer's own trigger list
    settings.setdefault("mic_gain_db", 0.0)
    json.dump(settings, open(settings_path, "w"), indent=2)
    tfl = os.path.join(MODEL_DIR, "yamnet_embed.tflite")
    if not os.path.exists(tfl):
        print("Saving YAMNet as yamnet_embed.tflite for the Pi (one time)...")
        export_tflite(yamnet, tfl)

    with open(os.path.join(HERE, "results_v2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "windows", "pieces", "class", "n", "recall_pct", "precision_pct",
                    "f1", "accuracy_pct_or_value"])
        w.writerows(rows)
    shutil.rmtree(tmp, ignore_errors=True)
    RT.hr()
    print("SAVED")
    RT.hr()
    print(f"  {MODEL_DIR}  (copy this whole folder to the Pi)")
    print(f"  {os.path.join(HERE, 'results_v2.csv')}")


if __name__ == "__main__":
    main()
