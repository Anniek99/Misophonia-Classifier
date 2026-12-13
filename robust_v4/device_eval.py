"""Device-level test: run audio through detect_live's exact decision code (Brain: averaging,
quick start, loudness check, hold) and count what the glasses would do.
Compares version 3 (one step) with version 4 (two steps) on:
  - the 6 OVS test videos and my_test (trigger sounds): % of decisions that hear the right sound
  - nonstop everyday sound never trained on (ESC-50 fold 5, household test clips, talking),
    played back to back: how many times a video would start per minute
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
REPO = P.REPO
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_live as DL  # noqa: E402
import run_test as RT     # noqa: E402

SR = DL.SR
rng = np.random.default_rng(5)


def level(x, target=-22.0):
    return np.clip(x * 10 ** ((target - DL.p95_db(x)) / 20), -1, 1).astype(np.float32)


def replay(det, x):
    brain = DL.Brain(det)
    hop = int(round(brain.hop * SR))
    heard, shown, prev = [], [], 0
    for end in range(DL.CHUNK, len(x) + 1, hop):
        label, avg, _, _ = brain.step(end / SR, x[end - DL.CHUNK:end], x[prev:end])
        prev = end
        heard.append(det.classes[det.decide(avg)])
        shown.append(label)
    return heard, shown


def starts(shown):
    on = np.array([s is not None for s in shown])
    return int(on[0]) + int(np.sum(on[1:] & ~on[:-1])), on.mean()


def stream(paths, gap_db=-65):
    parts = []
    for p in paths:
        x = DL.read_file_16k(p)
        x = level(x + rng.normal(0, 10 ** (-70 / 20), len(x)).astype(np.float32))
        parts += [x, rng.normal(0, 10 ** (gap_db / 20), int(0.5 * SR)).astype(np.float32)]
    return np.concatenate(parts)


def main():
    det = DL.Detector()
    modes = {"version 3": (False, None), "version 4": (True, det.threshold)}
    ovs = os.path.join(REPO, "test_clips")
    esc_rows = [r for r in csv.DictReader(open(os.path.join(P.ESC, "meta", "esc50.csv")))
                if r["fold"] == "5" and r["category"] != "drinking_sipping"]
    esc = [os.path.join(os.path.join(P.ESC, "audio"), r["filename"]) for r in esc_rows]
    fsd = [r["path"] for r in csv.DictReader(open(os.path.join(P.FSD, "list.csv")))
           if r["split"] == "test" and r["role"] == "other"]
    import hashlib
    sc = P.SC
    talk = []
    for d in sorted(os.listdir(sc)):
        if d.startswith("_") or not os.path.isdir(os.path.join(sc, d)):
            continue
        for f in sorted(os.listdir(os.path.join(sc, d))):
            spk = f.split("_nohash_")[0].split("_")[-1]
            if int(hashlib.md5(spk.encode()).hexdigest(), 16) % 100 >= 85:
                talk.append(os.path.join(sc, d, f))
    rng.shuffle(talk)
    talk = talk[:300]
    rng.shuffle(esc), rng.shuffle(fsd)
    streams = {"everyday (ESC-50 fold 5)": stream(esc), "household (FSD test)": stream(fsd),
               "people talking (test speakers)": stream(talk, gap_db=-70)}
    for name, (two, th) in modes.items():
        det.two_step, det.threshold = two, th
        print(f"\n=== {name}" + (f" (trigger_threshold {th})" if th else ""))
        tot_ok = tot_n = 0
        for f in sorted(os.listdir(ovs)):
            truth = RT.VIDEO_TO_SOUND.get(RT.video_key(f))
            x = DL.read_file_16k(os.path.join(ovs, f))
            heard, shown = replay(det, level(x))
            ok = sum(h == truth for h in heard)
            tot_ok += ok
            tot_n += len(heard)
            print(f"   {f:<16} {truth:<14} heard right {100 * ok / len(heard):5.1f}%")
        print(f"   OVS test videos: heard right {100 * tot_ok / tot_n:.1f}%")
        ok = n = 0
        for c in sorted(os.listdir(os.path.join(REPO, "my_test"))):
            for f in sorted(os.listdir(os.path.join(REPO, "my_test", c))):
                x = DL.read_file_16k(os.path.join(REPO, "my_test", c, f))
                heard, _ = replay(det, level(x))
                ok += sum(h == c for h in heard)
                n += len(heard)
        print(f"   my_test home recordings: heard right {100 * ok / n:.1f}%")
        for sname, x in streams.items():
            heard, shown = replay(det, x)
            k, frac = starts(shown)
            mins = len(x) / SR / 60
            trig = np.mean([h in det.triggers for h in heard])
            print(f"   {sname:<28} {mins:4.1f} min nonstop: {k / mins:5.2f} video starts/min, "
                  f"video on {100 * frac:4.1f}% of the time, hears a trigger {100 * trig:4.1f}%")


if __name__ == "__main__":
    main()
