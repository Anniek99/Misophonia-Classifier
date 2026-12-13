"""
check.py  --  makes sure TheraPhono is installed right and is version 4 (the robust 90%+ version).

Run it after installing (on the Pi or any computer):
    .venv/bin/python check.py           quick test with the 6 OVS test videos' sound
    .venv/bin/python check.py --all     also the home test recordings in my_test/

It plays the saved test sounds through the exact same code the glasses use,
so no microphone or screen is needed. It prints a plain OK or a problem at the end.
"""

import hashlib
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import detect_live as DL      # noqa: E402
import run_test as RT         # noqa: E402

# Version 4: version 3's files (still used for "which trigger?") plus the LoRA "is it a trigger?"
# files. See device_model/MODEL_INFO.txt.
EXPECTED = {
    "yamnet_lora.tflite": "61c14f6cc5a11cec8c9d4956eeeb0f7a4e91ff89f6f9abb2c1022a7649a2d7b3",
    "trigger_head.npz": "af101b90746fb4c324e20b1fd319dd6fb05539e9eb6061b31f0a7cc4deb5b486",
    "head.npz": "b4a4e3ed493452e69b48eaa51fdacbd3552016bb4979b4e87ee6ae97d95e70a3",
    "yamnet_embed.tflite": "d1f8953512fab00db79faad87b08136e257506208ab891ea72b61d2881fb1e18",
    "classes.txt": "51d8e71a50426e8ce40c988741bb257e64ade482823248c2b446b938aaa1bc81",
}
PASS_PCT = 85        # the OVS replay should land around 90%


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def replay(det, path, truth):
    """Feed a file through the glasses' decision code. Returns (heard right, video right, n, ms)."""
    brain = DL.Brain(det)
    target = float(det.settings.get("target_p95_db", -22.0))
    x = DL.read_file_16k(path)
    gain = float(np.clip(target - DL.p95_db(x), -20, 40))
    x = np.clip(x * 10 ** (gain / 20), -1, 1).astype(np.float32)
    hop_n = int(round(brain.hop * DL.SR))
    heard = shown = n = 0
    ms = []
    prev = 0
    for end in range(DL.CHUNK, len(x) + 1, hop_n):
        start = time.perf_counter()
        label, avg, _, _ = brain.step(end / DL.SR, x[end - DL.CHUNK:end], x[prev:end])
        ms.append((time.perf_counter() - start) * 1000)
        prev = end
        n += 1
        heard += det.classes[det.decide(avg)] == truth
        shown += label == truth
    return heard, shown, n, ms


def main():
    problems = []
    print("TheraPhono check\n")

    # 1. Is this the right model?
    print("1. Model")
    for name, want in EXPECTED.items():
        path = os.path.join(DL.MODEL_DIR, name)
        if not os.path.exists(path):
            problems.append(f"device_model/{name} is missing")
            print(f"   {name:<22} MISSING")
        elif sha256(path) != want:
            problems.append(f"device_model/{name} is not the version 4 file")
            print(f"   {name:<22} different from version 4")
        else:
            print(f"   {name:<22} OK (version 4)")

    # 2. Is the software there?
    print("\n2. Software")
    try:
        det = DL.Detector()
        runtime = type(det.it).__module__.split(".")[0]
        print(f"   sound model runtime    OK ({runtime})")
        if det.two_step:
            print(f"   decision               two steps (version 4), trigger_threshold {det.threshold}")
        else:
            print("   decision               one step (version 3 only)")
            problems.append("the version 4 files (yamnet_lora.tflite, trigger_head.npz) aren't being used")
    except Exception as e:
        print(f"   sound model runtime    PROBLEM: {e}")
        print("\nRESULT: the sound model won't load. Run 'bash install.sh' again and look for errors.")
        sys.exit(1)
    print(f"   ffmpeg                 {'OK' if shutil.which('ffmpeg') else 'MISSING (sudo apt install ffmpeg)'}")
    if not shutil.which("ffmpeg"):
        problems.append("ffmpeg is missing")
    print(f"   mpv (video player)     {'OK' if shutil.which('mpv') else 'MISSING, videos will not show (sudo apt install mpv)'}")
    if not shutil.which("mpv"):
        problems.append("mpv is missing, so videos won't show")
    try:
        import sounddevice as sd
        mics = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
        print(f"   microphone library     OK ({len(mics)} microphone(s) found)")
        if not mics:
            problems.append("no microphone found (plug in the USB mic)")
    except Exception as e:
        print(f"   microphone library     PROBLEM: {e}")
        problems.append("the microphone library didn't load (sudo apt install libportaudio2)")
    videos = os.listdir(DL.VIDEO_DIR) if os.path.isdir(DL.VIDEO_DIR) else []
    have = {os.path.splitext(v)[0] for v in videos}
    missing = [t for t in det.settings["triggers"] if t not in have]
    print(f"   calming videos         {len(have)} found" + (f", missing: {', '.join(missing)}" if missing else ""))
    if missing:
        problems.append("some calming videos are missing from pavs_videos/")

    # 3. Replay the test sounds.
    print("\n3. Replay test (same code the glasses use)")
    tests = []
    clip_dir = os.path.join(HERE, "test_clips")
    for f in sorted(os.listdir(clip_dir)) if os.path.isdir(clip_dir) else []:
        if f.startswith("."):
            continue                      # hidden files a Mac sometimes adds
        truth = RT.VIDEO_TO_SOUND.get(RT.video_key(f))
        if truth in det.classes:
            tests.append(("OVS test videos", os.path.join(clip_dir, f), truth))
    if "--all" in sys.argv:
        home = os.path.join(HERE, "my_test")
        for cls in sorted(os.listdir(home)) if os.path.isdir(home) else []:
            if cls not in det.classes:
                continue
            for f in sorted(os.listdir(os.path.join(home, cls))):
                if not f.startswith("."):
                    tests.append(("Home test recordings", os.path.join(home, cls, f), cls))
    if not tests:
        print("   no test clips found in test_clips/")
        problems.append("test_clips/ is missing")

    totals, all_ms = {}, []
    for group, path, truth in tests:
        heard, shown, n, ms = replay(det, path, truth)
        all_ms += ms
        g = totals.setdefault(group, [0, 0])
        g[0] += heard
        g[1] += n
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"   {name:<24} {truth:<14} heard right {100 * heard / max(n, 1):5.1f}%")

    print()
    ovs_pct = None
    for group, (heard, n) in totals.items():
        pct = 100 * heard / max(n, 1)
        print(f"   {group}: heard right {pct:.1f}% of the time ({n} decisions)")
        if group == "OVS test videos":
            ovs_pct = pct
    if all_ms:
        print(f"   Speed: {np.median(all_ms):.0f} ms per decision on this computer "
              f"(a new decision every {DL.Brain(det).hop:.2f} s)")
    if ovs_pct is not None and ovs_pct < PASS_PCT:
        problems.append(f"OVS replay was {ovs_pct:.0f}%, expected about 90%")

    print()
    if problems:
        print("RESULT: needs attention")
        for p in problems:
            print(f"   - {p}")
    else:
        print("RESULT: everything works, and this is version 4 (the robust 90%+ version).")
        print("Next: bash start.sh --no-video   (then bash start.sh for videos in the glasses)")


if __name__ == "__main__":
    main()
