"""
replay_ovs.py  --  Replay the OVS test clips through the detector's own code.

The detector normalizes loudness live, which is not what training did (ffmpeg
loudnorm on whole files). This script shows how much that costs. It runs every
wav in ovs_test_segmented/<class>/ through the same Pipeline the detector uses,
once per --norm mode, and prints how many windows got the right label and
whether the right video would have started.

Run from the folder that holds finetuned_model/ and yamnet_full_model/:
    python replay_ovs.py
    python replay_ovs.py --clips ovs_test_segmented --gain-db -20
"""

import argparse
import os

import numpy as np

import detector as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="ovs_test_segmented")
    ap.add_argument("--model-dir", default="finetuned_model")
    ap.add_argument("--yamnet-dir", default="yamnet_full_model")
    ap.add_argument("--hop", type=float, default=0.25)
    ap.add_argument("--gain-db", type=float, default=0.0,
                    help="change the clip volume first, to imitate a quieter or louder mic")
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "classes.txt")) as f:
        classes = [line.strip() for line in f if line.strip()]
    triggers = [c for c in classes if c not in D.NEVER_TRIGGER]
    head = D.NumpyHead(os.path.join(args.model_dir, "head_weights.npz"))
    embed = D.YamnetEmbedder(args.yamnet_dir)

    clips = []
    for cls in sorted(os.listdir(args.clips)):
        folder = os.path.join(args.clips, cls)
        if cls in classes and os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.lower().endswith(".wav"):
                    clips.append((cls, os.path.join(folder, name)))
    gain = 10.0 ** (args.gain_db / 20.0)
    audio = [(cls, np.clip(D.read_wav(path) * gain, -1, 1).astype(np.float32)) for cls, path in clips]
    # Most clips are one short event. Put silence around those so each fills one window,
    # the way a single sniff in a quiet room would reach the device.
    usable, n_short = [], 0
    for cls, wav in audio:
        short = len(wav) < D.WINDOW_SAMPLES
        if short:
            n_short += 1
            pad = D.WINDOW_SAMPLES - len(wav)
            wav = np.pad(wav, (pad // 2, pad - pad // 2))
        usable.append((cls, wav, short))
    print(f"\n{len(clips)} clips, {n_short} shorter than one window (0.975 s) and padded with silence, "
          f"clip gain {args.gain_db:+.0f} dB\n")

    for mode in ("none", "agc"):
        per_class = {c: [0, 0, 0, 0] for c in triggers}   # windows right, windows, clips fired right, clips
        infer = []
        for cls, wav, short in usable:
            pipeline = D.Pipeline(embed, head, classes, D.LevelNormalizer(mode, hop=args.hop),
                                  D.Tracker(triggers), gate_db=-55.0)
            fired = set()
            for t, window in D.wav_windows(wav, args.hop):
                r = pipeline.step(window, t)
                per_class[cls][0] += r["label"] == cls
                per_class[cls][1] += 1
                if r["infer_ms"]:
                    infer.append(r["infer_ms"])
                if r["action"] and r["action"][0] == "play":
                    fired.add(r["action"][1])
            if not short:   # a one-window clip can't reach 2 agreeing windows
                per_class[cls][2] += cls in fired
                per_class[cls][3] += 1

        print(f"--norm {mode}")
        print(f"   {'class':<15}{'windows right':>16}{'right video started':>24}")
        total_right = total = 0
        for cls, (right, n, fired, n_clips) in per_class.items():
            if n:
                print(f"   {cls:<15}{right:>6}/{n:<5}{100 * right / n:>4.0f}%{fired:>14}/{n_clips} clips")
                total_right += right
                total += n
        print(f"   {'all':<15}{total_right:>6}/{total:<5}{100 * total_right / max(total, 1):>4.0f}%")
        print(f"   inference {np.median(infer):.1f} ms median, {np.percentile(infer, 95):.1f} ms p95 "
              f"(this machine, not the Pi)\n")


if __name__ == "__main__":
    main()
