"""
prepare_trials.py  --  makes the video file for every round of the study, then checks its timing.

Run once, after putting the database videos in experiment/videos/:
    python experiment/prepare_trials.py

For each sound it makes four files in experiment/trials/:
    <sound>_alone.mp4      the sound, glasses stay black
    <sound>_sync.mp4       the sound and the calming video together, exactly as in the database
    <sound>_late500.mp4    the same, but the picture starts 500 ms after the sound
    <sound>_late1000.mp4   the same, but the picture starts 1000 ms after the sound
plus practice_alone.mp4 and practice_sync.mp4.

Sound and picture live in the same file, so the video player keeps them locked together.
The only thing that changes between the four versions is when the picture starts.
Every file starts with 1 s of black and silence and ends with 0.7 s of black and silence.

At the end it measures each file and prints when the picture really starts after the sound.
Those numbers go in the paper. Everything is also saved in experiment/trials/manifest.json.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study_config as C  # noqa: E402

W, H = C.VIDEO_SIZE


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found. Windows: winget install Gyan.FFmpeg   (then reopen the terminal)")


def find_source(videos_dir, vid, suffix):
    want = f"{vid}_{suffix}".lower()
    for path in sorted(glob.glob(os.path.join(videos_dir, "*"))):
        if os.path.splitext(os.path.basename(path))[0].lower() == want:
            return path
    return None


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace")


def duration_sec(ffmpeg, path):
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", run([ffmpeg, "-hide_banner", "-i", path]).stderr)
    if not m:
        sys.exit(f"Couldn't read the length of {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def first_time(ffmpeg, path, kind):
    """When the first video frame or audio sample sits in the file, in seconds.
    The difference between the two is the database's own sound-picture alignment, which we keep."""
    if kind == "v":
        cmd = [ffmpeg, "-hide_banner", "-i", path, "-map", "0:v:0", "-frames:v", "1",
               "-vf", "showinfo", "-f", "null", "-"]
    else:
        cmd = [ffmpeg, "-hide_banner", "-i", path, "-map", "0:a:0", "-t", "0.2",
               "-af", "ashowinfo", "-f", "null", "-"]
    m = re.search(r"pts_time:\s*(-?[\d.]+)", run(cmd).stderr)
    return float(m.group(1)) if m else 0.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def render(ffmpeg, src, out, delay_ms, rel, dur):
    """rel = when the picture starts minus when the sound starts, in the original file."""
    d = 0.0 if delay_ms is None else delay_ms / 1000
    v_start = C.LEAD_SEC + d + max(rel, 0.0)
    a_start = C.LEAD_SEC + max(-rel, 0.0)
    total = max(v_start, a_start) + dur + C.TAIL_SEC
    audio = (f"asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
             f"adelay={round(a_start * 1000)}:all=1,apad,atrim=duration={total:.3f}")
    if delay_ms is None:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={C.FPS}:d={total:.3f}", "-i", src,
               "-filter_complex", f"[0:v]format=yuv420p[v];[1:a:0]{audio}[a]"]
    else:
        video = (f"setpts=PTS-STARTPTS,fps={C.FPS},"
                 f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                 f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p,"
                 f"tpad=start_duration={v_start:.4f}:stop_mode=add:stop_duration={total:.3f}:color=black,"
                 f"trim=duration={total:.3f}")
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", src,
               "-filter_complex", f"[0:v:0]{video}[v];[0:a:0]{audio}[a]"]
    cmd += ["-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-g", str(C.FPS), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
    r = run(cmd)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed on {os.path.basename(out)}:\n{r.stderr[-1500:]}")
    return v_start, a_start, total


def first_lit(ffmpeg, path, seconds=None):
    """Time of the first picture that isn't black (some database videos open on a few black frames)."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"] + (["-t", str(seconds)] if seconds else [])
    cmd += ["-i", path, "-map", "0:v:0", "-vf", f"setpts=PTS-STARTPTS,fps={C.FPS},scale=64:36,format=gray",
            "-f", "rawvideo", "-"]
    frames = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8).reshape(-1, 64 * 36)
    lit = np.nonzero(frames.max(axis=1) > 40)[0]
    return lit[0] / C.FPS if len(lit) else None


def measure(ffmpeg, path):
    """Decode the finished file: when does the first non-black picture appear, and the first sound?"""
    t_pic = first_lit(ffmpeg, path)
    snd = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", path, "-map", "0:a:0",
                          "-ac", "1", "-ar", "48000", "-f", "s16le", "-"], capture_output=True).stdout
    x = np.abs(np.frombuffer(snd, np.int16).astype(np.int32))
    loud = np.nonzero(x > 16)[0]
    t_snd = loud[0] / 48000 if len(loud) else None
    return t_pic, t_snd


def main():
    ap = argparse.ArgumentParser(description="Make and check the study's round videos.")
    ap.add_argument("--videos", default=os.path.join(HERE, "videos"), help="where the database videos are")
    ap.add_argument("--out", default=os.path.join(HERE, "trials"))
    ap.add_argument("--suffix", default="P", help=argparse.SUPPRESS)   # P = calming video (for tests: O)
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="remake just these sounds (e.g. chewing practice); the others are kept")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.videos, exist_ok=True)
    needed = dict(C.SOUNDS)
    needed["practice"] = C.PRACTICE
    if args.only:
        unknown = [n for n in args.only if n not in needed]
        if unknown:
            sys.exit(f"Unknown name(s): {', '.join(unknown)}. Choose from: {', '.join(needed)}")
        needed = {n: v for n, v in needed.items() if n in args.only}
    sources, missing = {}, []
    for name, vid in needed.items():
        src = find_source(args.videos, vid, args.suffix)
        if src:
            sources[name] = src
        else:
            missing.append(f"{vid}_{args.suffix}  ({name})")
    if missing:
        print("Missing from", args.videos)
        for m in missing:
            print("   ", m)
        sys.exit("Download them from https://osf.io/3ysfh/ and run this again.")

    jobs = []
    for name in C.SOUNDS:
        for cond, delay in C.CONDITIONS.items():
            jobs.append((name, cond, delay))
    jobs += [("practice", "alone", None), ("practice", "sync", 0)]
    jobs = [j for j in jobs if j[0] in needed]

    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = {"lead_sec": C.LEAD_SEC, "tail_sec": C.TAIL_SEC, "fps": C.FPS, "trials": {}}
    if args.only and os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest["trials"] = json.load(f).get("trials", {})      # keep the sounds not remade
    info = {}
    print("Making the round videos (a few minutes)...\n")
    print(f"{'file':<26}{'picture starts after sound':>28}   check")
    for name, cond, delay in jobs:
        src = sources[name]
        if name not in info:
            rel = first_time(ffmpeg, src, "v") - first_time(ffmpeg, src, "a")
            info[name] = {"rel": rel, "dur": duration_sec(ffmpeg, src), "sha256": sha256(src),
                          "dark_open": first_lit(ffmpeg, src, seconds=5) or 0.0}
        rel, dur, dark_open = info[name]["rel"], info[name]["dur"], info[name]["dark_open"]
        fname = f"{name}_{cond}.mp4"
        out = os.path.join(args.out, fname)
        v_start, a_start, total = render(ffmpeg, src, out, delay, rel, dur)
        t_pic, t_snd = measure(ffmpeg, out)

        # Sound must start on time, never early. The picture must start at the planned delay.
        snd_ok = t_snd is not None and t_snd >= a_start - 0.03
        if delay is None:
            measured = None
            ok = snd_ok and t_pic is None
            shown = "no picture"
        else:
            measured = None if t_pic is None else round((t_pic - dark_open - a_start - rel) * 1000)
            ok = snd_ok and measured is not None and abs(measured - delay) <= 40
            shown = f"{measured} ms (planned {delay})" if measured is not None else "picture not found"
        print(f"{fname:<26}{shown:>28}   {'OK' if ok else 'CHECK BY EYE'}")
        manifest["trials"][f"{name}/{cond}"] = {
            "file": fname, "sound": name, "video": os.path.basename(src), "condition": cond,
            "delay_ms": delay, "measured_delay_ms": measured, "length_sec": round(total, 3),
            "source_sha256": info[name]["sha256"], "database_av_offset_ms": round(rel * 1000, 1),
            "video_opens_on_black_ms": round(dark_open * 1000),
            "ok": bool(ok),
        }

        with open(manifest_path, "w") as f:                       # saved after every file
            json.dump(manifest, f, indent=2)

    all_jobs = [f"{s}/{c}" for s in C.SOUNDS for c in C.CONDITIONS] + ["practice/alone", "practice/sync"]
    not_made = [k for k in all_jobs if k not in manifest["trials"]]
    bad = [k for k, t in manifest["trials"].items() if not t["ok"]]
    print()
    if bad:
        print("Some files need a look (play them and watch when the picture starts):", ", ".join(bad))
    if not_made:
        print("Still to make:", ", ".join(sorted({k.split('/')[0] for k in not_made})))
    elif not bad:
        print("All rounds made, and every picture starts within one video frame of the plan.")
    print("Saved in", args.out)


if __name__ == "__main__":
    main()
