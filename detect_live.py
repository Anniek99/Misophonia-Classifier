"""
detect_live.py  --  TheraPhono on the device: listen, decide, show the matching video.

Needs numpy plus a TFLite runtime, not full TensorFlow, so it runs on the Raspberry Pi.
It uses what train_device_model.py saved in device_model/:
    yamnet_embed.tflite   YAMNet as a small file
    head.npz              the trained classifier (plain numbers)
    classes.txt, settings.json
And one calming video per trigger in pavs_videos/, named after the sound:
    wet_chewing.mp4, gulping.mp4, fork_scraping.mp4, pen_clicking.mp4, sniffling.mp4

Run:
    python detect_live.py --list-mics            see which microphones are plugged in
    python detect_live.py --calibrate            set the mic volume once (10 seconds)
    python detect_live.py --no-video             live, just print what it hears
    python detect_live.py                        live, with videos (needs mpv installed)
    python detect_live.py --file "OVS Videos/Vid20_O.MOV"     replay a file, no mic needed
    python detect_live.py --log run1.csv         also save every decision (labels only, never audio)
While it runs live: press Enter to pause or resume. A button on GPIO 17 does the same on the Pi.

How it decides (all numbers live in device_model/settings.json):
  - Every quarter second (hop_sec) it looks at the last 0.975 s of sound and scores each sound.
  - The steady answer is the average of the scores from the last ~3 s (span_sec).
  - Quick start: if nothing is showing and a single score is very sure (quick_start, 0.8),
    the video starts right away instead of waiting for the average.
  - Loudness check: a video only STARTS if the sound is at least gate_margin_db (10 dB) louder
    than the room's background over the last 10 s. This cuts false alarms in quiet rooms.
  - Once a video is showing, the average decides: it keeps going, switches to another trigger,
    or stops after hold_sec (2 s) with no trigger.
  - Only the sounds in active_triggers (the wearer's own list) can start a video.
  - Privacy: audio only ever sits in memory. Nothing is recorded or sent anywhere.
"""

import argparse
import collections
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "device_model")
VIDEO_DIR = os.path.join(HERE, "pavs_videos")
SR = 16000
CHUNK = 15600                 # 0.975 s, exactly one YAMNet window
WIN_SEC = 0.96


# ------------------------------------------------------------------- model

def load_interpreter(path):
    """Use whichever TFLite runtime is installed."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
    it = Interpreter(model_path=path, num_threads=2)
    it.allocate_tensors()
    return it


class Detector:
    """0.975 s of audio in, one score per sound out.

    Version 3: YAMNet (.tflite) + one classifier (head.npz).
    Version 4 (when yamnet_lora.tflite and trigger_head.npz are in device_model/): two steps.
      Step 1 "is this a trigger at all?": YAMNet post-trained with LoRA + trigger_head.npz.
              It learned from thousands of everyday sounds what a trigger is NOT.
      Step 2 "which trigger?": the version 3 YAMNet + head.npz, unchanged.
    The scores still add up to 1: the trigger scores add up to step 1's answer, split between
    the five triggers the way step 2 splits them. A trigger is heard when the trigger scores add
    up to at least trigger_threshold (settings.json)."""
    def __init__(self, model_dir=MODEL_DIR):
        self.it = load_interpreter(os.path.join(model_dir, "yamnet_embed.tflite"))
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]
        h = np.load(os.path.join(model_dir, "head.npz"))
        self.mean, self.scale = h["mean"], h["scale"]
        self.coef, self.bias = h["coef"], h["intercept"]
        self.classes = open(os.path.join(model_dir, "classes.txt")).read().split()
        self.settings = json.load(open(os.path.join(model_dir, "settings.json")))
        self.triggers = set(self.settings["triggers"])
        self.trig_idx = [i for i, c in enumerate(self.classes) if c in self.triggers]
        self.rest_idx = [i for i in range(len(self.classes)) if i not in self.trig_idx]
        lora = os.path.join(model_dir, "yamnet_lora.tflite")
        th = os.path.join(model_dir, "trigger_head.npz")
        self.two_step = (os.path.exists(lora) and os.path.exists(th)
                         and self.settings.get("two_step", True))
        self.threshold = None
        if self.two_step:
            self.it2 = load_interpreter(lora)
            self.inp2 = self.it2.get_input_details()[0]["index"]
            self.out2 = self.it2.get_output_details()[0]["index"]
            t = np.load(th)
            self.t_mean, self.t_scale = t["mean"], t["scale"]
            self.t_coef, self.t_bias = t["coef"], t["intercept"]
            self.threshold = float(self.settings.get("trigger_threshold", 0.2))

    @staticmethod
    def _softmax(z):
        z = np.exp(z - z.max())
        return z / z.sum()

    def scores(self, chunk):
        chunk = chunk.astype(np.float32)
        self.it.set_tensor(self.inp, chunk)
        self.it.invoke()
        e = self.it.get_tensor(self.out)
        p = self._softmax(((e - self.mean) / self.scale) @ self.coef.T + self.bias)
        if not self.two_step:
            return p
        self.it2.set_tensor(self.inp2, chunk)
        self.it2.invoke()
        e2 = self.it2.get_tensor(self.out2)
        q = self._softmax(((e2 - self.t_mean) / self.t_scale) @ self.t_coef.T + self.t_bias)
        out = np.zeros_like(p)
        share = p[self.trig_idx] / max(float(p[self.trig_idx].sum()), 1e-9)
        out[self.trig_idx] = float(q[self.trig_idx].sum()) * share
        out[self.rest_idx] = q[self.rest_idx]
        return out

    def trigger_total(self, v):
        return float(v[self.trig_idx].sum())

    def decide(self, v):
        """The sound it hears, from a set of scores (one guess or an average)."""
        if self.threshold is None:
            return int(v.argmax())
        if self.trigger_total(v) >= self.threshold:
            return self.trig_idx[int(np.argmax(v[self.trig_idx]))]
        return self.rest_idx[int(np.argmax(v[self.rest_idx]))]


class Brain:
    """The decision rules described at the top of this file."""
    def __init__(self, det):
        s = det.settings
        self.det = det
        self.hop = float(s.get("hop_sec", 0.24))
        self.span = float(s.get("span_sec", 2.88))
        self.quick = float(s.get("quick_start", 0.8))
        self.margin = float(s.get("gate_margin_db", 10.0))
        self.hold = float(s.get("hold_sec", 2.0))
        active = set(s.get("active_triggers", s["triggers"])) & det.triggers
        self.active = {i for i, c in enumerate(det.classes) if c in active}
        self.hist = collections.deque()             # (end time, scores)
        self.audio = np.zeros(0, np.float32)        # last 10 s, for the loudness check
        self.shown = None
        self.last_trigger = -1e9
        self.paused = False

    def _loud(self):
        n = int(0.05 * SR)
        a = self.audio[len(self.audio) % n:]
        if len(a) < n:
            return False
        db = 20 * np.log10(np.sqrt((a.reshape(-1, n) ** 2).mean(1)) + 1e-9)
        recent = db[-int(round(WIN_SEC / 0.05)):]
        return bool(recent.max() >= np.percentile(db, 10) + self.margin)

    def step(self, t_end, chunk, new_audio):
        """One decision. t_end = time of the newest sample. Returns (shown label or None, avg, scores, loud)."""
        self.audio = np.concatenate([self.audio, new_audio])[-10 * SR:]
        p = self.det.scores(chunk)
        self.hist.append((t_end, p))
        while self.hist and self.hist[0][0] - WIN_SEC < t_end - self.span - 1e-6:
            self.hist.popleft()
        avg = np.mean([h[1] for h in self.hist], axis=0)
        a, one = self.det.decide(avg), self.det.decide(p)
        sure = self.det.trigger_total(p) if self.det.threshold is not None else p[one]
        loud = self._loud()
        if self.paused:
            self.shown = None
        elif self.shown is None:
            if a in self.active and loud:
                self.shown = a
            elif one in self.active and sure >= self.quick and loud:
                self.shown = one
            if self.shown is not None:
                self.last_trigger = t_end
        else:
            if a in self.active:
                self.shown, self.last_trigger = a, t_end
            elif t_end - self.last_trigger >= self.hold:
                self.shown = None
        label = self.det.classes[self.shown] if self.shown is not None else None
        return label, avg, p, loud


# ------------------------------------------------------------------- audio

def p95_db(x):
    n = int(0.05 * SR)
    fr = x[: len(x) // n * n].reshape(-1, n)
    return float(np.percentile(20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9), 95))


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found. Install it (sudo apt install ffmpeg) or pip install imageio-ffmpeg")


def read_file_16k(path):
    """Decode any audio/video file to 16 kHz mono, with no loudness change (like a live mic)."""
    raw = subprocess.run([find_ffmpeg(), "-loglevel", "error", "-i", path, "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], check=True,
                         stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


# ------------------------------------------------------------------- video

class Player:
    """One mpv window stays open the whole time. Switching videos is a single command to the
    running player, so there's no start-up delay. Between triggers it shows black."""
    BLACK = "av://lavfi:color=c=black:s=1280x720"

    def __init__(self, enabled, screen=None):
        self.showing = None
        self.proc = None
        self.pipe = None
        mpv = shutil.which("mpv") if enabled else None
        if enabled and not mpv:
            print("mpv not found, so no videos will show. On the Pi: sudo apt install mpv")
        if not mpv:
            return
        if os.name == "nt":
            self.ipc = r"\\.\pipe\theraphono-mpv"
        else:
            self.ipc = os.path.join(tempfile.gettempdir(), "theraphono-mpv.sock")
            if os.path.exists(self.ipc):
                os.remove(self.ipc)
        extra = [f"--screen={screen}", f"--fs-screen={screen}"] if screen is not None else []
        self.proc = subprocess.Popen([mpv, *extra, "--idle=yes", "--force-window=yes", "--fs",
                                      "--no-audio", "--loop-file=inf", "--no-osc",
                                      "--osd-level=0", "--really-quiet", "--keep-open=yes",
                                      f"--input-ipc-server={self.ipc}", self.BLACK])
        for _ in range(100):                      # wait up to 5 s for the player to be ready
            try:
                self._connect()
                break
            except OSError:
                time.sleep(0.05)
        self.videos = {}
        for f in os.listdir(VIDEO_DIR) if os.path.isdir(VIDEO_DIR) else []:
            self.videos[os.path.splitext(f)[0]] = os.path.join(VIDEO_DIR, f)

    def _connect(self):
        if os.name == "nt":
            self.pipe = open(self.ipc, "r+b", buffering=0)
        else:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(self.ipc)
            s.setblocking(False)
            self.pipe = s

    def _send(self, *command):
        if not self.pipe:
            return
        msg = (json.dumps({"command": list(command)}) + "\n").encode()
        try:
            if os.name == "nt":
                self.pipe.write(msg)
            else:
                self.pipe.sendall(msg)
                try:
                    self.pipe.recv(65536)          # throw away mpv's replies
                except BlockingIOError:
                    pass
        except OSError:
            pass

    def show(self, label):
        if label == self.showing:
            return
        self.showing = label
        if label is None:
            self._send("loadfile", self.BLACK, "replace")
        elif label in getattr(self, "videos", {}):
            self._send("loadfile", self.videos[label], "replace")

    def close(self):
        if self.proc:
            self.proc.terminate()


# --------------------------------------------------------------------- run

def run(brain, chunks, player, log_rows, t0, quiet_print=False):
    """chunks yields (time of newest sample, last 0.975 s of audio, newly arrived audio)."""
    decisions = []
    for t, chunk, new in chunks:
        start = time.perf_counter()
        label, avg, p, loud = brain.step(t, chunk, new)
        ms = (time.perf_counter() - start) * 1000
        sent = time.perf_counter()
        player.show(label)
        heard = brain.det.classes[brain.det.decide(avg)]
        decisions.append((t, label, heard, ms))
        if not quiet_print:
            pause = "  [paused]" if brain.paused else ""
            print(f"{t:7.2f}s  hears: {heard:<14} showing: {label or '-':<14} ({ms:.0f} ms){pause}")
        if log_rows is not None:
            log_rows.append([f"{time.time()-t0:.3f}", f"{t:.3f}", heard, label or "-", int(loud),
                             f"{ms:.1f}"] + [f"{v:.3f}" for v in avg])
    return decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="replay this audio/video file instead of the microphone")
    ap.add_argument("--no-video", action="store_true", help="just print, don't show videos")
    ap.add_argument("--mic", default=None, help="microphone number or name (see --list-mics)")
    ap.add_argument("--list-mics", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="set the mic volume (10 s)")
    ap.add_argument("--log", default=None, help="save every decision (labels only) to this CSV")
    ap.add_argument("--button-pin", type=int, default=17, help="GPIO pin for the pause button")
    ap.add_argument("--screen", type=int, default=None,
                    help="which screen shows the video (0, 1...), if it lands on the wrong one")
    args = ap.parse_args()

    if args.list_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return

    det = Detector()
    target = float(det.settings.get("target_p95_db", -22.0))
    settings_path = os.path.join(MODEL_DIR, "settings.json")

    if args.calibrate:
        import sounddevice as sd
        print("Calibrating. For the next 10 seconds, make trigger sounds at a normal")
        print("distance from the mic: click a pen, chew, sniff. Starting in 2 seconds...")
        time.sleep(2)
        rec = sd.rec(10 * SR, samplerate=SR, channels=1, dtype="float32", device=args.mic)
        sd.wait()
        gain = float(np.clip(target - p95_db(rec[:, 0]), -20, 40))
        det.settings["mic_gain_db"] = gain
        json.dump(det.settings, open(settings_path, "w"), indent=2)
        print(f"Done. Mic gain set to {gain:+.1f} dB and saved in settings.json.")
        return

    brain = Brain(det)
    hop_n = int(round(brain.hop * SR))
    log_rows = [] if args.log else None
    t0 = time.time()
    print(f"Active triggers: {', '.join(det.classes[i] for i in sorted(brain.active))}")

    if args.file:
        player = Player(enabled=not args.no_video, screen=args.screen)
        x = read_file_16k(args.file)
        gain = float(np.clip(target - p95_db(x), -20, 40))
        x = np.clip(x * 10 ** (gain / 20), -1, 1).astype(np.float32)
        print(f"Replaying {os.path.basename(args.file)} ({len(x)/SR:.1f} s, gain {gain:+.1f} dB)")

        def file_chunks():
            prev = 0
            for end in range(CHUNK, len(x) + 1, hop_n):
                yield end / SR, x[end - CHUNK:end], x[prev:end]
                prev = end
                if not args.no_video:
                    time.sleep(brain.hop)            # play in real time when showing videos

        decisions = run(brain, file_chunks(), player, log_rows, t0)
        player.close()
        if decisions:
            ms = np.array([d[3] for d in decisions])
            print(f"\n{len(decisions)} decisions, {np.median(ms):.0f} ms each (median) on this computer")
            try:
                sys.path.insert(0, HERE)
                import run_test as RT
                truth = RT.VIDEO_TO_SOUND.get(RT.video_key(args.file))
            except Exception:
                truth = None
            folder = os.path.basename(os.path.dirname(os.path.abspath(args.file)))
            if not truth and folder in det.classes:
                truth = folder                      # e.g. my_test/pen_clicking/clip.m4a
            if truth:
                right = np.mean([d[1] == truth for d in decisions])
                first = next((d[0] for d in decisions if d[1] == truth), None)
                print(f"This is a {truth} video: the right video was showing for {right*100:.0f}% "
                      f"of decisions" + (f", first shown at {first:.2f} s." if first else "."))
    else:
        import sounddevice as sd
        player = Player(enabled=not args.no_video, screen=args.screen)
        gain = 10 ** (float(det.settings.get("mic_gain_db", 0.0)) / 20)

        def toggle():
            brain.paused = not brain.paused
            print("PAUSED" if brain.paused else "RESUMED")

        def keyboard():
            for _ in sys.stdin:
                toggle()
        threading.Thread(target=keyboard, daemon=True).start()
        try:
            from gpiozero import Button
            btn = Button(args.button_pin)
            btn.when_pressed = toggle
        except Exception:
            pass                                    # no button wired, or not on a Pi

        q = collections.deque()

        def callback(indata, frames, time_info, status):
            q.append(np.clip(indata[:, 0] * gain, -1, 1).astype(np.float32))

        def live_chunks():
            buf = np.zeros(CHUNK, np.float32)
            start = time.time()
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=hop_n,
                                device=args.mic, callback=callback):
                print("Listening. Press Enter to pause or resume, Ctrl+C to stop.")
                while True:
                    while not q:
                        time.sleep(0.003)
                    block = q.popleft()
                    buf = np.concatenate([buf, block])[-CHUNK:]
                    yield time.time() - start, buf, block

        try:
            run(brain, live_chunks(), player, log_rows, t0)
        except KeyboardInterrupt:
            pass
        finally:
            player.close()

    if args.log:
        with open(args.log, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clock_sec", "audio_sec", "hears", "showing", "loud_enough", "ms"]
                       + [f"p_{c}" for c in det.classes])
            w.writerows(log_rows)
        print(f"Saved {args.log}")


if __name__ == "__main__":
    main()
