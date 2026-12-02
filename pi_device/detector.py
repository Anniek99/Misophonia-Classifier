"""
detector.py  --  Listen, name the trigger sound, play the matching video.

The microphone feeds 0.975 s windows to YAMNet. The trained head labels each
window. When the same trigger shows up a few windows in a row, the matching
video from videos/<class>.mp4 plays on the glasses until the sound stops.

Run from the folder that holds finetuned_model/, yamnet_full_model/ and videos/:
    python detector.py --levels              just print mic loudness, no model
    python detector.py --no-video --verbose  classify the mic, print every window
    python detector.py                       the real thing
    python detector.py --wav clip.wav        replay a 16-bit wav through the same code

Differences from simulate_realtime.py (the validated laptop simulation):
  - 'speech' never fires here. In the simulation it could.
  - A video stays up while its sound keeps being heard, and stops --hold seconds
    after the last matching window. The simulation used a fixed 3 s hold.
  - There's a silence gate and live level normalization. Training used ffmpeg
    loudnorm on whole files, which a live stream can't do. Check this by
    replaying the OVS clips with --wav.
"""

import argparse
import csv
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import wave
from collections import deque

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 15600      # 0.975 s, exactly one YAMNet embedding row
NEVER_TRIGGER = ("speech", "other")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")
HERE = os.path.dirname(os.path.abspath(__file__))


def dbfs(x):
    """RMS level of a window in dB relative to full scale."""
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20.0 * np.log10(rms) if rms > 1e-10 else -200.0


# ------------------------------------------------------------------ the head

class NumpyHead:
    """The trained classifier head, run in numpy. Returns probabilities."""

    def __init__(self, npz_path):
        w = np.load(npz_path)
        self.W1, self.b1, self.W2, self.b2 = w["W1"], w["b1"], w["W2"], w["b2"]

    def probs(self, embedding):
        logits = np.maximum(embedding @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2
        e = np.exp(logits - logits.max())   # the head outputs logits, so softmax here
        return e / e.sum()


# ------------------------------------------------------- level normalization

class LevelNormalizer:
    """Brings live audio toward the loudness the training clips had.

    agc:   slowly tracks the power of windows that passed the silence gate and
           scales toward target_db. Gain is capped so silence isn't blown up.
    fixed: one constant gain.
    none:  audio passes through untouched.
    """

    def __init__(self, mode="agc", target_db=-23.0, agc_seconds=10.0, hop=0.25,
                 max_gain_db=40.0, gain_db=0.0):
        self.mode = mode
        self.target_db = target_db
        self.max_gain_db = max_gain_db
        self.gain_db = gain_db
        self.alpha = 1.0 - np.exp(-hop / max(agc_seconds, 1e-3))
        self.power = None

    def current_gain_db(self):
        if self.mode == "fixed":
            return self.gain_db
        if self.mode == "none" or self.power is None:
            return 0.0
        level_db = 10.0 * np.log10(max(self.power, 1e-20))
        return float(min(self.target_db - level_db, self.max_gain_db))

    def apply(self, window):
        if self.mode == "agc":
            p = float(np.mean(np.square(window, dtype=np.float64)))
            self.power = p if self.power is None else self.power + self.alpha * (p - self.power)
        gain = 10.0 ** (self.current_gain_db() / 20.0)
        return np.clip(window * gain, -1.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------- tracker

class Tracker:
    """Decides when a video starts, switches and stops. Pure logic, no audio or video.

    update(label, now) returns None, ("play", cls) or ("stop", None).
    """

    def __init__(self, triggers, agree=2, hold=3.0, min_hold=1.0):
        self.triggers = set(triggers)
        self.agree = agree
        self.hold = hold
        self.min_hold = min_hold
        self.playing = None
        self.started = 0.0
        self.last_seen = 0.0
        self.streak_label = None
        self.streak = 0

    def update(self, label, now):
        if label in self.triggers:
            self.streak = self.streak + 1 if label == self.streak_label else 1
            self.streak_label = label
        else:
            self.streak_label, self.streak = None, 0
        agreed = self.streak >= self.agree

        if self.playing is None:
            if agreed:
                return self._start(label, now)
            return None

        if label == self.playing:
            self.last_seen = now
            return None

        played_long_enough = now - self.started >= self.min_hold
        if agreed and played_long_enough:
            return self._start(label, now)
        if now - self.last_seen > self.hold and played_long_enough:
            self.playing = None
            return ("stop", None)
        return None

    def _start(self, label, now):
        self.playing = label
        self.started = self.last_seen = now
        return ("play", label)


# ------------------------------------------------------------------ embedder

class YamnetEmbedder:
    """Full YAMNet through TensorFlow. Same embeddings the head was trained on."""

    def __init__(self, yamnet_dir):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        self.tf = tf
        if os.path.exists(os.path.join(yamnet_dir, "saved_model.pb")):
            print(f"Loading YAMNet from {yamnet_dir} ...")
            self.model = tf.saved_model.load(yamnet_dir)
        else:
            print(f"No saved_model.pb in {yamnet_dir}. Downloading YAMNet from tfhub.dev ...")
            import tensorflow_hub as hub
            self.model = hub.load("https://tfhub.dev/google/yamnet/1")
        # The first call is slow, so get it out of the way before listening.
        self(np.zeros(WINDOW_SAMPLES, dtype=np.float32))

    def __call__(self, window):
        _, embeddings, _ = self.model(self.tf.constant(window, dtype=self.tf.float32))
        return embeddings.numpy().mean(axis=0)


# ------------------------------------------------------------------ pipeline

class Pipeline:
    """One window in, one decision out: gate, normalize, embed, classify, track."""

    def __init__(self, embed, head, classes, normalizer, tracker, gate_db=-55.0, min_prob=0.0):
        self.embed = embed
        self.head = head
        self.classes = classes
        self.normalizer = normalizer
        self.tracker = tracker
        self.gate_db = gate_db
        self.min_prob = min_prob

    def step(self, window, now):
        level = dbfs(window)
        infer_ms = 0.0
        if level < self.gate_db:
            label, prob = "other", 1.0   # too quiet to be anything, skip the model
        else:
            t0 = time.perf_counter()
            p = self.head.probs(self.embed(self.normalizer.apply(window)))
            infer_ms = (time.perf_counter() - t0) * 1000.0
            top = int(np.argmax(p))
            label, prob = self.classes[top], float(p[top])
            if prob < self.min_prob:
                label = "other"
        return {"label": label, "prob": prob, "level_db": level, "infer_ms": infer_ms,
                "action": self.tracker.update(label, now)}


# --------------------------------------------------------------------- video

def running_in_wsl():
    return "microsoft" in platform.uname().release.lower()


class MpvPlayer:
    """One mpv process that stays open. Videos switch over its socket.

    Starting mpv fresh for every trigger costs about half a second. Sending a
    command to one that's already open takes a few milliseconds.
    """

    def __init__(self, sock_path="/tmp/theraphono-mpv.sock", screen=None, wsl=None):
        self.sock_path = sock_path
        wsl = running_in_wsl() if wsl is None else wsl
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        args = ["mpv", "--idle=yes", "--force-window=yes", "--no-audio", "--loop-file=inf",
                "--no-osc", "--osd-level=0", "--cursor-autohide=always",
                f"--input-ipc-server={sock_path}"]
        if wsl:
            # Windows ignores where Linux asks to put a window, and fullscreen lands on
            # the laptop. So open a fixed-size borderless window and have Windows move
            # it onto the glasses. Without auto-window-resize=no, mpv re-centers the
            # window on every new video and it slides off the glasses.
            args += ["--no-border", "--title=theraphono", "--keepaspect-window=no",
                     "--auto-window-resize=no", "--geometry=1920x1080"]
        else:
            args += ["--fs"]
            if screen is not None:
                args += [f"--screen={screen}", f"--fs-screen={screen}"]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 10
        while not os.path.exists(sock_path):
            if self.proc.poll() is not None or time.time() > deadline:
                sys.exit("mpv didn't start. Try running:  mpv --fs videos/sniffling.mp4")
            time.sleep(0.05)
        if wsl:
            self._move_to_glasses()

    def _move_to_glasses(self):
        helper = os.path.join(HERE, "move_to_glasses.ps1")
        if not (os.path.exists(helper) and shutil.which("powershell.exe")):
            print("Note: move_to_glasses.ps1 not found, so the video stays on the laptop screen.")
            return
        win_path = subprocess.run(["wslpath", "-w", helper], capture_output=True, text=True).stdout.strip()
        out = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                              "-File", win_path], capture_output=True, text=True)
        print(out.stdout.strip() or out.stderr.strip())

    def command(self, *cmd):
        """Send one command on a fresh connection. Returns how long it took in ms."""
        t0 = time.perf_counter()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(self.sock_path)
                s.sendall((json.dumps({"command": list(cmd)}) + "\n").encode())
                s.recv(4096)
        except OSError as e:
            print(f"mpv command failed: {e}")
        return (time.perf_counter() - t0) * 1000.0

    def play(self, path):
        return self.command("loadfile", path, "replace")

    def stop(self):
        return self.command("stop")

    def close(self):
        # Ctrl+C reaches mpv too, so it may already be gone.
        if self.proc.poll() is None:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(self.sock_path)
                    s.sendall(b'{"command":["quit"]}\n')
            except OSError:
                pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def find_videos(folder, classes):
    """Map each trigger class to videos/<class>.<ext> if that file exists."""
    found = {}
    for cls in classes:
        if cls in NEVER_TRIGGER:
            continue
        for ext in VIDEO_EXTENSIONS:
            path = os.path.join(folder, cls + ext)
            if os.path.exists(path):
                found[cls] = os.path.abspath(path)
                break
    return found


# --------------------------------------------------------------------- audio

class MicSource:
    """Live microphone. Keeps the newest couple of seconds in a ring buffer."""

    def __init__(self, device=None):
        import sounddevice as sd
        self.sd = sd
        self.lock = threading.Lock()
        self.stream = None
        native = int(sd.query_devices(device, "input")["default_samplerate"])
        last_error = None
        for rate in dict.fromkeys((SAMPLE_RATE, native)):   # 16 kHz first, then the mic's own rate
            try:
                self.stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                             device=device, callback=self._callback)
                self.rate = rate
                break
            except Exception as e:
                last_error = e
        if self.stream is None:
            sys.exit(f"Couldn't open the microphone: {last_error}\n"
                     "Run with --list-devices and pick one with --device N.")
        self.ring = np.zeros(self.rate * 2, dtype=np.float32)
        self.filled = 0
        self.stream.start()
        note = "" if self.rate == SAMPLE_RATE else f" (resampling from {self.rate} Hz)"
        print(f"Microphone open at {self.rate} Hz{note}")

    def _callback(self, indata, frames, time_info, status):
        x = indata[:, 0]
        with self.lock:
            n = min(len(x), len(self.ring))
            self.ring = np.roll(self.ring, -n)
            self.ring[-n:] = x[-n:]
            self.filled = min(self.filled + n, len(self.ring))

    def latest_window(self):
        """Newest 0.975 s as exactly 15,600 samples at 16 kHz, or None if not enough audio yet."""
        need = int(round(WINDOW_SAMPLES * self.rate / SAMPLE_RATE))
        with self.lock:
            if self.filled < need:
                return None
            x = self.ring[-need:].copy()
        if self.rate != SAMPLE_RATE:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(SAMPLE_RATE, self.rate)
            x = resample_poly(x, SAMPLE_RATE // g, self.rate // g).astype(np.float32)
        if len(x) >= WINDOW_SAMPLES:
            return x[-WINDOW_SAMPLES:]
        return np.pad(x, (WINDOW_SAMPLES - len(x), 0))

    def close(self):
        self.stream.stop()
        self.stream.close()


def read_wav(path):
    """Load a 16-bit PCM wav as float32 mono at 16 kHz."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            sys.exit(f"{path} isn't 16-bit PCM. Convert it with:\n"
                     f"  ffmpeg -i INPUT -vn -ac 1 -ar 16000 -c:a pcm_s16le out.wav")
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, rate)
        x = resample_poly(x, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return x


def wav_windows(wav, hop):
    """Yield (audio time, window) the way the live loop would see the file."""
    step = int(hop * SAMPLE_RATE)
    pos = WINDOW_SAMPLES
    while pos <= len(wav):
        yield pos / SAMPLE_RATE, wav[pos - WINDOW_SAMPLES:pos]
        pos += step


# ---------------------------------------------------------------------- main

class EventLog:
    COLUMNS = ["wall_time", "audio_time", "top_label", "top_prob", "level_db",
               "action", "infer_ms", "video_cmd_ms"]

    def __init__(self, path):
        self.file = open(path, "w", newline="") if path else None
        self.writer = csv.writer(self.file) if self.file else None
        if self.writer:
            self.writer.writerow(self.COLUMNS)

    def write(self, audio_time, result, action_text, video_ms):
        if self.writer:
            self.writer.writerow([f"{time.time():.3f}", f"{audio_time:.3f}", result["label"],
                                  f"{result['prob']:.3f}", f"{result['level_db']:.1f}", action_text,
                                  f"{result['infer_ms']:.1f}", f"{video_ms:.1f}"])
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


def handle(result, audio_time, player, videos, log, verbose):
    """Carry out the tracker's decision, print it and log it."""
    action = result["action"]
    action_text, video_ms = "", 0.0
    if action:
        kind, cls = action
        if kind == "play":
            action_text = f"play:{cls}"
            if player and cls in videos:
                video_ms = player.play(videos[cls])
            missing = "" if (cls in videos or not player) else "  (no video file for this class)"
            print(f"{audio_time:8.2f}s  PLAY  {cls}  (p={result['prob']:.2f}){missing}")
        else:
            action_text = "stop"
            if player:
                video_ms = player.stop()
            print(f"{audio_time:8.2f}s  STOP")
    elif verbose:
        print(f"{audio_time:8.2f}s  {result['level_db']:6.1f} dBFS  {result['label']:<14} "
              f"p={result['prob']:.2f}  {result['infer_ms']:5.1f} ms")
    log.write(audio_time, result, action_text, video_ms)


def show_levels(mic, hop):
    """Print live loudness with no model, so the silence gate can be set by looking."""
    print("Mic level, one line per window. Stay quiet, then make the sound. Ctrl+C to stop.")
    while True:
        time.sleep(hop)
        w = mic.latest_window()
        if w is not None:
            level = dbfs(w)
            print(f"{level:7.1f} dBFS  " + "#" * max(0, int((level + 80) / 2)))


def main():
    ap = argparse.ArgumentParser(description="TheraPhono detector: mic in, matching video out.")
    ap.add_argument("--wav", help="replay this 16-bit wav instead of the mic")
    ap.add_argument("--realtime", action="store_true", help="with --wav: pace it like live audio")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", help="microphone number or name from --list-devices")
    ap.add_argument("--levels", action="store_true", help="print mic loudness only, no model")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video", action="store_true", help="with --wav: play videos too")
    ap.add_argument("--screen", type=int, help="Pi: screen number of the glasses if not the main one")
    ap.add_argument("--log", help="write every window to this CSV")
    ap.add_argument("--verbose", action="store_true", help="print every window, not just events")
    ap.add_argument("--hop", type=float, default=0.25)
    ap.add_argument("--agree", type=int, default=2)
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--min-hold", type=float, default=1.0)
    ap.add_argument("--min-prob", type=float, default=0.0)
    ap.add_argument("--gate-db", type=float, default=-55.0)
    ap.add_argument("--norm", choices=("agc", "fixed", "none"), default="agc")
    ap.add_argument("--gain-db", type=float, default=0.0, help="gain for --norm fixed")
    ap.add_argument("--target-db", type=float, default=-23.0)
    ap.add_argument("--agc-seconds", type=float, default=10.0)
    ap.add_argument("--model-dir", default="finetuned_model")
    ap.add_argument("--yamnet-dir", default="yamnet_full_model")
    ap.add_argument("--videos", default="videos")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    device = int(args.device) if args.device and args.device.isdigit() else args.device

    if args.levels:
        mic = MicSource(device)
        try:
            show_levels(mic, args.hop)
        except KeyboardInterrupt:
            pass
        finally:
            mic.close()
        return

    classes_path = os.path.join(args.model_dir, "classes.txt")
    npz_path = os.path.join(args.model_dir, "head_weights.npz")
    if not os.path.exists(classes_path):
        sys.exit(f"Missing {classes_path}. Run this from the folder that holds {args.model_dir}/.")
    with open(classes_path) as f:
        classes = [line.strip() for line in f if line.strip()]
    if not os.path.exists(npz_path):
        sys.path.insert(0, HERE)
        import export_head
        export_head.export(args.model_dir)
    head = NumpyHead(npz_path)
    if head.W2.shape[1] != len(classes):
        sys.exit("head_weights.npz doesn't match classes.txt. Delete it and run again.")

    triggers = [c for c in classes if c not in NEVER_TRIGGER]
    pipeline = Pipeline(
        embed=YamnetEmbedder(args.yamnet_dir), head=head, classes=classes,
        normalizer=LevelNormalizer(args.norm, args.target_db, args.agc_seconds, args.hop,
                                   gain_db=args.gain_db),
        tracker=Tracker(triggers, args.agree, args.hold, args.min_hold),
        gate_db=args.gate_db, min_prob=args.min_prob)

    want_video = not args.no_video and (args.video or not args.wav)
    videos = find_videos(args.videos, classes) if want_video else {}
    if want_video:
        for cls in triggers:
            if cls not in videos:
                print(f"Note: no video for {cls} in {args.videos}/")
    player = MpvPlayer(screen=args.screen) if want_video else None
    log = EventLog(args.log)
    infer_times = []

    try:
        if args.wav:
            wav = read_wav(args.wav)
            print(f"Replaying {args.wav} ({len(wav) / SAMPLE_RATE:.1f} s)")
            start = time.monotonic()
            for audio_time, window in wav_windows(wav, args.hop):
                if args.realtime:
                    time.sleep(max(0.0, start + audio_time - time.monotonic()))
                result = pipeline.step(window, audio_time)
                if result["infer_ms"]:
                    infer_times.append(result["infer_ms"])
                handle(result, audio_time, player, videos, log, args.verbose)
        else:
            mic = MicSource(device)
            print(f"Listening for: {', '.join(triggers)}.  Ctrl+C to stop.")
            start = time.monotonic()
            next_tick = start
            try:
                while True:
                    now = time.monotonic()
                    if now < next_tick:
                        time.sleep(next_tick - now)
                    # If inference fell behind, skip ahead to the newest audio. No backlog.
                    next_tick = max(next_tick + args.hop, time.monotonic())
                    window = mic.latest_window()
                    if window is None:
                        continue
                    audio_time = time.monotonic() - start
                    result = pipeline.step(window, audio_time)
                    if result["infer_ms"]:
                        infer_times.append(result["infer_ms"])
                    handle(result, audio_time, player, videos, log, args.verbose)
            finally:
                mic.close()
    except KeyboardInterrupt:
        print()
    finally:
        if player:
            player.close()
        log.close()
        if infer_times:
            ms = np.array(infer_times)
            print(f"Inference: {np.median(ms):.1f} ms median, {np.percentile(ms, 95):.1f} ms p95 "
                  f"over {len(ms)} windows (on this machine)")


if __name__ == "__main__":
    main()
