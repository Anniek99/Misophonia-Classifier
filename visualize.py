"""
visualize.py  --  "What TheraPhono hears": a live picture of the sound and the model's decision.

Top:    the sound itself (a spectrogram: time left to right, pitch bottom to top,
        brighter = louder).
Middle: the model's confidence for each sound, averaged over the last ~3 seconds.
Bottom: confidence in each trigger over time, and which video the device is showing.

Run:
    python visualize.py                                   live from the microphone
    python visualize.py --file "OVS Videos/Vid20_O.MOV"   replay a file on screen
    python visualize.py --file "OVS Videos/Vid20_O.MOV" --save vid20_demo.mp4
                                                          make a video for slides/poster
Uses the same device_model/ and decision rule as detect_live.py.
"""

import argparse
import collections
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

import detect_live as DL

SR = DL.SR
SHOW_SEC = 6.0
COLORS = {"wet_chewing": "#e4572e", "gulping": "#b388eb", "fork_scraping": "#f3a712",
          "pen_clicking": "#669bbc", "sniffling": "#a8c686", "speech": "#bbbbbb",
          "other": "#dddddd"}


def spectrogram(x, n_fft=512, hop=160):
    """Log-power spectrogram, 0 to 8 kHz, in dB."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    w = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * w
    S = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return 10 * np.log10(S.T + 1e-10)


def build_figure(classes, triggers):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10, 7.5), facecolor="#111")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.1, 1.0], hspace=0.45)
    ax_spec = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])
    ax_line = fig.add_subplot(gs[2])
    for ax in (ax_spec, ax_bar, ax_line):
        ax.set_facecolor("#111")
        ax.tick_params(colors="#ccc")
        for s in ax.spines.values():
            s.set_color("#444")
    ax_spec.set_title("What the microphone hears", color="white", loc="left")
    ax_spec.set_ylabel("pitch (kHz)", color="#ccc")
    img = ax_spec.imshow(np.full((257, 600), -100.0), origin="lower", aspect="auto",
                         extent=[-SHOW_SEC, 0, 0, 8], cmap="magma", vmin=-100, vmax=-20)
    ax_spec.set_xlabel("seconds ago", color="#ccc")
    ax_bar.set_title("What TheraPhono thinks it is (average of the last ~3 seconds)", color="white",
                     loc="left")
    bars = ax_bar.barh(range(len(classes)), np.zeros(len(classes)),
                       color=[COLORS.get(c, "#888") for c in classes])
    ax_bar.set_yticks(range(len(classes)))
    ax_bar.set_yticklabels([c.replace("_", " ") for c in classes], color="white")
    ax_bar.set_xlim(0, 1)
    ax_bar.invert_yaxis()
    ax_line.set_title("Trigger confidence over time", color="white", loc="left")
    ax_line.set_ylim(0, 1)
    ax_line.set_xlim(-SHOW_SEC * 2, 0)
    ax_line.set_xlabel("seconds ago", color="#ccc")
    lines = {c: ax_line.plot([], [], color=COLORS.get(c, "#888"), lw=2,
                             label=c.replace("_", " "))[0] for c in triggers}
    ax_line.legend(loc="upper left", fontsize=7, facecolor="#222", labelcolor="white", ncol=5)
    banner = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=18, color="white",
                      weight="bold")
    return fig, img, bars, lines, banner


def update(state, t_now, audio, history, classes, triggers, img, bars, lines, banner):
    """Redraw everything for time t_now. history = list of (t, avg_probs, label, showing)."""
    a = audio[max(0, int((t_now - SHOW_SEC) * SR)): int(t_now * SR)]
    if len(a) < SHOW_SEC * SR:
        a = np.pad(a, (int(SHOW_SEC * SR) - len(a), 0))
    S = spectrogram(a)
    top = np.percentile(S, 99.5)
    img.set_data(S)
    img.set_clim(top - 70, top)
    past = [h for h in history if h[0] <= t_now]
    if past:
        t, avg, label, showing = past[-1]
        for b, v in zip(bars, avg):
            b.set_width(v)
        if showing and showing != "-":
            banner.set_text(f"Heard {showing.replace('_', ' ')}  \u2192  showing its calm video")
            banner.set_color(COLORS.get(showing, "white"))
        else:
            banner.set_text(f"Listening...  ({label.replace('_', ' ')})")
            banner.set_color("white")
        recent = [h for h in past if h[0] >= t_now - SHOW_SEC * 2]
        ts = np.array([h[0] - t_now for h in recent])
        for c in triggers:
            i = classes.index(c)
            lines[c].set_data(ts, [h[1][i] for h in recent])


def run_file(det, path, save):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = DL.read_file_16k(path)
    gain = float(np.clip(float(det.settings.get("target_p95_db", -22)) - DL.p95_db(x), -20, 40))
    x = np.clip(x * 10 ** (gain / 20), -1, 1).astype(np.float32)
    brain = DL.Brain(det)                          # the exact rules the device uses
    hop_n = int(round(brain.hop * SR))
    history, prev = [], 0
    for end in range(DL.CHUNK, len(x) + 1, hop_n):
        t = end / SR                                 # decision time = end of the window
        shown, avg, p, loud = brain.step(t, x[end - DL.CHUNK:end], x[prev:end])
        prev = end
        history.append((t, avg, det.classes[int(avg.argmax())], shown or "-"))
    triggers = [c for c in det.classes if c in det.triggers]
    fig, img, bars, lines, banner = build_figure(det.classes, triggers)
    fps = 10
    times = np.arange(0.1, len(x) / SR, 1 / fps)
    if save:
        tmp = tempfile.mkdtemp(prefix="viz_")
        for n, t in enumerate(times):
            update(None, t, x, history, det.classes, triggers, img, bars, lines, banner)
            fig.savefig(os.path.join(tmp, f"f{n:05d}.png"), dpi=100, facecolor=fig.get_facecolor())
        ff = DL.find_ffmpeg()
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", os.path.join(tmp, "f%05d.png"), "-i", path,
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:a", "aac", "-shortest", save], check=True)
        print(f"Saved {save}")
    else:
        plt.ion()
        plt.show()
        start = time.time()
        while time.time() - start < len(x) / SR:
            update(None, time.time() - start, x, history, det.classes, triggers,
                   img, bars, lines, banner)
            plt.pause(0.05)


def run_live(det, mic):
    import matplotlib.pyplot as plt
    import sounddevice as sd
    gain = 10 ** (float(det.settings.get("mic_gain_db", 0.0)) / 20)
    brain = DL.Brain(det)
    hop_n = int(round(brain.hop * SR))
    audio = collections.deque(maxlen=int(SHOW_SEC * 2 * SR))
    history, lock = [], threading.Lock()
    fresh = []
    start = time.time()

    def callback(indata, frames, ti, status):
        block = np.clip(indata[:, 0] * gain, -1, 1).astype(np.float32)
        with lock:
            audio.extend(block)
            fresh.append(block)

    def worker():
        while True:
            time.sleep(hop_n / SR)
            with lock:
                a = np.array(audio, dtype=np.float32)
                new = np.concatenate(fresh) if fresh else np.zeros(0, np.float32)
                fresh.clear()
            if len(a) < DL.CHUNK:
                continue
            t = time.time() - start
            shown, avg, p, loud = brain.step(t, a[-DL.CHUNK:], new)
            history.append((t, avg, det.classes[int(avg.argmax())], shown or "-"))

    triggers = [c for c in det.classes if c in det.triggers]
    fig, img, bars, lines, banner = build_figure(det.classes, triggers)
    threading.Thread(target=worker, daemon=True).start()
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=mic,
                        blocksize=hop_n, callback=callback):
        plt.ion()
        plt.show()
        while plt.fignum_exists(fig.number):
            t = time.time() - start
            with lock:
                a = np.array(audio, dtype=np.float32)
            # audio deque ends at "now": shift times so the right edge is t
            offset = t - len(a) / SR
            hist = [(h[0] - offset, h[1], h[2], h[3]) for h in history]
            update(None, len(a) / SR, a, hist, det.classes, triggers, img, bars, lines, banner)
            plt.pause(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--save", help="write an .mp4 instead of opening a window (needs --file)")
    ap.add_argument("--mic", default=None)
    args = ap.parse_args()
    det = DL.Detector()
    if args.file:
        run_file(det, args.file, args.save)
    else:
        run_live(det, args.mic)


if __name__ == "__main__":
    main()
