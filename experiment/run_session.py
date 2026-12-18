"""
run_session.py  --  runs one participant's session: 2 practice rounds, then 16 scored rounds.

    python experiment/run_session.py --participant P01            the real session
    python experiment/run_session.py --participant P01 --resume   finish a session that was stopped
    python experiment/run_session.py --demo                       play each sound once to check the setup
    python experiment/run_session.py --which-screen               find which screen number is the glasses

What it does:
  - Puts a black, full-screen window on the glasses. The screen number comes from --which-screen
    (saved in experiment/glasses_screen.txt), or --screen to set it by hand.
  - Plays each round's file there. Sound and picture are in one file, so they stay locked together.
  - After each round, asks for two ratings from 0 to 10: distress, then body sensations.
  - Rests at least 10 seconds between rounds.
  - The 16 rounds are in a random order for each person, never the same sound twice in a row.
    The order comes from the participant code, so it's the same if the session is restarted.
  - The screen you type on only says "Round 3 of 16", not which version is playing,
    so the person running it doesn't know the condition either.
  - Saves every answer right away to experiment/data/P01.csv. Codes only, never names.

Typing s instead of a rating stops the session (anyone can stop at any time). What's done is kept.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study_config as C  # noqa: E402

TRIALS = os.path.join(HERE, "trials")
DATA = os.path.join(HERE, "data")
BLACK = "av://lavfi:color=c=black:s={}x{}:r={}:d=36000".format(*C.VIDEO_SIZE, C.FPS)
FIELDS = ["participant", "round", "practice", "sound", "condition", "delay_ms", "file",
          "distress", "body", "started_at", "computer_volume", "note"]
SCREEN_FILE = os.path.join(HERE, "glasses_screen.txt")


def find_mpv():
    mpv = shutil.which("mpv")
    if not mpv:
        sys.exit("The video player (mpv) isn't installed. Windows: winget install -e --id mpv-player.mpv-CI.MSVC"
                 "   (then close and reopen the terminal)")
    return mpv


def saved_screen():
    try:
        with open(SCREEN_FILE) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 1


def which_screen():
    """Show a big number on every screen; the number in the glasses is the one to use."""
    mpv = find_mpv()
    procs = []
    for i in range(5):
        procs.append(subprocess.Popen(
            [mpv, f"--screen={i}", f"--fs-screen={i}", "--fs", "--no-audio", "--loop-file=inf",
             "--no-input-default-bindings", "--really-quiet", "--osd-level=1", "--osd-font-size=140",
             "--osd-duration=600000", f"--osd-msg1=Screen {i}", f"--title=Screen {i}",
             "av://lavfi:color=c=0x1d4e5f:s=1280x720:r=30:d=600"]))
    print("Every screen now shows a big 'Screen' number (the laptop may show a few stacked on top of each other).")
    print("Look in the glasses.\n")
    answer = ""
    try:
        while not answer.isdigit():
            answer = input("Which number do you see in the glasses? ").strip()
    finally:
        for p in procs:
            p.terminate()
    with open(SCREEN_FILE, "w") as f:
        f.write(answer)
    print(f"\nSaved: the glasses are screen {answer}. Every command will use it from now on.")
    print("If the glasses showed nothing at all: press Windows key + P, pick Extend, and try again.")


class Glasses:
    """One mpv window, full screen on the glasses, black between rounds."""

    def __init__(self, screen):
        mpv = find_mpv()
        listing = subprocess.run([mpv, "--list-options"], capture_output=True, text=True, errors="replace").stdout
        opts = {line.split()[0] for line in listing.splitlines() if line.strip().startswith("--")}
        if os.name == "nt":
            self.ipc = r"\\.\pipe\theraphono-study"
        else:
            self.ipc = os.path.join(tempfile.gettempdir(), "theraphono-study.sock")
            if os.path.exists(self.ipc):
                os.remove(self.ipc)
        cmd = [mpv, f"--screen={screen}", f"--fs-screen={screen}", "--fs", "--idle=yes",
               "--force-window=yes", "--keep-open=yes", "--no-osc", "--osd-level=0", "--really-quiet",
               "--no-input-default-bindings", "--cursor-autohide=always", "--audio-display=no",
               "--volume=100", f"--input-ipc-server={self.ipc}"]
        # Keep the keyboard on the typing window, not the video window (the option's name depends on the version).
        if "--focus-on" in opts:
            cmd.append("--focus-on=never")
        elif "--focus-on-open" in opts:
            cmd.append("--no-focus-on-open")
        self.proc = subprocess.Popen(cmd + [BLACK])
        self.pipe = None
        for _ in range(100):
            try:
                if os.name == "nt":
                    self.pipe = open(self.ipc, "r+b", buffering=0)
                else:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(self.ipc)
                    self.pipe = s
                break
            except OSError:
                time.sleep(0.05)
        if self.pipe is None:
            sys.exit("The video player didn't start. Is mpv installed?")
        self._send(["disable_event", "all"])      # we never read mpv's messages, so ask it not to send any

    def _send(self, command):
        msg = (json.dumps({"command": command}) + "\n").encode()
        if os.name == "nt":
            self.pipe.write(msg)
        else:
            self.pipe.sendall(msg)
            self.pipe.setblocking(False)
            try:
                self.pipe.recv(65536)              # throw away replies
            except OSError:
                pass
            self.pipe.setblocking(True)

    def play(self, path, length_sec):
        """Play one round and wait until it has finished (the file ends in black and silence)."""
        self._send(["loadfile", path])
        time.sleep(length_sec + 0.5)
        self._send(["loadfile", BLACK])

    def close(self):
        try:
            self._send(["quit"])
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def round_order(participant):
    """The 16 scored rounds in a random order fixed by the participant code, same sound never twice in a row."""
    seed = int(hashlib.sha256(participant.encode()).hexdigest(), 16) % (2 ** 32)
    rng = random.Random(seed)
    rounds = [(s, c) for s in C.SOUNDS for c in C.CONDITIONS]
    while True:
        rng.shuffle(rounds)
        if all(rounds[i][0] != rounds[i + 1][0] for i in range(len(rounds) - 1)):
            return list(rounds)


def ask_rating(label):
    while True:
        a = input(f"   {label} (0 to 10, or s to stop): ").strip().lower()
        if a == "s":
            return "stop"
        if a.isdigit() and 0 <= int(a) <= 10:
            return int(a)
        print("   Please type a whole number from 0 to 10.")


def rest(seconds):
    for left in range(seconds, 0, -1):
        print(f"\r   Resting... {left:2d} s ", end="", flush=True)
        time.sleep(1)
    print("\r   Rest done.          ")


def main():
    ap = argparse.ArgumentParser(description="Run one TheraPhono study session.")
    ap.add_argument("--participant", help="code like P01 (never a name)")
    ap.add_argument("--screen", type=int, default=None, help="which screen is the glasses (0, 1, 2...)")
    ap.add_argument("--resume", action="store_true", help="continue a session that was stopped")
    ap.add_argument("--demo", action="store_true", help="play each sound in sync once, save nothing")
    ap.add_argument("--which-screen", action="store_true", help="find and save the glasses' screen number")
    args = ap.parse_args()

    if args.which_screen:
        which_screen()
        return
    if args.screen is None:
        args.screen = saved_screen()

    manifest_path = os.path.join(TRIALS, "manifest.json")
    if not os.path.exists(manifest_path):
        sys.exit("Make the round videos first:  python experiment/prepare_trials.py")
    with open(manifest_path) as f:
        manifest = json.load(f)["trials"]

    def trial(sound, cond):
        t = manifest[f"{sound}/{cond}"]
        return os.path.join(TRIALS, t["file"]), t["length_sec"]

    if args.demo:
        glasses = Glasses(args.screen)
        print("Demo: each sound once, with its video in sync. Check the video is in the glasses")
        print("and the sound is in the headphones. Nothing is saved.\n")
        try:
            for sound in C.SOUNDS:
                input(f"Press Enter to play {sound}... ")
                glasses.play(*trial(sound, "sync"))
        finally:
            glasses.close()
        return

    pid = (args.participant or "").strip().upper()
    if not pid or not pid.replace("-", "").isalnum() or len(pid) > 10:
        sys.exit("Give a participant code, for example:  --participant P01   (a code, never a name)")
    os.makedirs(DATA, exist_ok=True)
    out_path = os.path.join(DATA, f"{pid}.csv")
    done = set()
    if os.path.exists(out_path):
        if not args.resume:
            sys.exit(f"{pid} already has a data file. To finish that session add --resume. "
                     f"For a new person, use a new code.")
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["distress"] != "" and row["body"] != "":     # a stopped round gets played again
                    done.add((row["practice"], row["round"]))

    print(f"\nTheraPhono study session for {pid}")
    volume = input("Computer volume level (the number on the volume slider, keep it the same for everyone): ").strip()

    order = round_order(pid)
    plan = [("yes", str(i + 1), "practice", c) for i, c in enumerate(["alone", "sync"])]
    plan += [("no", str(i + 1), s, c) for i, (s, c) in enumerate(order)]

    new_file = not os.path.exists(out_path)
    f = open(out_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        f.flush()

    print("\nRead to the participant:")
    print('  "You will hear 18 short sounds, about 15 seconds each. Sometimes a video plays in the')
    print('   glasses, sometimes they stay dark. After each one, tell me two numbers from 0 to 10:')
    print('   how much distress you felt, and how strong your body sensations were. 0 means none,')
    print('   10 means the most you can imagine. You can stop at any time, for any reason."\n')

    glasses = Glasses(args.screen)
    stopped = False
    first = True
    try:
        for practice, rnd, sound, cond in plan:
            if (practice, rnd) in done:
                continue
            if practice == "no" and rnd == "1" and ("no", "1") not in done:
                input("Practice is over. Any questions? Press Enter to start the 16 rounds... ")
            if not first:
                rest(C.BREAK_SEC)
            first = False
            title = f"Practice {rnd} of 2" if practice == "yes" else f"Round {rnd} of {len(order)}"
            input(f"\n{title}. Press Enter to play... ")
            started = datetime.datetime.now().isoformat(timespec="seconds")
            path, length = trial(sound, cond)
            glasses.play(path, length)
            distress = ask_rating("Distress")
            body = "stop" if distress == "stop" else ask_rating("Body sensations")
            row = {"participant": pid, "round": rnd, "practice": practice, "sound": sound,
                   "condition": cond, "delay_ms": C.CONDITIONS[cond], "file": os.path.basename(path),
                   "distress": "" if distress == "stop" else distress,
                   "body": "" if body == "stop" else body,
                   "started_at": started, "computer_volume": volume,
                   "note": "stopped here" if "stop" in (distress, body) else ""}
            writer.writerow(row)
            f.flush()
            if "stop" in (distress, body):
                stopped = True
                break
    except KeyboardInterrupt:
        stopped = True
        print("\nStopped.")
    finally:
        glasses.close()
        f.close()

    if stopped:
        print(f"\nSession stopped. Answers so far are saved in {out_path}.")
        print(f"To finish later: python experiment/run_session.py --participant {pid} --resume")
    else:
        print(f"\nAll done. Thank you! Answers saved in {out_path}.")


if __name__ == "__main__":
    main()
