"""Download only the household-sound clips we need from FSDKaggle2019 (Zenodo), without
downloading the whole 2.4 GB zip: read the zip's table of contents, then fetch each wanted
clip by byte range. Saves 16 kHz mono WAVs in extra_data/fsd/<label>/ and a list.csv."""
import csv
import hashlib
import io
import os
import subprocess
import sys
import zipfile

import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

URL = ("https://zenodo.org/api/records/3612637/files/"
       "FSDKaggle2019.audio_train_curated.zip/content")
META = P.FSD_META
OUT = P.FSD
CAP = 30
POSITIVE = {"Chewing_and_mastication": "wet_chewing"}
SPEECH = ["Female_speech_and_woman_speaking", "Male_speech_and_man_speaking",
          "Child_speech_and_kid_speaking"]
HOUSEHOLD = ["Cupboard_open_or_close", "Drawer_open_or_close", "Slam", "Knock", "Microwave_oven",
             "Mechanical_fan", "Keys_jangling", "Printer", "Scissors", "Zipper_(clothing)",
             "Walk_and_footsteps", "Computer_keyboard", "Toilet_flush", "Tick-tock", "Writing",
             "Sneeze", "Sigh", "Gasp", "Whispering", "Trickle_and_dribble", "Fill_(with_liquid)",
             "Gurgling", "Frying_(food)", "Purr", "Meow", "Bark", "Finger_snapping", "Clapping",
             "Bathtub_(filling_or_washing)", "Hiss", "Buzz", "Run", "Burping_and_eructation"]

s = requests.Session()
ca = os.path.expanduser("~/.ccr/ca-bundle.crt")
if os.path.exists(ca) and not os.environ.get("REQUESTS_CA_BUNDLE"):
    s.verify = ca
final = s.head(URL, allow_redirects=True, timeout=60)
url = final.url
size = int(final.headers["Content-Length"])
print("zip size", size, flush=True)


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.buf_start, self.buf = -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else size + off)
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= size:
            return 0
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            want = max(n, 1 << 20)
            end = min(size, self.pos + want) - 1
            for attempt in range(4):
                try:
                    r = s.get(url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                    r.raise_for_status()
                    break
                except Exception:
                    if attempt == 3:
                        raise
            self.buf_start, self.buf = self.pos, r.content
        i = self.pos - self.buf_start
        chunk = self.buf[i:i + n]
        b[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


rows = [r for r in csv.DictReader(open(META)) if "," not in r["labels"]]
by = {}
for r in sorted(rows, key=lambda r: hashlib.md5(r["fname"].encode()).hexdigest()):
    by.setdefault(r["labels"], []).append(r)
want = []
for lab in POSITIVE:
    want += by.get(lab, [])
for lab in SPEECH + HOUSEHOLD:
    want += by.get(lab, [])[:CAP]
print("clips wanted", len(want), flush=True)

zf = zipfile.ZipFile(io.BufferedReader(RangeFile(), buffer_size=1 << 20))
infos = {os.path.basename(i.filename): i for i in zf.infolist()}
os.makedirs(OUT, exist_ok=True)
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor


def plan(r):
    lab = r["labels"]
    role = POSITIVE.get(lab, "speech" if lab in SPEECH else "other")
    h = int(hashlib.md5(r["fname"].encode()).hexdigest(), 16) % 100
    if role == "wet_chewing":
        split = "train" if h < 70 else "test"
    else:
        split = "train" if h < 70 else ("val" if h < 85 else "test")
    return lab, role, split, os.path.join(OUT, lab, r["fname"])


def fetch(r):
    lab, role, split, dst = plan(r)
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    zi = infos[r["fname"]]
    a = zi.header_offset
    b = a + 30 + len(zi.filename) + 1024 + zi.compress_size
    for attempt in range(8):
        try:
            resp = s.get(url, headers={"Range": f"bytes={a}-{min(b, size - 1)}"}, timeout=180)
            resp.raise_for_status()
            blob = resp.content
            n, m = struct.unpack("<HH", blob[26:30])
            start = 30 + n + m
            data = blob[start:start + zi.compress_size]
            if zi.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "-", "-ac", "1", "-ar", "16000",
                            dst], input=data, check=True)
            return len(blob)
        except Exception as e:
            err = e
            import time as _t
            ra = getattr(getattr(e, "response", None), "headers", {}) or {}
            _t.sleep(float(ra.get("Retry-After", 30)) + 5 * attempt)
    print("failed", r["fname"], err, flush=True)
    return 0


total = 0
with ThreadPoolExecutor(2) as ex:
    for i, got in enumerate(ex.map(fetch, want)):
        total += got
        if i % 100 == 0:
            print(f"{i}/{len(want)}  {total / 1e6:.0f} MB downloaded", flush=True)
with open(os.path.join(OUT, "list.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "label", "role", "split", "license", "freesound_id"])
    for r in want:
        lab, role, split, dst = plan(r)
        if os.path.exists(dst):
            w.writerow([dst, lab, role, split, r["license"], r["freesound_id"]])
print(f"done: {len(want)} clips, {total / 1e6:.0f} MB downloaded this run")
