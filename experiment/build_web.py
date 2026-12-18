"""
build_web.py  --  packs the study into one zip that runs in a web browser (Chromebook, Mac or Windows).

    python experiment/build_web.py

Run it after prepare_trials.py. It makes experiment/TheraPhono-Study.zip with:
    index.html     the whole study: practice, 16 rounds, ratings, rests, stop and resume
    trials/        the round videos (sound and picture in one file, so they stay locked together)

Unzip it on the computer that has the glasses and open index.html in Chrome. Nothing to install.
Same rounds, same order for each code, and the same answer file (P01.csv) as run_session.py,
so analyze.py works on either.
"""

import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study_config as C          # noqa: E402
from run_session import round_order  # noqa: E402

TRIALS = os.path.join(HERE, "trials")
OUT = os.path.join(HERE, "TheraPhono-Study.zip")
CODES = [f"P{i:02d}" for i in range(1, 41)] + [f"TEST{i}" for i in range(1, 10)]


def main():
    manifest_path = os.path.join(TRIALS, "manifest.json")
    if not os.path.exists(manifest_path):
        sys.exit("Make the round videos first:  python experiment/prepare_trials.py")
    with open(manifest_path) as f:
        trials = json.load(f)["trials"]
    needed = [f"{s}/{c}" for s in C.SOUNDS for c in C.CONDITIONS] + ["practice/alone", "practice/sync"]
    missing = [k for k in needed if k not in trials or not os.path.exists(os.path.join(TRIALS, trials[k]["file"]))]
    if missing:
        sys.exit("Some round videos are missing: " + ", ".join(missing) + ". Run prepare_trials.py first.")

    data = {
        "sounds": list(C.SOUNDS),
        "conditions": list(C.CONDITIONS),
        "delays": C.CONDITIONS,
        "break_sec": C.BREAK_SEC,
        "trials": {k: {"file": trials[k]["file"], "length_sec": trials[k]["length_sec"]} for k in needed},
        "orders": {code: [list(x) for x in round_order(code)] for code in CODES},
    }
    with open(os.path.join(HERE, "study_template.html"), encoding="utf-8") as f:
        page = f.read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))

    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("TheraPhono-Study/index.html", page)
        for k in needed:
            name = trials[k]["file"]
            z.write(os.path.join(TRIALS, name), f"TheraPhono-Study/trials/{name}")
    print(f"Made {OUT} ({os.path.getsize(OUT) / 1e6:.0f} MB).")
    print("On the computer with the glasses: unzip it, open the TheraPhono-Study folder, open index.html in Chrome.")


if __name__ == "__main__":
    main()
