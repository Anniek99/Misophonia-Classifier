"""Download the free "everyday sound" collections version 4 learned from (about 1.3 GB).
Everything goes into extra_data/ in the project folder. Run once:

    python robust_v4/get_extra_data.py

  ESC-50            2,000 five-second everyday sounds, 50 kinds (dogs, rain, door knocks,
                    typing, vacuum, footsteps...). github.com/karolpiczak/ESC-50, CC BY-NC.
  Speech Commands   test set: 4,890 one-second spoken words from many speakers (Google,
                    CC BY 4.0). Strung together into "talking".
  FSDKaggle2019     only ~1,150 clips of its curated set (Freesound, Creative Commons): cupboards,
                    drawers, door slams, knocks, microwave, fans, keys, zippers, printers, pets,
                    sneezes, sighs, voices, and 74 chewing clips. fetch_fsd.py downloads just
                    those clips, not the whole 2.4 GB zip. zenodo.org/records/3612637
"""
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

ESC_ZIP = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
SC_TAR = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"
FSD_META = "https://zenodo.org/api/records/3612637/files/FSDKaggle2019.meta.zip/content"


def download(url, dst):
    if os.path.exists(dst):
        return
    print(f"Downloading {url} ...", flush=True)
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def main():
    os.makedirs(P.DATA, exist_ok=True)
    if not os.path.isdir(os.path.join(P.ESC, "audio")):
        z = os.path.join(P.DATA, "esc50.zip")
        download(ESC_ZIP, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(P.DATA)
        shutil.move(os.path.join(P.DATA, "ESC-50-master"), P.ESC)
        os.remove(z)
    print(f"ESC-50: {len(os.listdir(os.path.join(P.ESC, 'audio')))} clips")

    if not os.path.isdir(P.SC):
        t = os.path.join(P.DATA, "speech_commands_test.tar.gz")
        download(SC_TAR, t)
        os.makedirs(P.SC)
        with tarfile.open(t) as f:
            f.extractall(P.SC)
        os.remove(t)
    print("Speech Commands test set: ready")

    if not os.path.exists(P.FSD_META):
        z = os.path.join(P.DATA, "fsdk_meta.zip")
        download(FSD_META, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.join(P.DATA, "fsdk_meta"))
        os.remove(z)
    print("FSDKaggle2019 clips (takes a while, Zenodo limits how fast we can ask):")
    subprocess.run([sys.executable, os.path.join(P.HERE, "fetch_fsd.py")], check=True)


if __name__ == "__main__":
    main()
