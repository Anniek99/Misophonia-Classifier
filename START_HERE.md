# TheraPhono: start here

This repo is the whole project, ready to go on the Raspberry Pi. It has **version 4** of the sound detector (trained December 13): the 90%+ version, now trained to know what a trigger is *not*, so everyday sounds and talking stop setting it off. The old 65% version is not what runs. What changed and the test results are in `device_model/MODEL_INFO.txt`.

You don't "flash" these files. Flashing only means putting the Pi's operating system on the SD card. These files get copied onto the Pi from GitHub after it starts up.

---

## Step 1. Make the SD card (on any computer, about 15 minutes)

1. Download **Raspberry Pi Imager** from raspberrypi.com/software and open it.
2. Put the SD card in the computer (use an adapter if needed).
3. Imager walks you through it:
   - **Device:** pick your Pi (for example Raspberry Pi 4 or 5).
   - **Operating system:** pick **Raspberry Pi OS (64-bit)**, the regular one with the desktop. Not "Lite", not 32-bit.
   - **Storage:** pick the SD card. It gets erased.
   - **Settings:** when it asks, set a username and password (write them down), your Wi-Fi name and password, and turn on SSH if it offers it.
4. Click Write and wait until it says it's done.

## Step 2. Start the Pi

Put the SD card in the Pi. Plug in a screen (or the glasses), keyboard, mouse and the USB microphone, then plug in power. The first start takes a few minutes. You'll end up at a desktop. Make sure it's on Wi-Fi (top right corner).

## Steps 3 and 4. Download from GitHub and install (once, about 5 to 10 minutes)

On the Pi, open **Terminal** (the black screen icon at the top) and type these three lines, pressing Enter after each:

```
sudo apt install -y git
git clone https://github.com/Anniek99/Misophonia-Classifier.git ~/TheraPhono
bash ~/TheraPhono/install.sh
```

It may ask for the Pi password. It installs everything, moves the project to a folder called TheraPhono in your home folder, and then tests itself. At the end you want to see:

```
RESULT: everything works, and this is version 4 (the robust 90%+ version).
```

The test replays the 6 test videos' sound through the same code the glasses use. It should say about 93% heard right.

## Step 5. Run it

In the Terminal:

```
cd ~/TheraPhono
bash start.sh --calibrate
bash start.sh --no-video
bash start.sh
```

- **--calibrate**: for 10 seconds, click a pen, chew and sniff at normal distance from the mic. This sets the mic volume. Do it once for each new mic.
- **--no-video**: prints what it hears 4 times a second. Click a pen and you should see "pen_clicking". Press Ctrl+C to stop.
- **start.sh** alone is the real thing. The video fills the screen (the glasses). Press Enter to pause. Ctrl+C stops it.

## Step 6. Put in the real calming videos

Right now `pavs_videos` has simple test videos that just say the sound's name (for example a purple screen that says PEN CLICKING), so you can see it working. Swap in Annie's real calming videos. For each one:

```
bash make_pi_video.sh  /path/to/the/real/video.mp4  pen_clicking
```

The last word must be one of: `wet_chewing`, `gulping`, `fork_scraping`, `pen_clicking`, `sniffling`.

---

## What's in this folder

| | What it is |
|---|---|
| `install.sh`, `start.sh`, `check.py` | Install, run, and self-test on the Pi |
| `detect_live.py` | The detector that runs on the glasses |
| `device_model/` | The trained model (version 4). `MODEL_INFO.txt` inside has the test results |
| `pavs_videos/` | One calming video per sound (test videos for now) |
| `make_pi_video.sh` | Makes a real calming video ready for the Pi |
| `test_clips/` | The sound from the 6 test videos, used by the self-test |
| `my_recordings/`, `my_test/`, `neutral_audio/` | Your home recordings (training, second test, everyday sound) |
| `train_device_model.py` | Retrains the version 3 part ("which trigger?") on a laptop. See `HOW_TO_RETRAIN.md` |
| `robust_v4/` | How version 4 was trained (LoRA + the everyday sound collections). See `robust_v4/README.md` |
| `visualize.py` | The "what it hears" screen for demos and the poster |
| `fine_tune_yamnet.py`, `run_test.py` and the other scripts | Annie's original experiment (the 65% result), kept for the paper. `README.md` is about this one |
| `PI_TESTING.md` | For the engineer: options, settings, reaction-time and false-alarm tests |
| `docs/old_notes/` | Earlier notes, kept for the record. Their Pi steps are out of date |

## If something goes wrong

- **"No microphone found"**: plug in the USB mic and run `bash start.sh --list-mics`.
- **The video shows on the wrong screen**: `bash start.sh --screen 1` (or `--screen 0`).
- **The install stopped with an error**: make sure the Pi is on Wi-Fi and run `bash ~/TheraPhono/install.sh` again. If it still fails, check the SD card has Raspberry Pi OS **64-bit**.
- **"destination path already exists"** when copying from GitHub: there's an old TheraPhono folder. Rename it first with `mv ~/TheraPhono ~/TheraPhono_old`, then copy again.
- **No internet on the Pi**: on any computer, open the GitHub page, click the green **Code** button, then **Download ZIP**. Copy it to a USB stick, drag it into the Pi's Downloads folder, then in Terminal: `cd ~/Downloads && unzip Misophonia-Classifier-main.zip && bash Misophonia-Classifier-main/install.sh`
- **Getting a newer version later**: `cd ~/TheraPhono && git checkout device_model/settings.json && git pull`, then run `bash start.sh --calibrate` again.
