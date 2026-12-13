# TheraPhono on the Pi: for the engineer

Setup is in `START_HERE.md` (flash Raspberry Pi OS 64-bit, then `bash install.sh`). This page is everything after that.

## What install.sh does

- Copies the folder to `~/TheraPhono`
- `sudo apt-get install mpv ffmpeg libportaudio2 python3-venv python3-pip`
- Makes `~/TheraPhono/.venv` with `--system-site-packages` (so the Pi's `gpiozero` works for the pause button)
- `pip install -r requirements_pi.txt`: numpy, sounddevice, ai-edge-litert 2.4.1 (falls back to tflite-runtime). No TensorFlow on the Pi
- Runs `check.py`

Tested from a clean copy on Python 3.13 (what current Raspberry Pi OS ships): the replay test gives 92.7% on the OVS test clips and 93.2% on the home test recordings (`check.py --all`). ai-edge-litert 2.4.1 has 64-bit ARM wheels for Python 3.10 to 3.14.

Over SSH:
```
ssh USER@raspberrypi.local
sudo apt install -y git
git clone https://github.com/Anniek99/Misophonia-Classifier.git ~/TheraPhono
bash ~/TheraPhono/install.sh
```
To update later: `cd ~/TheraPhono && git checkout device_model/settings.json && git pull`, then recalibrate (`settings.json` holds the mic calibration, so it shows as changed).
`start.sh` points the video at the Pi's own screen when it's launched over SSH (Wayland socket if there is one, otherwise `DISPLAY=:0`).

## Running

```
bash start.sh --list-mics          which mics are plugged in (use --mic N to pick one)
bash start.sh --calibrate          set mic gain once per mic (saved in device_model/settings.json)
bash start.sh --no-video           print decisions only
bash start.sh                      live, full-screen video
bash start.sh --screen 1           video on another screen
bash start.sh --log run1.csv       save every decision (labels and scores only, never audio)
bash start.sh --file test_clips/Vid20_O.flac   replay a file instead of the mic
.venv/bin/python check.py --all    full self-test
```

Pause: press Enter in the terminal, or wire a button between GPIO 17 and GND (`--button-pin` to change the pin).

Each printed line ends with how many milliseconds that decision took. **The typical number is the Pi speed for the paper.** On the cloud test computer it was 2 to 3 ms; a Pi 4 will be slower but should stay well under the 240 ms between decisions.

## How it decides

- Every 0.24 s it scores the last 0.975 s of audio in two steps (version 4):
  - Step 1, "is it a trigger at all?": `yamnet_lora.tflite` (YAMNet post-trained with LoRA) + `trigger_head.npz`.
  - Step 2, "which trigger?": `yamnet_embed.tflite` + `head.npz`, the unchanged version 3 files.
  - A trigger is heard when step 1's trigger scores add up to at least `trigger_threshold` (0.2).
  - That's two YAMNet runs per decision instead of one. On the cloud test computer it went from 2 to 3 ms to 3 to 4 ms; on a Pi 4 it should still be far under the 240 ms between decisions. Check the ms number `start.sh` prints.
- The steady answer is the average over the last ~2.9 s.
- Quick start: if nothing is showing and one guess's trigger scores add up to at least 0.8, the video starts right away.
- Loudness check: a video only starts if the sound is at least 10 dB above the room's background over the last 10 s.
- Once a video is showing, the average keeps it, switches it, or stops it after 2 s with no trigger.
- One mpv window stays open the whole time; switching is a single IPC command (about 30 to 50 ms on the test computer). Between triggers it shows black.
- Audio only lives in memory. Nothing is recorded or sent.

## Settings (device_model/settings.json)

| Setting | Default | What it does |
|---|---|---|
| `hop_sec` | 0.24 | Seconds between decisions |
| `span_sec` | 2.88 | How many seconds the steady average covers |
| `quick_start` | 0.8 | How sure one guess must be to start a video right away. Higher means fewer false starts but slower |
| `gate_margin_db` | 10 | How much louder than the room a sound must be to start a video |
| `hold_sec` | 2.0 | Seconds without a trigger before the video stops |
| `active_triggers` | all five | The wearer's own trigger list |
| `mic_gain_db` | set by --calibrate | Mic volume adjustment |
| `trigger_threshold` | 0.2 | Version 4's sensitivity. Higher (0.3) means fewer false alarms but more missed triggers; lower (0.15) the reverse. Table in `MODEL_INFO.txt` |
| `two_step` | true | Set to false to go back to version 3 (one step) |

The quick-start and loudness numbers were picked by replaying the test recordings, so check them on new recordings before calling them final.

## Tests for the paper

**Reaction time.** Film the pen and the glasses' screen together in slow motion. Click the pen and count frames from the first click to the video appearing. Do 20 to 30 tries across sounds and distances. Report the average and the range. Replays suggest about 0.7 s typical with quick start; the real number includes the mic, the Pi and the display.

**False alarms and battery.** Run `bash start.sh --log home_hour.csv` for an hour of normal home life with no triggers on purpose. Count how many times a video started. That gives false alarms per hour and battery life. Quiet rooms are the known weak spot (about 3 false starts a minute in the quiet test recordings), so more everyday background recordings in `neutral_audio/` and retraining is the next fix.

## Updating the model

Retrain on a laptop (`HOW_TO_RETRAIN.md`), then copy the new `device_model` folder over `~/TheraPhono/device_model`. `check.py` will say the files differ from version 4; that's expected for a new model, and the replay accuracy is the number to look at.
