# TheraPhono: Pi + glasses weekend steps

Goal for the weekend: someone clicks a pen, the calming video appears in the glasses, and you can measure how fast it happens.

---

## What's new in this version

- **Faster decisions.** A new decision every quarter second (was every half second).
- **Quick start.** If one guess is very sure (80% or more), the video starts right away instead of waiting for the 3-second average. On replays of the test recordings, typical reaction time went from about 1.2 s to about 0.7 s, with the same accuracy.
- **Loudness check.** A video only starts if the sound is clearly louder (10 dB) than the room's background. Together with quick start, false starts in the quiet-room recordings went from about 6 per minute to about 3 per minute. Still too many for a real device, so more everyday background recordings are the next fix.
- **Instant video switching.** One video player stays open the whole time and just swaps the video. On the test computer, a switch took about 30 to 50 ms, compared with about 250 ms to start a new player. The Pi will be slower at both, so measure it.
- **The wearer's own trigger list.** Edit `active_triggers` in `device_model/settings.json`.
- **Pause.** Press Enter in the terminal, or wire a button between GPIO 17 and GND.
- **Privacy.** Audio only lives in memory. Nothing is recorded or sent. `--log` saves labels and scores only, never sound.
- **Retrained with the home recordings.** OVS test: 91.5% (3-second decisions). Home recordings test (never trained on): 93.8%.

---

## 1. Prepare the videos (on the laptop)

One calming video per trigger, named exactly: `wet_chewing.mp4`, `gulping.mp4`, `fork_scraping.mp4`, `pen_clicking.mp4`, `sniffling.mp4`.

Make them quick to start: 720p, no sound, a keyframe every second. For each video:
```
ffmpeg -i ORIGINAL.mp4 -vf scale=-2:720 -c:v libx264 -preset veryfast -crf 23 -g 30 -an pen_clicking.mp4
```
Put all five in a folder called `pavs_videos`.

## 2. Copy to the Pi

Into one folder on the Pi, for example `~/TheraPhono`:
- `detect_live.py`, `visualize.py`, `run_test.py`
- the whole `device_model` folder
- the `pavs_videos` folder

## 3. Install (once, on the Pi)

```
sudo apt update
sudo apt install -y mpv ffmpeg libportaudio2 python3-venv
python3 -m venv --system-site-packages ~/thera
~/thera/bin/pip install numpy sounddevice ai-edge-litert
```
If `ai-edge-litert` won't install, run `~/thera/bin/pip install tflite-runtime` instead. `--system-site-packages` lets the script use the Pi's built-in button library.

## 4. Run it

```
cd ~/TheraPhono
~/thera/bin/python detect_live.py --list-mics
~/thera/bin/python detect_live.py --calibrate
~/thera/bin/python detect_live.py --no-video
~/thera/bin/python detect_live.py --log pi_run1.csv
```
- `--calibrate`: make trigger sounds at normal distance for 10 seconds. Redo it for any new mic.
- `--no-video`: first check that it hears things correctly (it prints what it hears every quarter second).
- The last command is the real thing: video in the glasses.

If the video shows on the wrong screen, add `--screen 1` (or `--screen 0`).
If you're connected over SSH, put `DISPLAY=:0` in front of the command so the video goes to the Pi's screen.

Each printed line ends with how many milliseconds the decision took. **Write down the typical number: that's the Pi speed for the paper.**

## 5. Measure the real reaction time (in the research plan)

1. Phone in slow motion, filming both the pen and the glasses' screen.
2. Click the pen. Count frames from the first click to the video appearing.
3. Do it 20 to 30 times, mixing sounds and distances.
4. Report the average and the range.

That number goes on the headline graph next to the human study's 0, 500 and 1000 ms results.

## 6. One-hour home test

Wear it (or leave it on the table) for an hour of normal home life with `--log home_hour.csv`. Count how many times a video started with no trigger, and check how long the battery lasts. That gives "false alarms per hour" and "battery life."

## 7. Settings you can change (device_model/settings.json)

| Setting | Default | What it does |
|---|---|---|
| `hop_sec` | 0.24 | Seconds between decisions |
| `span_sec` | 2.88 | How many seconds the steady average covers |
| `quick_start` | 0.8 | How sure one guess must be to start a video right away. Higher means fewer false starts but slower |
| `gate_margin_db` | 10 | How much louder than the room a sound must be to start a video |
| `hold_sec` | 2.0 | Seconds without a trigger before the video stops |
| `active_triggers` | all five | The wearer's own trigger list |
| `mic_gain_db` | set by --calibrate | Mic volume adjustment |

The quick-start and loudness numbers were picked by replaying the test recordings, so check them again on new recordings before calling them final.
