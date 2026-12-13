# TheraPhono v2: how to run it (Dec 10)

Three new scripts. Nothing old was changed, so `fine_tune_yamnet.py --seeds 5` still gives the original 65% result.

| Script | What it does |
|---|---|
| `train_device_model.py` | Trains the improved model, tests it, and saves `device_model\` for the Pi |
| `detect_live.py` | The real detector. Listens to the mic (or replays a file), decides, shows the PAVS video |
| `visualize.py` | The "what it hears" screen, for the demo, slides and poster |

The `device_model\` folder in this zip is already trained, so you can try `detect_live.py` and `visualize.py` before training anything.

---

## 1. Put the files in place

Unzip, open the `TheraPhono_v2` folder, and copy **everything inside it** (the scripts, the .md files and the `device_model` folder) into your `Misophonia-Classifier` folder, right next to `fine_tune_yamnet.py`. The new scripts borrow code from `fine_tune_yamnet.py` and `run_test.py`, so they have to sit in the same folder. All the new files have new names, so nothing of yours gets replaced.

## 2. Install two more packages (once)

```
.venv\Scripts\pip install sounddevice matplotlib
```

## 3. Train and test the improved model

```
.venv\Scripts\python train_device_model.py
```

It takes about a minute. What you should see (on the OVS videos, which are never trained on):

| | Accuracy | Macro F1 |
|---|---|---|
| 1-second decisions, all pieces | 70.3% | 0.696 |
| 5-window decisions, all pieces | 89.7% | 0.889 |
| 5-window decisions, sound pieces | 89.4% | 0.893 |
| False alarms on quiet room noise | 0.3% | |

It also writes `results_v2.csv` with every number, so you don't have to retype them.

## 4. Add your own recordings

Make these folders inside `Misophonia-Classifier`. The class folder names must be exact:

```
my_recordings\          ADDED to training
    wet_chewing\  gulping\  fork_scraping\  pen_clicking\  sniffling\
my_test\                kept OUT of training. This is your second, independent test
    wet_chewing\  gulping\  fork_scraping\  pen_clicking\  sniffling\
neutral_audio\          everyday sound with no triggers (room, kitchen, people talking)
```

Phone recordings (.m4a) are fine. Put about two thirds of your recordings in `my_recordings` and one third in `my_test`. Recordings for `my_test` should come from a different day or room than the ones in `my_recordings`.

Then run step 3 again. You now get two extra sections: **SECOND TEST** and **FALSE ALARMS ON EVERYDAY AUDIO** (alarms per minute).

If the OVS number goes **down** after adding your recordings, look at the per-class table to see which sound got worse, and listen to those recordings.

## 5. See what it hears

```
.venv\Scripts\python visualize.py --file "OVS Videos\Vid20_O.MOV"
.venv\Scripts\python visualize.py
.venv\Scripts\python visualize.py --file "OVS Videos\Vid20_O.MOV" --save vid20_demo.mp4
```

The first replays a test video on screen. The second listens to the laptop mic live (click a pen at it). The third saves a video for slides or the poster.

## 6. The live detector on the laptop

```
.venv\Scripts\python detect_live.py --list-mics
.venv\Scripts\python detect_live.py --calibrate
.venv\Scripts\python detect_live.py --no-video
```

`--calibrate` listens for 10 seconds while you make trigger sounds at normal distance, and sets the mic volume so it matches what the model was trained on. **Do this on every new mic or computer.** Volume matters: 10 dB too loud or too quiet costs about 7 to 10 points of accuracy.

To replay a file instead of using the mic:
```
.venv\Scripts\python detect_live.py --file "OVS Videos\Vid20_O.MOV" --no-video
```

## 7. On the Raspberry Pi (CM4)

Copy these to the Pi, in one folder (for example `~/TheraPhono`):
- `detect_live.py`, `run_test.py`
- the whole `device_model` folder
- a `pavs_videos` folder with one video per trigger, named `wet_chewing.mp4`, `gulping.mp4`, `fork_scraping.mp4`, `pen_clicking.mp4`, `sniffling.mp4`

Then on the Pi:
```
sudo apt update
sudo apt install -y mpv ffmpeg libportaudio2 python3-venv
python3 -m venv ~/thera
~/thera/bin/pip install numpy sounddevice ai-edge-litert
cd ~/TheraPhono
~/thera/bin/python detect_live.py --list-mics
~/thera/bin/python detect_live.py --calibrate
~/thera/bin/python detect_live.py --log pi_run1.csv
```

If `ai-edge-litert` won't install, use `~/thera/bin/pip install tflite-runtime` instead. The script works with either.

The Pi does not need TensorFlow. YAMNet runs from `device_model\yamnet_embed.tflite` (13 MB), and the classifier is plain multiplication in numpy. The XREAL glasses show the Pi's HDMI output as a screen, so the full-screen video lands in the glasses.

Each line it prints ends with how many milliseconds the decision took. **Write down the median: that's your Pi speed number for the paper.**

## 8. Reaction time (already in your research plan)

Film the glasses' screen and your hand with your phone in slow motion. Click the pen, and count frames from the first click to the video appearing. Repeat 20 to 30 times across different sounds, and report the average and the range. The replay test suggests about 1 to 2 seconds (median 1.7 s). Your human study then tells you whether that's fast enough.
