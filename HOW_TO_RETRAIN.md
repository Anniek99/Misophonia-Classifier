# Retraining (on a laptop)

**Version 4 note:** this page retrains the version 3 classifier, which version 4 still uses for step 2 ("which trigger?"). To retrain step 1 ("is it a trigger at all?", the LoRA part), see `robust_v4/README.md`. If you retrain here, keep `yamnet_lora.tflite` and `trigger_head.npz` in `device_model/`.

You only need this to add new recordings and train again. The trained model is already in `device_model/`.

This was checked: retraining from this folder with the data zip gives the exact same model, byte for byte (91.5% on the OVS test videos, 93.8% on the home test recordings).

## 1. Set up (once, Windows)

Same as the README. In a terminal:

```
winget install Python.Python.3.13
git clone https://github.com/Anniek99/Misophonia-Classifier.git
cd Misophonia-Classifier
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install sounddevice matplotlib
```

## 2. Get the data (once)

Download the data zip (754 MB) from Annie's GitHub:

https://github.com/Anniek99/Misophonia-Classifier/releases/download/data-v1/data.zip

Unzip it **into this folder** so you have `training_data\`, `extra_audio\`, `OVS Videos\` and `tm_model\` next to the scripts. Use Windows to unzip it; a Mac can garble the folder names.

YAMNet is already included in `tfhub_cache\`, so nothing else needs downloading.

## 3. Train

```
.venv\Scripts\python train_device_model.py
```

About a minute or two. It prints the test results and saves a new `device_model\`. You should see 91.5% (5-window decisions, all pieces) on the OVS test videos. Every number also goes into `results_v2.csv`.

## 4. Adding recordings

Phone recordings (.m4a) are fine. Folder names must be exact:

```
my_recordings\    ADDED to training:  wet_chewing\  gulping\  fork_scraping\  pen_clicking\  sniffling\  other\
my_test\          kept OUT of training (the second test), same folder names
neutral_audio\    everyday sound with no triggers: TV, talking, kitchen, walking around
```

Silent gaps in `my_recordings` are cut out automatically. Put recordings from a different day or room in `my_test` than in `my_recordings`. If the OVS number goes down after adding recordings, the per-sound table shows which sound got worse.

## 5. Copy to the Pi

Copy the new `device_model` folder over `~/TheraPhono/device_model` on the Pi, then run `.venv/bin/python check.py` there.

## 6. Demo screen

```
.venv\Scripts\python visualize.py --file "OVS Videos\Vid20_O.MOV"
.venv\Scripts\python visualize.py --file "OVS Videos\Vid20_O.MOV" --save vid20_demo.mp4
```
