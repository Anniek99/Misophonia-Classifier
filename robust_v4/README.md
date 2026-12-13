# Version 4: teaching TheraPhono what a trigger is *not*

## The problem

Version 3 (the 90% version) said "gulping" to almost everything in a real room. Its training had only the five trigger sounds. The "not a trigger" pile was one cafe recording, one speech file and 30 computer-made hiss clips. A classifier like this has to pick something, so anything new became a trigger. `diag.py` played it all 2,000 ESC-50 everyday sounds: it called 81% of them a trigger, and it called 82% of talking a trigger.

Two more things made gulping the usual answer:
- Gulping had the least training sound (6 files, about 25 seconds), so version 3's class weighting gave each gulping second the most weight. That widened gulping's share of the "map".
- About 1 in 5 of the gulping training seconds were only background (silence between swallows) but were labeled gulping. So quiet room sound looked like gulping.

## What version 4 does

**More "not a trigger" sound.** Thousands of clips from three free collections, downloaded by `get_extra_data.py`:
- **ESC-50**: 2,000 five-second everyday sounds, 50 kinds (door knocks and creaks, footsteps, typing, mouse clicks, vacuum, washing machine, clocks, rain, dogs, coughing, sneezing...). Folds 1-3 train, fold 4 picks settings, fold 5 is the final test. `drinking_sipping` is left out (too close to gulping).
- **FSDKaggle2019** (Freesound): about 1,150 clips of cupboards and drawers opening and closing, door slams, knocks, microwave, fans, keys, zippers, printers, scissors, writing, sink and bath water, pets, sneezes, sighs, gasps, burps, whispering, and kids', women's and men's voices. 70% train, 15% pick settings, 15% test. Also 74 real chewing clips (70% train, 30% a new chewing test).
- **Speech Commands** test set: spoken words from many speakers, strung together into 5-second "talking". Speakers are split between training and testing.

Also computer-made electrical hum and fan noise, and version 3's room tone and cafe clip.

**Tougher trigger examples.** Each of Annie's trigger files is used 3 times: clean, then twice with a random mic volume, mic tone (bass or treble cut), mic hiss, and usually a background sound mixed in (rain, fan, typing, talking...), still labeled as the trigger. Seconds that are only background are labeled "other" instead of the trigger.

**LoRA post-training.** LoRA adds small trainable add-ons to YAMNet's last three layers (12-14): rank 4, 18,432 numbers. YAMNet's own 3.2 million numbers stay frozen. The add-ons learn to reshape YAMNet's 1024-number description so triggers and look-alikes (keys vs. pen clicks, gurgling vs. gulping) land farther apart. After training, the add-ons are folded into YAMNet's weights (`export_v4.py`), so the Pi gets an ordinary YAMNet `.tflite` file. The folded file matches the LoRA model to within 0.000005.

**Two steps.** Step 1, "is this a trigger at all?", uses the LoRA YAMNet and its own classifier. Step 2, "which trigger?", uses the version 3 YAMNet and classifier, unchanged. Each part does what it's best at: LoRA is best at rejecting non-triggers, and version 3 is best at telling the five triggers apart on new recordings.

## Results

Played through the glasses' own decision code (`device_eval.py`), version 3 vs. version 4:

| Test | Version 3 | Version 4 |
|---|---|---|
| OVS test videos, heard right | 92.7% | **94.6%** |
| Home recordings (my_test), heard right | 93.2% | 92.3% |
| Everyday sounds, never trained on (36 min): hears a trigger | 81% | **25%** |
| Household sounds, never trained on (25 min): hears a trigger | 85% | **42%** |
| People talking, new speakers (7.5 min): hears a trigger | 87% | **3.5%** |
| Talking: video showing | 99% of the time | **11%** |

All the everyday sounds are played as loud as a trigger, back to back. More numbers are in `../device_model/MODEL_INFO.txt`.

## Everything that was tried

3-second decisions, sound pieces of the OVS videos. False alarms = % of decisions on held-out everyday sound (ESC-50 fold 5, as loud as a trigger) that are called a trigger. The full tables are in the run logs, and `final_run/results.json` has the chosen one.

| Model | OVS | Everyday false alarms | Notes |
|---|---|---|---|
| Version 3 | 91.9% | 81% | the starting point |
| New classifier, frozen YAMNet, one step | 59-72% | 8-12% | far fewer false alarms, misses triggers |
| LoRA layers 9-14 rank 8, one step (first try) | 44-61% | 2-4% | had a training bug (dropout on uncentered numbers), fixed afterwards |
| Frozen "trigger?" + version 3 "which?", threshold 0.2 | 89.4% | 27% | one YAMNet run, no LoRA |
| LoRA 12-14 rank 4 for both steps | 72% | 22% | gulping and sniffling learned too narrowly |
| **LoRA 12-14 rank 4 "trigger?" + version 3 "which?", threshold 0.2** | **91.9%** | **22%** | **chosen** |
| LoRA 10-14 rank 8 "trigger?" + version 3 "which?" | 82-85% | 14-20% | more capacity, overfits Annie's few files |
| + ESC-50 sipping as gulping | (frozen) 88.6% | 34% | more false alarms, not used |
| + new chewing clips in "which?" | 80.5% | same | chewing better, OVS gulping fell to 11%, not used |

The threshold (0.2) was picked to keep the OVS videos at 90%+, the same way version 3 was chosen, so the OVS number is a little optimistic. The everyday, household, talking and my_test results are independent checks.

## The next thing that would help most

More **gulping** and **sniffling** recordings, from different people, rooms and phones. They have 6 and 4 training files. That's why the bigger LoRA and the extra chewing clips both hurt gulping. Short clips (5-20 s) of real gulps and sniffs, recorded somewhere other than the kitchen, would let the next version learn both steps with LoRA.

## Reproduce it (laptop, about 1 hour)

From the project folder, with the data zip unzipped as in `HOW_TO_RETRAIN.md`:

```
python robust_v4/get_extra_data.py          # about 1.3 GB into extra_data/ (FSD part is slow on purpose)
python robust_v4/prep.py                    # training/test sets from Annie's data, ESC-50, talking
python robust_v4/prep2.py                   # household and chewing clips
python robust_v4/experiment2.py --extra train_fsd --lora-from 12 --rank 4 --epochs 4 --save robust_v4/runs/final
python robust_v4/combo.py robust_v4/runs/final
python robust_v4/export_v4.py robust_v4/runs/final lora_own
python check.py
```

Random choices are seeded, so the results should land close to the ones above. `export_v4.py` overwrites `device_model/yamnet_lora.tflite` and `trigger_head.npz`, so `check.py` will say they differ from the shipped version 4 files; the replay accuracy is the number to look at. `diag.py` and `device_eval.py` are the before/after tests.

| File | What it does |
|---|---|
| `paths.py` | Where data and caches go (all inside the project folder) |
| `get_extra_data.py`, `fetch_fsd.py` | Download the sound collections (only the FSD clips needed) |
| `prep.py`, `prep_common.py`, `prep2.py` | Turn audio into YAMNet log-mel patches, with the mixing and labels above |
| `yamnet_lora.py` | YAMNet rebuilt in plain TensorFlow with LoRA add-ons; matches Google's YAMNet exactly |
| `experiment.py`, `experiment2.py` | Train and compare frozen vs. LoRA, one step vs. two |
| `combo.py` | LoRA "trigger?" + version 3 "which?" at each threshold |
| `export_v4.py` | Fold LoRA into YAMNet and save the Pi files |
| `diag.py`, `device_eval.py` | What a model calls everyday sounds; full replay through the glasses' code |
| `final_run/` | The chosen LoRA add-ons, classifiers and results |

Licenses: ESC-50 is CC BY-NC, Speech Commands is CC BY 4.0, and the FSDKaggle2019 clips are Creative Commons (some non-commercial; each clip's license is in `extra_data/fsd/list.csv`). None of the audio is in this repo. Fine for a science fair; a commercial product would need to retrain without the non-commercial clips.
