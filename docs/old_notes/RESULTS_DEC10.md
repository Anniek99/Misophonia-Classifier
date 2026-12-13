# TheraPhono classifier: what changed on Dec 10, and why

All numbers are on the 6 OVS test videos (165 one-second pieces), which are never used in training. Same YAMNet, same training audio. Call the method "transfer learning on frozen YAMNet embeddings," not "fine-tuning."

## Step-by-step results

| Step | Accuracy | Macro F1 | Fires on a quiet room? |
|---|---|---|---|
| Original model (small neural net, 1-second decisions) | 65.1% | 0.622 | Yes, 100% of the time |
| + The device averages its last 5 guesses (about 2.9 s of sound, re-decided every 0.48 s) | 84.8% | 0.829 | Yes, 100% |
| + One linear classifier trained on all the training audio | 89.8% | 0.882 | Yes, 100% |
| + 30 quiet room-tone clips added to "other" | **89.7%** | **0.889** | **No, 0.3%** |

Rows 1 and 2 are averages of 5 runs (seeds 42 to 46). Rows 3 and 4 are a single model with no random split, so every run gives the same answer. The final model on 1-second decisions scores 70.3% (macro F1 0.696).

**Same model, run the way the Pi runs it** (`detect_live.py --file` on each test video, using the small `.tflite` YAMNet, live-style volume matching and no whole-file normalization): 144 of 159 decisions correct, **about 91%**.

**Reaction time** (replaying each test video after 4 s of room noise): median 1.7 s and worst 3.4 s with 5-guess averaging, vs 1.0 s with 1-second decisions. YAMNet needs about 1 second of sound before it can say anything, so 1 second is the floor for this design.

## Per sound (final model, 5-guess averaging, all pieces)

| Sound | Test pieces | Recall | Precision | F1 |
|---|---|---|---|---|
| wet_chewing | 33 | 88% | 91% | 0.892 |
| gulping | 26 | 96% | 96% | 0.962 |
| fork_scraping | 26 | 73% | 90% | 0.809 |
| pen_clicking | 27 | 89% | 77% | 0.828 |
| sniffling | 53 | 96% | 94% | 0.953 |

Fork scraping is still the weakest. YAMNet hears most fork training files as "glass, clink, cowbell" (a fork **tapping** a plate) but the fork test video as "dishes, cutlery" (**scraping**). New recordings of real scraping should fix this.

## Why each change helped

1. **Averaging guesses.** One second of chewing can sound like one second of clicking. Over 3 seconds, the pattern is clearer. Your device already waits for agreement between guesses (`simulate_realtime.py`), so this scores the test the way the device actually decides.
2. **Linear classifier on all the audio.** The neural net held out 20% of files to decide when to stop training. With so few files per class, that threw away data. A linear classifier doesn't need that holdout, and it can't memorize a recording as easily. Accuracy was the same for regularization strengths from 0.01 to 0.2, so this isn't a lucky setting.
3. **Room tone.** The old model had never heard a quiet room labeled "not a trigger," so it called room hum a trigger every time. In real life the glasses would never stop playing videos. Adding computer-made quiet room noise to "other" fixed it without hurting accuracy. **This is a good judging story: accuracy alone hid a problem that would have broken the device.**

## Things we tried that did NOT work (report these too)

- **Adding background noise to all training audio** to match the test videos: 65.1% down to 59.5%. Pen clicking got much worse, probably because noise buries short clicks.
- **Adding matched noise to Annie's own Sep 23 recording:** 65.1% down to 60.6%. That recording sounds like a fork clinking on glass, so adding noise didn't fix the real mismatch (clinking vs scraping).
- **Labeling the quiet seconds inside trigger files as "other"**: 65.1% down to 58.3%.

## Be upfront about these limits

- **Settings were chosen while looking at this test.** About 25 settings were tried on the same 6 videos. The two big gains held up in every version, but the real proof is a second test on recordings the model has never seen (`my_test`).
- **The test is small.** With 165 pieces from 6 videos, 90% could be anywhere from roughly 85% to 95%.
- **"All pieces" counts background seconds as triggers.** About a quarter of the test seconds are just room sound between chews or sniffs. The "sound pieces" score leaves those out. Both are in `results_v2.csv`.
- **The room-noise false alarm test uses computer-made noise.** Real-world false alarms need `neutral_audio` (everyday recordings).
- **The model's accuracy depends on mic volume.** About 7 to 10 points are lost if the volume is 10 dB off, which is why `detect_live.py --calibrate` exists.
