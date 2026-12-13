"""Add the FSDKaggle2019 household clips (and real chewing clips) to the sets prep.py built.

  train_fsd       household + pet + body sounds -> other, voices -> speech,
                  chewing (70% of clips) -> wet_chewing, each chewing clip 3x like prep.py
  train_sipping   ESC-50 drinking_sipping folds 1-3 -> gulping (optional, tested separately)
  val_household / test_household   held-out household clips at trigger loudness
  test_chew_fsd   the other 30% of chewing clips: a new chewing test from different people
"""
import csv
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

sys.argv = [sys.argv[0]]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prep_common.py")).read())

rows = list(csv.DictReader(open(os.path.join(P.FSD, "list.csv"))))
print(len(rows), "FSD clips")

train = Bank()
val, test, chew_test = Bank(), Bank(), Bank()
for r in rows:
    x = load(r["path"])
    if len(x) < 4000:
        continue
    role, split = r["role"], r["split"]
    src = f"fsd:{r['label']}:{os.path.basename(r['path'])}"
    if role == "wet_chewing":
        x = to_level(x + hiss(len(x), -72), -22)
        P = patches(x, 24 if split == "train" else 48)
        loud = loud_mask(x, len(P), 24 if split == "train" else 48)
        if split == "test":
            chew_test.add(P, [CI["wet_chewing"]] * len(P), src, loud)
            continue
        train.add(P, [CI["wet_chewing"] if l else CI["other"] for l in loud], src + ":0", loud)
        for k in (1, 2):
            z = mic_tone(x * 10 ** (rng.uniform(-12, 6) / 20))
            if rng.random() < 0.8:
                bg = background(len(z))
                z = z + bg * (rms_loud(z) / rms_loud(bg)) * 10 ** (-rng.uniform(3, 20) / 20)
            z = np.clip(z + hiss(len(z), rng.uniform(-75, -55)), -1, 1)
            Pz = patches(z, 24)
            m = min(len(Pz), len(loud))
            train.add(Pz[:m], [CI["wet_chewing"] if l else CI["other"] for l in loud[:m]],
                      f"{src}:{k}", loud[:m])
        continue
    lab = CI["speech"] if role == "speech" else CI["other"]
    if split == "train":
        x = to_level(mic_tone(x + hiss(len(x), rng.uniform(-75, -55))), -22 + rng.uniform(-20, 4))
        P = patches(x, 48)
        loud = loud_mask(x, len(P), 48)
        train.add(P, [lab if (l or lab == CI["other"]) else CI["other"] for l in loud], src, loud)
    else:
        x = to_level(x + hiss(len(x), -70), -22)
        P = patches(x, 48)
        loud = loud_mask(x, len(P), 48)
        (val if split == "val" else test).add(
            P, [lab if (l or lab == CI["other"]) else CI["other"] for l in loud], src, loud)
train.save("train_fsd")
val.save("val_household")
test.save("test_household")
chew_test.save("test_chew_fsd")

sip = Bank()
for r in [r for r in esc_rows_all if r["category"] == "drinking_sipping" and r["fold"] in "123"]:
    x = to_level(load(esc_path(r)) + hiss(5 * SR, -72), -22)
    P = patches(x, 24)
    loud = loud_mask(x, len(P), 24)
    sip.add(P, [CI["gulping"] if l else CI["other"] for l in loud], f"sip:{r['filename']}:0", loud)
    z = mic_tone(x * 10 ** (rng.uniform(-12, 6) / 20))
    bg = background(len(z))
    z = np.clip(z + bg * (rms_loud(z) / rms_loud(bg)) * 10 ** (-rng.uniform(3, 20) / 20)
                + hiss(len(z), rng.uniform(-75, -55)), -1, 1)
    Pz = patches(z, 24)
    m = min(len(Pz), len(loud))
    sip.add(Pz[:m], [CI["gulping"] if l else CI["other"] for l in loud[:m]], f"sip:{r['filename']}:1", loud[:m])
sip.save("train_sipping")
print("done")
