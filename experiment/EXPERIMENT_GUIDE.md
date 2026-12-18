# TheraPhono human study: how to run it

This runs the study exactly as the approved research plan describes it. Each person hears 4 trigger sounds, each played 4 ways, so 16 scored rounds, plus 2 practice rounds first:

| Version | What the person sees in the glasses |
|---|---|
| Sound alone | nothing, the glasses stay black |
| In sync | the calming video, exactly in time with the sound |
| 0.5 s late | the same video, starting half a second after the sound |
| 1 s late | the same video, starting one second after the sound |

After each round the person gives two numbers from 0 to 10: **distress** and **body sensations**.

Everyone wears the glasses for all 18 rounds. There's no separate "without glasses" session: the sound-alone rounds are the comparison. Each person does one session, about 15 minutes of rounds, and about 30 minutes in total with consent and setup.

The sound and the picture for each round are stored together in one video file, so they can't drift apart. `prepare_trials.py` measures every file after making it. In testing, every picture started within one video frame (1/30 of a second) of the plan, and the sound sat at exactly the same spot in all four versions.

---

## Order of events for each person

1. **Consent first.** Adults sign the consent form. Under 18: a parent signs permission and the teen signs assent. Nothing else happens before this.
2. **Questionnaire second: the Duke Misophonia Questionnaire (DMQ).** It's the screening test, done after consent and before the session. Add up the three section Score boxes (feelings, body, thoughts). **35 or more** means a symptom-severity score of 1.5 or higher, which qualifies. Below 35: thank them, and they don't do the session. Danielle should confirm this cutoff once.
3. **Give them a code**: P01, P02, P03... Write the name-to-code list on paper and keep it locked away, separate from the data. Only codes go into the computer.
4. **The session** (below): 2 practice rounds, then 16 rounds with ratings.
5. **Done.** Nothing else is required afterward.

---

## One-time setup (Windows, about 20 minutes)

**1. Software.** Open PowerShell:
```
winget install -e --id mpv-player.mpv-CI.MSVC
git clone https://github.com/Anniek99/Misophonia-Classifier.git
cd Misophonia-Classifier
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt matplotlib
```
If the folder already exists from before, run `git pull` inside it instead of `git clone`.

**2. The videos.** From https://osf.io/3ysfh/ download these five calming-video files, the ones ending in **_P**, and put them in the `experiment\videos` folder (create it if it isn't there):

| File | Sound | Calming video |
|---|---|---|
| Vid17_P | chewing | draining a towel |
| Vid18_P | gulping | stirring a stick in water |
| Vid08_P | sniffling | sweeping with a broom |
| Vid20_P | pen clicking | bike wheel spinning |
| Vid09_P | fork scraping (practice only) | turning a faucet |

The _P files already have the trigger sound on them, lined up with the picture by the database's authors. To change which sounds are used, edit `experiment\study_config.py` (one line per sound) and run step 3 again.

**3. Make the round videos** (a few minutes):
```
.venv\Scripts\python experiment\prepare_trials.py
```
It ends by printing when the picture really starts in each file. You want **OK** on every line. Copy that table into the paper's methods.

**4. Glasses and sound.**
- Plug the glasses into the laptop's USB-C. Press **Windows key + P** and pick **Extend**.
- Use **wired headphones**, not Bluetooth. Bluetooth adds a delay of a few tenths of a second to the sound, which would wreck the timing.
- Find the glasses: `.venv\Scripts\python experiment\run_session.py --which-screen`. Every screen shows a big number; type the one you see in the glasses. It's saved, so every command after that uses it.
- Check the sound: `.venv\Scripts\python experiment\run_session.py --demo`. It plays each sound once, in sync. The video should fill the glasses and the sound should be in the headphones. Set the volume while gulping plays, since it's the loudest.
- Pick one volume that's clearly audible but not painful, and **use the same volume for everyone**. The session asks for the number and saves it.

**5. Dry run.** Do one full session on yourself with a code starting with TEST, like `--participant TEST1`. Test codes are never counted in the results.

---

## On a Chromebook, or any computer with Chrome (no installing)

If the Windows computer won't show the glasses, use any computer whose USB-C port sends video (almost every Chromebook does).

1. On the computer that has the round videos, run `python experiment\build_web.py`. It makes `experiment\TheraPhono-Study.zip` (about 100 MB): one web page plus the round videos.
2. Get the zip onto the Chromebook (USB stick, Google Drive, or download it from the Claude chat), open it in the Files app, and copy the **TheraPhono-Study** folder into **My files > Downloads**.
3. Plug in the glasses and wired headphones. In **Settings > Device > Displays**, tick **Mirror built-in display**, so the glasses show exactly what the screen shows.
4. Open the folder and double-click **index.html**. It opens in Chrome.
5. Do the demo once, then type the code (P01) and the volume number and press Start. Everything else works like the Windows version: Enter to play, type the two numbers, **s** to stop, same code again to finish a stopped session.

At the end it downloads **P01.csv** into Downloads. It also keeps a backup copy in the browser, and the "Download saved answers" button gets it back. Put all the CSV files into `experiment\data\` on the Windows computer and run `analyze.py` there. The rounds, the order for each code and the answer file are identical to the Windows version.

---

## Running a session

```
.venv\Scripts\python experiment\run_session.py --participant P01
```

- It asks for the volume number, then shows a short script to read to the person.
- A black screen opens in the glasses. If the keyboard stops typing in PowerShell, click on the PowerShell window once.
- For each round: press **Enter** to play. When it ends, type the two numbers the person says out loud.
- It waits 10 seconds between rounds, then asks for Enter again. Take longer breaks whenever the person wants.
- **Stopping:** typing **s** instead of a number stops the session. Anyone can stop at any time, for any reason. Everything answered so far is saved.
- To finish a stopped session later: add `--resume` to the same command.
- The PowerShell screen only says "Round 3 of 16", never which version is playing, so the person running it can't sway the answers by accident.
- Each person gets a different random order. The same sound never comes twice in a row.

Answers are saved in `experiment\data\P01.csv` the moment they're typed.

---

## Results

After the last person:
```
.venv\Scripts\python experiment\analyze.py
```
It writes everything to `experiment\results\`:
- `summary.txt`: averages per condition, the Wilcoxon test (sound alone vs in sync), the Friedman test across the three delays with Holm-corrected follow-ups, benefit scores, effect sizes, and distress by sound. These are exactly the tests named in the research plan.
- `chart_conditions.png`: bar chart of distress and body sensations by condition.
- `chart_delay.png`: how much the picture helps at 0, 0.5 and 1 s. This is the headline chart.
- `chart_people.png`: every person's answers, one line per person.

With fewer than 6 people, the Wilcoxon test can't reach p < 0.05 no matter what. The plan's 10 to 15 people is enough.

---

## Privacy

- `experiment\data\` and `experiment\results\` are **never uploaded to GitHub**: the repo is set to skip them. The consent form promises that only the student researcher sees the data, so keep them on the laptop.
- Only codes, never names, in any file.
- The calming videos and round videos aren't uploaded either. They belong to the database, so everyone downloads their own copy.

---

## Timing check for the paper (optional, 10 minutes)

The files are exact, but the glasses and headphones each add a tiny delay of their own. To measure the whole chain: put a phone in slow-motion video mode, film one lens of the glasses from up close with an earbud right next to the phone's mic, and play the demo. Count frames between the sound starting and the picture appearing for a few "in sync" rounds. If it's under about 50 ms, write "end-to-end offset measured at X ms" in the methods.
