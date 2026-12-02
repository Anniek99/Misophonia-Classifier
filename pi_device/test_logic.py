"""
test_logic.py  --  Checks the parts of the detector that need no mic, video or TensorFlow.

Run:
    python test_logic.py

Covers the tracker, the level normalizer, the numpy head, the head export and
the wav replay path (with a fake embedder standing in for YAMNet).
"""

import io
import os
import tempfile
import wave
import zipfile

import numpy as np

import detector as D
import export_head as E

TRIGGERS = ["wet_chewing", "gulping", "fork_scraping", "pen_clicking", "sniffling"]
CLASSES = TRIGGERS + ["speech", "other"]


def feed(tracker, labels, hop=0.25, t0=0.0):
    """Feed labels one hop apart. Returns [(time, action)] for the non-empty actions."""
    out = []
    for i, label in enumerate(labels):
        t = t0 + i * hop
        action = tracker.update(label, t)
        if action:
            out.append((round(t, 2), action))
    return out


def test_tracker_needs_agreement():
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    assert feed(t, ["sniffling", "other", "sniffling", "other"]) == []
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    assert feed(t, ["sniffling", "sniffling"]) == [(0.25, ("play", "sniffling"))]


def test_tracker_ignores_speech_and_other():
    t = D.Tracker(TRIGGERS, agree=2)
    assert feed(t, ["speech"] * 10 + ["other"] * 10) == []


def test_tracker_stops_after_hold():
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    events = feed(t, ["sniffling"] * 4 + ["other"] * 20)
    # Last sniffling window is at 0.75 s, so the stop comes on the first window past 3.75 s.
    assert events == [(0.25, ("play", "sniffling")), (4.0, ("stop", None))], events


def test_tracker_refreshes_while_sound_continues():
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    labels = (["sniffling", "sniffling"] + ["other"] * 8) * 4   # a sniff every 2.5 s
    events = feed(t, labels)
    assert events == [(0.25, ("play", "sniffling"))], events


def test_tracker_switches_after_min_hold():
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    events = feed(t, ["sniffling", "sniffling", "gulping", "gulping", "gulping", "gulping", "gulping"])
    # Playing since 0.25 s. Gulping agrees at 0.75 s but min-hold blocks it until 1.25 s.
    assert events == [(0.25, ("play", "sniffling")), (1.25, ("play", "gulping"))], events


def test_tracker_one_stray_window_doesnt_switch():
    t = D.Tracker(TRIGGERS, agree=2, hold=3.0, min_hold=1.0)
    events = feed(t, ["sniffling"] * 6 + ["gulping"] + ["sniffling"] * 6)
    assert events == [(0.25, ("play", "sniffling"))], events


def test_normalizer_modes():
    quiet = (np.random.default_rng(0).normal(size=D.WINDOW_SAMPLES) * 0.001).astype(np.float32)
    assert np.array_equal(D.LevelNormalizer("none").apply(quiet), quiet)

    fixed = D.LevelNormalizer("fixed", gain_db=20.0).apply(quiet)
    assert abs(D.dbfs(fixed) - (D.dbfs(quiet) + 20.0)) < 0.1

    agc = D.LevelNormalizer("agc", target_db=-23.0)
    out = agc.apply(quiet)
    assert abs(D.dbfs(out) - (-23.0)) < 0.5, D.dbfs(out)


def test_normalizer_caps_gain_and_clips():
    silence = np.full(D.WINDOW_SAMPLES, 1e-6, dtype=np.float32)   # about -120 dBFS
    agc = D.LevelNormalizer("agc", target_db=-23.0, max_gain_db=40.0)
    assert abs(D.dbfs(agc.apply(silence)) - (-80.0)) < 0.5        # +40 dB, not +97
    loud = np.ones(D.WINDOW_SAMPLES, dtype=np.float32)
    assert D.LevelNormalizer("fixed", gain_db=20.0).apply(loud).max() <= 1.0


def test_normalizer_agc_moves_slowly():
    agc = D.LevelNormalizer("agc", target_db=-23.0, agc_seconds=10.0, hop=0.25)
    rng = np.random.default_rng(1)
    quiet = (rng.normal(size=D.WINDOW_SAMPLES) * 0.001).astype(np.float32)
    loud = quiet * 100.0
    for _ in range(40):
        agc.apply(quiet)
    before = agc.current_gain_db()
    agc.apply(loud)
    # One loud window out of a 10 s memory shouldn't swing the gain by the full 40 dB.
    assert before - agc.current_gain_db() < 25.0


def make_fake_keras(path, rng, hidden=256, n_out=7):
    """Build a file laid out like a Keras 3 .keras archive, using only h5py."""
    import h5py
    W1 = rng.normal(size=(1024, hidden)).astype(np.float32)
    b1 = rng.normal(size=hidden).astype(np.float32)
    W2 = rng.normal(size=(hidden, n_out)).astype(np.float32)
    b2 = rng.normal(size=n_out).astype(np.float32)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.create_dataset("layers/dense/vars/0", data=W1)
        f.create_dataset("layers/dense/vars/1", data=b1)
        f.create_dataset("layers/dense_1/vars/0", data=W2)
        f.create_dataset("layers/dense_1/vars/1", data=b2)
        # Adam's state: two arrays shaped like each weight. The export must skip these.
        f.create_dataset("optimizer/vars/0", data=np.zeros((), dtype=np.int64))
        for i, w in enumerate((W1, W1, b1, b1, W2, W2, b2, b2)):
            f.create_dataset(f"optimizer/vars/{i + 2}", data=np.zeros_like(w))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("model.weights.h5", buf.getvalue())
        z.writestr("config.json", "{}")
    return W1, b1, W2, b2


def test_export_and_numpy_head():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        W1, b1, W2, b2 = make_fake_keras(os.path.join(d, "head.keras"), rng)
        with open(os.path.join(d, "classes.txt"), "w") as f:
            f.write("\n".join(CLASSES) + "\n")
        npz = E.export(d)
        head = D.NumpyHead(npz)
        x = rng.normal(size=1024).astype(np.float32)
        logits = np.maximum(x @ W1 + b1, 0) @ W2 + b2
        want = np.exp(logits - logits.max())
        want /= want.sum()
        got = head.probs(x)
        assert np.allclose(got, want, atol=1e-5)
        assert abs(got.sum() - 1.0) < 1e-5


class FakeHead:
    """Turns the fake embedder's one-number 'embedding' straight into a class."""
    def probs(self, embedding):
        p = np.full(len(CLASSES), 0.01)
        p[int(embedding)] = 1.0
        return p / p.sum()


def test_wav_replay_end_to_end():
    # 2 s silence, 3 s loud noise, 6 s silence. The fake embedder calls any audible window sniffling.
    rng = np.random.default_rng(3)
    audio = np.concatenate([np.zeros(2 * D.SAMPLE_RATE), rng.normal(size=3 * D.SAMPLE_RATE) * 0.1,
                            np.zeros(6 * D.SAMPLE_RATE)])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(D.SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        wav = D.read_wav(path)

    pipeline = D.Pipeline(embed=lambda w: CLASSES.index("sniffling"), head=FakeHead(), classes=CLASSES,
                          normalizer=D.LevelNormalizer("agc"), tracker=D.Tracker(TRIGGERS),
                          gate_db=-55.0)
    events = []
    for t, window in D.wav_windows(wav, 0.25):
        r = pipeline.step(window, t)
        if r["action"]:
            events.append((t, r["action"]))
    assert [a for _, a in events] == [("play", "sniffling"), ("stop", None)], events
    play_t, stop_t = events[0][0], events[1][0]
    assert 2.0 < play_t < 3.0, play_t        # noise starts at 2.0 s
    # Noise ends at 5.0 s. Windows hold some noise until about 5.9 s, then the 3 s hold runs.
    assert 8.0 < stop_t < 9.5, stop_t


def test_window_size():
    wav = np.zeros(D.SAMPLE_RATE * 2, dtype=np.float32)
    assert all(len(w) == D.WINDOW_SAMPLES for _, w in D.wav_windows(wav, 0.25))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\nAll {len(tests)} checks passed.")
