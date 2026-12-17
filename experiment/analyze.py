"""
analyze.py  --  the study's results, done the way the research plan says.

    python experiment/analyze.py

Reads every experiment/data/*.csv and writes experiment/results/. Practice rounds and dry runs
(codes starting with TEST) are left out.
    summary.txt            every number below, ready for the paper
    condition_means.csv    each person's average per condition (codes only)
    chart_conditions.png   bar chart: distress and body sensations by condition
    chart_delay.png        how the benefit of the picture changes as it gets later
    chart_people.png       each person's answers, one thin line per person

The tests (from the research plan):
  1. Sound alone vs picture in sync: Wilcoxon signed-rank test (paired, fits 0-10 ratings).
  2. In sync vs 500 ms late vs 1000 ms late: Friedman test, then paired Wilcoxon tests
     with a Holm correction to find where the benefit drops off.
  3. Benefit score per person and delay: distress with sound alone minus distress with the picture.
  4. The same for body sensations. Effect sizes are matched-pairs rank-biserial correlations
     (from -1 to 1; 0 means no effect).
"""

import csv
import glob
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study_config as C  # noqa: E402

LABELS = {"alone": "Sound alone", "sync": "In sync", "late500": "0.5 s late", "late1000": "1 s late"}
MEASURES = {"distress": "Distress", "body": "Body sensations"}
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def load(data_dir):
    """person -> {(sound, condition): {"distress": x, "body": y}}. A redone round keeps its last answer."""
    people = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["practice"] != "no" or row["distress"] == "" or row["body"] == "":
                    continue
                if row["participant"].upper().startswith("TEST"):     # dry runs never count
                    continue
                people.setdefault(row["participant"], {})[(row["sound"], row["condition"])] = {
                    "distress": float(row["distress"]), "body": float(row["body"])}
    return people


def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation for a - b (positive: a is higher)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.all(a == b):
        return None, 1.0
    res = stats.wilcoxon(a, b)
    return float(res.statistic), float(res.pvalue)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - k) * pvals[i]))
        adj[i] = running
    return adj


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    data_dir = os.path.join(HERE, "data") if len(sys.argv) < 2 else sys.argv[1]
    out_dir = os.path.join(HERE, "results") if len(sys.argv) < 3 else sys.argv[2]
    people = load(data_dir)
    if not people:
        sys.exit(f"No session data in {data_dir} yet.")
    os.makedirs(out_dir, exist_ok=True)
    conds = list(C.CONDITIONS)
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    # Each person's average per condition, over the four sounds.
    means = {}
    for pid, answers in sorted(people.items()):
        m = {}
        for cond in conds:
            got = [v for (s, c), v in answers.items() if c == cond]
            if got:
                m[cond] = {k: float(np.mean([g[k] for g in got])) for k in MEASURES}
        if len(m) == len(conds):
            means[pid] = m
    incomplete = sorted(set(people) - set(means))
    ids = sorted(means)
    n = len(ids)
    full = [p for p in ids if len(people[p]) == len(C.SOUNDS) * len(conds)]

    say("TheraPhono study results")
    say("=" * 60)
    say(f"People with every condition: {n}   (all 16 rounds: {len(full)})")
    if incomplete:
        say(f"Left out, missing a whole condition: {', '.join(incomplete)}")
    if n < 6:
        say("Note: with fewer than 6 people, a Wilcoxon test can't reach p < 0.05 whatever the ratings.")
    say()

    with open(os.path.join(out_dir, "condition_means.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant"] + [f"{k}_{c}" for k in MEASURES for c in conds])
        for p in ids:
            w.writerow([p] + [round(means[p][c][k], 3) for k in MEASURES for c in conds])

    summary = {}
    for key, name in MEASURES.items():
        col = {c: np.array([means[p][c][key] for p in ids]) for c in conds}
        summary[key] = col
        say(f"{name} (0 to 10), average of each person's average")
        for c in conds:
            x = col[c]
            sd = x.std(ddof=1) if n > 1 else 0.0
            say(f"   {LABELS[c]:<13} mean {x.mean():5.2f}   SD {sd:4.2f}   median {np.median(x):5.2f}")
        say()
        if n >= 2:
            stat, p = wilcoxon(col["alone"], col["sync"])
            r = rank_biserial(col["alone"], col["sync"])
            say(f"   1. Sound alone vs in sync: Wilcoxon W = {stat}, {p_text(p)}, effect size r = {r:+.2f}")
            say("      (positive r: lower ratings with the picture in sync)")
        if n >= 3:
            fr = stats.friedmanchisquare(col["sync"], col["late500"], col["late1000"])
            say(f"   2. In sync vs 0.5 s vs 1 s late: Friedman chi-square = {fr.statistic:.2f}, "
                f"{p_text(fr.pvalue)}")
            pairs = [("sync", "late500"), ("sync", "late1000"), ("late500", "late1000")]
            raw = [wilcoxon(col[a], col[b])[1] for a, b in pairs]
            for (a, b), pr, pa in zip(pairs, raw, holm(np.array(raw))):
                say(f"      {LABELS[a]} vs {LABELS[b]}: {p_text(pr)}, Holm-corrected {p_text(pa)}, "
                    f"r = {rank_biserial(col[b], col[a]):+.2f}")
            say("      (positive r: ratings go up when the picture comes later)")
        say("   3. Benefit of the picture (sound alone minus with picture; above 0 = it helped)")
        for c in ["sync", "late500", "late1000"]:
            b = col["alone"] - col[c]
            sd = b.std(ddof=1) if n > 1 else 0.0
            say(f"      {LABELS[c]:<13} {b.mean():+5.2f}   SD {sd:4.2f}   helped {int((b > 0).sum())} of {n}")
        say()

    say("Distress by sound (average over people)")
    say(f"   {'sound':<14}" + "".join(f"{LABELS[c]:>14}" for c in conds))
    for s in C.SOUNDS:
        row = []
        for c in conds:
            v = [people[p][(s, c)]["distress"] for p in ids if (s, c) in people[p]]
            row.append(f"{np.mean(v):14.2f}" if v else f"{'-':>14}")
        say(f"   {s:<14}" + "".join(row))

    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    try:
        charts(summary, ids, out_dir)
        print(f"\nCharts and summary saved in {out_dir}")
    except ImportError:
        print(f"\nSummary saved in {out_dir}. For the charts: pip install matplotlib, then run this again.")


def charts(summary, ids, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False})
    conds = list(C.CONDITIONS)
    n = len(ids)
    colors = {"distress": BLUE, "body": ORANGE}

    # 1. Bars by condition, with standard-error whiskers.
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    x = np.arange(len(conds))
    width = 0.36
    for i, (key, name) in enumerate(MEASURES.items()):
        vals = [summary[key][c].mean() for c in conds]
        se = [summary[key][c].std(ddof=1) / np.sqrt(n) if n > 1 else 0 for c in conds]
        pos = x + (i - 0.5) * (width + 0.02)
        ax.bar(pos, vals, width, color=colors[key], label=name, zorder=2)
        ax.errorbar(pos, vals, yerr=se, fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=3)
        for px, v, e in zip(pos, vals, se):
            ax.text(px, v + e + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, [LABELS[c] for c in conds])
    ax.set_ylim(0, 10)
    ax.set_ylabel("Rating (0 to 10)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Ratings by condition (n = {n}, whiskers = standard error)", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart_conditions.png"))
    plt.close(fig)

    # 2. Benefit vs delay, one panel per measure; thin lines are people, thick line is the average.
    delays = [0, 500, 1000]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=200, sharey=True)
    for ax, (key, name) in zip(axes, MEASURES.items()):
        col = summary[key]
        ben = np.array([[col["alone"][i] - col[c][i] for c in ["sync", "late500", "late1000"]]
                        for i in range(n)])
        for row in ben:
            ax.plot(delays, row, color="#c8c8c8", linewidth=1, zorder=1)
        mean = ben.mean(axis=0)
        ax.plot(delays, mean, color=colors[key], linewidth=2.5, marker="o", markersize=7, zorder=3)
        for d, m in zip(delays, mean):
            ax.text(d, m + 0.25, f"{m:+.1f}", ha="center", fontsize=9, color=INK)
        ax.axhline(0, color=INK2, linewidth=1, zorder=2)
        ax.set_xticks(delays, ["In sync", "0.5 s late", "1 s late"])
        ax.set_title(name, loc="left", fontsize=12)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("Benefit of the picture\n(sound alone minus with picture)")
    fig.suptitle("Does the picture help less when it comes later?  Grey lines are people.",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart_delay.png"))
    plt.close(fig)

    # 3. Each person across the four conditions.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=200, sharey=True)
    xs = np.arange(len(conds))
    for ax, (key, name) in zip(axes, MEASURES.items()):
        col = summary[key]
        for i in range(n):
            ax.plot(xs, [col[c][i] for c in conds], color="#c8c8c8", linewidth=1, marker="o",
                    markersize=4, zorder=1)
        ax.plot(xs, [col[c].mean() for c in conds], color=colors[key], linewidth=2.5, marker="o",
                markersize=8, zorder=3, label="Average")
        ax.set_xticks(xs, [LABELS[c] for c in conds])
        ax.set_ylim(0, 10)
        ax.set_title(name, loc="left", fontsize=12)
        ax.yaxis.grid(True, color=GRID, zorder=0)
    axes[0].set_ylabel("Rating (0 to 10)")
    fig.suptitle("Each person's average rating per condition (grey) and the group average",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart_people.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
