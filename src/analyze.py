import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("report")
P = [1, 4, 9, 16]
MODES = ["replace", "async", "persistent"]
LABEL = dict(replace="Sendrecv_replace", blocking="Sendrecv",
             immediate="Счёт после Waitall", async_="Isend / Irecv",
             persistent="Startall")
LABEL["async"] = LABEL.pop("async_")
COLORS = ["#235795", "#c64c22", "#00816e"]
samples = defaultdict(list)
stats = {}
for p in P:
    with (OUT / f"p{p}.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 378
        for row in rows:
            test, case, mode = (row[k] for k in ("test", "case", "mode"))
            assert int(row["p"]) == p
            scale = 1000 if test == "cg" else 1e6 / int(row["steps"])
            samples[test, case, mode, p].append(float(row["seconds"]) * scale)


with (OUT / "metrics.csv").open("w", newline="") as out:
    table = csv.writer(out)
    table.writerow("test case mode p unit q25 median q75 speedup efficiency ratio".split())
    for key, times in sorted(samples.items()):
        test, case, mode, p = key
        assert len(times) == 9 and min(times) > 0
        low, med, high = np.percentile(times, [25, 50, 75])
        speed = np.median(samples[test, case, mode, 1]) / med
        base = "replace" if test in ("cg", "cycle") else "blocking"
        ratio = np.median(samples[test, case, base, p]) / med
        stats[key] = (med, speed, speed/p, low, high, ratio)
        cg = test == "cg"
        table.writerow([*key, "ms" if cg else "us", low, med, high,
                        speed if cg else "", speed/p if cg else "",
                        "" if mode.startswith("only") else ratio])


def series(ax, test, case, modes, metric):
    for j, mode in enumerate(modes):
        vals = np.array([stats[test, case, mode, p] for p in P])
        ax.plot(P, vals[:, metric], "os^"[j]+"-", lw=2, color=COLORS[j],
                label=LABEL[mode], markersize=5)
        if metric == 0:
            ax.fill_between(P, vals[:, 3], vals[:, 4], alpha=.11, color=COLORS[j])
    ax.set_xticks(P)
    ax.grid(alpha=.22)
    ax.spines[["right", "top"]].set_visible(False)
    if metric:
        ax.axhline(1, ls=":", color="#555555")


def save(fig, axes, name, title):
    for ax in axes[-1]:
        ax.set_xlabel("Число процессов")
    fig.suptitle(title, fontsize=16, weight="bold", y=.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .95), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(OUT / (name+".png"), dpi=160)
    plt.close(fig)


fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for col, case in enumerate("ABC"):
    axes[0, col].set_title("Набор "+case)
    for row, label in enumerate(["Время, мс", "Ускорение", "Эффективность"]):
        series(axes[row, col], "cg", case, MODES, row)
        if col == 0:
            axes[row, col].set_ylabel(label)
save(fig, axes, "cg", "Метод сопряжённых градиентов")

for test, cases, modes, title in [
    ("cycle", ["1", "2x3", "128x128", "512x512"], MODES, "Сдвиг по кольцу"),
    ("work", ["10", "16384", "262144"], ["blocking", "immediate", "async"],
     "Обмен и независимые вычисления"),
    ("basic", ["1", "10"], ["blocking", "async"],
     "Передача коротких сообщений без вычислений")
]:
    if test == "work":
        LABEL["async"] = "Счёт до Waitall"
    elif test == "basic":
        LABEL["async"] = "Isend / Irecv"
    fig, axes = plt.subplots(2, len(cases), figsize=(max(9, 3.8*len(cases)), 6.6))
    for col, case in enumerate(cases):
        for row, metric in enumerate([0, 5]):
            series(axes[row, col], test, case, modes, metric)
        axes[0, col].set_title(case.replace("x", " × ")+" int32")
    axes[0, 0].set_ylabel("Время шага, мкс")
    axes[1, 0].set_ylabel("Время базы / время варианта")
    save(fig, axes, test, title)
