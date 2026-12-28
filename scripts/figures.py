"""Draw the README figures from results/*.csv."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from one_month_gauge import config as C
from one_month_gauge import style
from one_month_gauge.style import AQUA, BLUE, INK, INK2, ORANGE

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def table():
    return pd.read_csv(C.RES / "table_campaigns.csv").query("base == 'Average'")


def months():
    t = table().query("plan == 'run' and days == 30").set_index("month")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.axvspan(5, 8.9, color="#cce3fd", alpha=0.45, lw=0)
    ax.text(6.95, 0.132, "monsoon", ha="center", color=INK2)
    x = np.arange(12)
    for m, c, dx, lab in (("Trusted GR4J blend", BLUE, -0.1, "Believed in part (as learned from other rivers)"),
                          ("Fully believed GR4J blend", ORANGE, 0.1, "Believed fully")):
        d = t[t.method == m].loc[range(1, 13)]
        ax.errorbar(x + dx, d.gain, yerr=[d.gain - d.low, d.high - d.gain], fmt="o-", ms=7, color=c, elinewidth=1.5, lw=1.5, label=lab)
    ax.axhline(0, color=INK, lw=1)
    ax.text(-0.42, 0.012, "no measurements", color=INK2, fontsize=9)
    ax.set_xticks(x, MONTHS)
    ax.set_ylim(-0.4, 0.16)
    ax.set_xlabel("Month with the temporary gauge (30 days)")
    ax.set_ylabel("Change in score (KGE)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    ax.set_title("Monsoon months help, if the measurements are believed only in part")
    fig.savefig(C.FIG / "months.png")


def plans():
    t = table().query("method == 'Trusted GR4J blend'").set_index(["plan", "days", "month"])
    rows = [(("run", 30, 2), "30 days in February"), (("visits", 5, 6), "5 single days, June to September"), (("run", 5, 8), "5 days in a row, August"),
            (("run", 30, 8), "30 days in August"), (("visits", 30, 6), "30 single days, June to September"), (("run", 90, 8), "90 days from August"),
            (("run", 365, 6), "A full year")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (k, name) in enumerate(rows):
        d = t.loc[k]
        ax.plot([d.low, d.high], [i, i], color=BLUE, lw=2)
        ax.plot(d.gain, i, "o", color=BLUE, ms=8)
        ax.text(0.128, i, f"{d.gain:+.2f}".replace("+0.00", "0.00"), va="center", ha="left")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [n for _, n in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.145)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in score (KGE), median river with 95% range")
    ax.set_title("A few monsoon days already help")
    fig.savefig(C.FIG / "plans.png")


def ungauged():
    u = pd.read_csv(C.RES / "table_ungauged.csv").query("score == 'kge'").set_index("model")
    names = ["Seasonal average", "Nearest gauge", "GR4J, regional", "LSTM", "LightGBM", "Average of LSTM, LightGBM and GR4J",
             "LSTM trained on this river's 1981-2004 record", "GR4J fitted to this river's 1981-2004 record"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, n in enumerate(names):
        d, c = u.loc[n], (AQUA if "record" in n else BLUE)
        lo = max(d.low, -0.6)
        ax.plot([lo, d.high], [i, i], color=c, lw=2)
        ax.plot(d["median"], i, "o", color=c, ms=8)
        ax.text(0.72, i, f"{d['median']:.2f}", va="center")
    ax.axvline(1 - 2**0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(1 - 2**0.5 + 0.01, -0.62, "always guessing the river's true mean", color=INK2, fontsize=9, va="center")
    ax.axhline(5.5, color=style.AXIS, lw=1)
    ax.set_yticks(range(len(names)), [n.replace("1981-2004", "23-year") for n in names], color=INK)
    ax.set_ylim(7.6, -1)
    ax.set_xlim(-0.6, 0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score (KGE), median river with 95% range. 1 is perfect")
    ax.set_title("What can be predicted with no gauge (blue) and with one (green)")
    fig.savefig(C.FIG / "ungauged.png")


def floods():
    t = pd.read_csv(C.RES / "table_floods.csv").set_index(["model", "score"])
    names = ["LSTM", "GR4J, regional", "LightGBM", "Average", "Average + 30 days in August", "LSTM with own 23-year record"]
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    for i, n in enumerate(names):
        d, c = t.loc[n, "maximum_bias"] * 100, (AQUA if "record" in n else BLUE)
        ax.plot([d.low, d.high], [i, i], color=c, lw=2)
        ax.plot(d["median"], i, "o", color=c, ms=8)
        ax.text(5, i, f"{d['median']:.0f}%".replace("-", "\u2212"), va="center")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-50, 14)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Highest predicted day of the year against the highest measured one (%), median river with 95% range")
    ax.set_title("Predicted floods are too small, even with 23 years of records")
    fig.savefig(C.FIG / "floods.png")


if __name__ == "__main__":
    C.FIG.mkdir(exist_ok=True)
    style.use()
    months(), plans(), ungauged(), floods()
