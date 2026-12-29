"""Make the two figures for the README.

Run from the project folder, after src.score:  python -m src.plots
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.summary import summarise

BLUE, GREY, INK, MUTED, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e6e6e6"


def interval(scores, column):
    """95% bootstrap range of the average at each strength.

    Resamples whole subjects, because the simple and messy mug (and the 8 seeds
    of each) are not independent of one another.
    """
    rng = np.random.default_rng(0)
    table = scores.groupby(["subject", "strength"])[column].agg(["sum", "count"]).unstack()
    picks = rng.integers(0, len(table), size=(4000, len(table)))
    means = table["sum"].to_numpy()[picks].sum(axis=1) / table["count"].to_numpy()[picks].sum(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def main_plot(images, varieties):
    table = summarise(images, varieties)
    x, y = table["right"].to_numpy(), table["variety"].to_numpy()
    xlow, xhigh = interval(images, "right")
    ylow, yhigh = interval(varieties, "variety")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    fig, ax = plt.subplots(figsize=(8.4, 5.6), dpi=160)
    ax.errorbar(x, y, xerr=[x - xlow, xhigh - x], yerr=[y - ylow, yhigh - y],
                fmt="none", ecolor=BLUE, alpha=0.35, elinewidth=1.2)
    ax.plot(x, y, color=BLUE, lw=2, zorder=2)
    ax.scatter(x, y, s=80, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
               label="Scored against its own sketch")
    ax.scatter(table["wrong"], y, s=60, marker="D", facecolor="white", edgecolor=GREY,
               linewidth=1.5, zorder=3, label="Baseline: scored against a wrong sketch")

    for strength, px, py, low in zip(table.index, x, y, xlow):
        weight = "bold" if strength == 0.75 else "normal"
        if strength >= 0.5:  # left of the range bar
            ax.annotate(f"{strength:g}", (low, py), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontweight=weight)
        else:  # above and left, clear of both range bars
            text = "0 (baseline: sketch ignored)" if strength == 0 else f"{strength:g}"
            ax.annotate(text, (px, py), xytext=(-8, 9), textcoords="offset points", ha="right")
    ax.annotate("Numbers are control strength", (x[1], y[1]), xytext=(14, -22),
                textcoords="offset points", color=MUTED, fontsize=10)

    ax.set_xlim(0, 41)
    ax.set_ylim(0.38, 0.9)
    ax.set_xlabel("Sketch error (pixels): lower follows the sketch more closely", color=MUTED)
    ax.set_ylabel("Variety between seeds (LPIPS)", color=MUTED)
    ax.set_title("Past a strength of 0.75, variety keeps falling\nbut the sketch is not followed measurably better",
                 loc="left", fontsize=14, fontweight="bold", pad=14)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.25, 0.0), frameon=False, fontsize=10)
    fig.text(0.01, 0.01, "30 sketches x 8 seeds per strength. Bars: 95% bootstrap range over 20 subjects.\n"
             "The rise in error at 1.5 is probably the measure missing faint outlines.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("figures/main_plot.png", facecolor="white")
    print("Saved figures/main_plot.png")


def grid(images):
    """First sketch of each group, seed 0, so nothing is picked for its looks."""
    size, left, top = 256, 0, 34
    strengths = sorted(images["strength"].unique())
    names = images.drop_duplicates("group")["sketch"]
    sheet = Image.new("RGB", ((len(strengths) + 1) * size, top + len(names) * size), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for i, title in enumerate(["Sketch"] + [f"Strength {s:g}" for s in strengths]):
        draw.text((i * size + size / 2, top / 2), title, fill=INK, font=font, anchor="mm")
    for r, name in enumerate(names):
        rows = images[(images["sketch"] == name) & (images["seed"] == 0)].sort_values("strength")
        for c, file in enumerate([f"data/sketches/{name}.png", *rows["file"]]):
            tile = Image.open(file).convert("RGB").resize((size - 4, size - 4), Image.LANCZOS)
            sheet.paste(tile, (left + c * size + 2, top + r * size + 2))
    sheet.save("figures/grid.png")
    print("Saved figures/grid.png")


if __name__ == "__main__":
    scores = pd.read_csv("results/image_scores.csv")
    main_plot(scores, pd.read_csv("results/variety.csv"))
    grid(scores)
