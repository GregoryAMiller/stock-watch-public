"""The standups' charts: the account's path beside what it must beat, and where it ended among the random pickers.

Each thing drawn keeps one colour in every chart, from a palette checked for colour-blind
readers. The first eight names have a colour each. A later model takes a colour from an earlier
round's model, never one of the three shown in every chart, and no chart may draw two things
in one colour. Lines are named at their ends as well as in the legend, because some colours
are light on white.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

SURFACE, TEXT, MUTED, GRID, LUCK = "#ffffff", "#191919", "#666666", "#e6e6e6", "#c9c9c9"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# the order is the record: append a new name, never reorder
NAMES = ["S&P 500 fund", "Equal weight", "Reversal", "Momentum", "Price model", "Filing counts model", "Earnings move model",
         "Industry price model", "Filing items model", "Release words model", "Tree price model",
         "Night and day model", "Year-high model", "Stress tree model"]


ALWAYS = ("S&P 500 fund", "Equal weight", "Price model")       # in every chart: their colours are never lent


def colour(name: str) -> str:
    if name not in NAMES:
        raise ValueError(f"{name!r} has no colour yet: append it to charts.NAMES")
    position = NAMES.index(name)
    if position >= len(PALETTE):
        lent = [slot for slot in range(len(PALETTE)) if NAMES[slot] not in ALWAYS]
        position = lent[(position - len(PALETTE)) % len(lent)]
    return PALETTE[position]


def _apart(names) -> None:
    colours = [colour(name) for name in names]
    if len(set(colours)) < len(colours):
        raise ValueError(f"two of {list(names)} share a colour: show them in separate charts")


def _frame(title: str, subtitle: str):
    figure, axes = plt.subplots(figsize=(9, 4.8), dpi=150, facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0, labelsize=9)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    figure.text(0.06, 0.95, title, color=TEXT, fontsize=13, fontweight="bold", va="top")
    figure.text(0.06, 0.885, subtitle, color=MUTED, fontsize=9.5, va="top")
    figure.subplots_adjust(left=0.06, right=0.80, top=0.78, bottom=0.10)
    return figure, axes


def _spread(values: list, gap: float) -> list:
    """Label heights no closer than ``gap``, in the order of ``values``, moved as little as needed."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed -= (placed - np.array(values, dtype=float)[order]).mean()
    out = np.empty(len(values))
    out[order] = placed
    return list(out)


def curves(series: dict, path, title: str, subtitle: str) -> None:
    """Dollars over time, one line per name of ``series`` (a dict of name to a Series by day)."""
    _apart(series)
    figure, axes = _frame(title, subtitle)
    for name, values in series.items():
        axes.plot(values.index, values.to_numpy(), color=colour(name), linewidth=2, label=name)
    ends = [float(values.iloc[-1]) for values in series.values()]
    low, high = axes.get_ylim()
    for (name, values), height in zip(series.items(), _spread(ends, (high - low) * 0.055)):
        axes.annotate(f"{name}  ${values.iloc[-1]:,.0f}", xy=(values.index[-1], height), xytext=(8, 0),
                      textcoords="offset points", color=TEXT, fontsize=9, va="center", annotation_clip=False)
        axes.plot([values.index[-1]], [values.iloc[-1]], marker="o", markersize=5, color=colour(name),
                  markeredgecolor=SURFACE, markeredgewidth=1.5, clip_on=False)
    axes.yaxis.set_major_formatter(lambda value, _: f"${value:,.0f}")
    axes.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, labelcolor=TEXT,
                ncol=len(series), borderaxespad=0.2, handlelength=1.6, columnspacing=1.6)
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def luck(pickers, marks: dict, level: float, path, title: str, subtitle: str) -> None:
    """Where each name of ``marks`` (name to dollars) ended among the random pickers' accounts."""
    _apart(marks)
    figure, axes = _frame(title, subtitle)
    axes.hist(pickers, bins=40, color=LUCK, edgecolor=SURFACE, linewidth=1)
    top = axes.get_ylim()[1]
    bar = float(np.percentile(pickers, level * 100))
    # the bar is named in the legend, not beside its line, where a model's line can sit under the words
    axes.axvline(bar, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)),
                 label=f"{level:.0%} of random pickers ended below ${bar:,.0f}")
    for name, value in marks.items():
        axes.axvline(value, color=colour(name), linewidth=2, label=f"{name}  ${value:,.0f}")
    axes.set_ylim(0, top)
    axes.xaxis.set_major_formatter(lambda value, _: f"${value:,.0f}")
    axes.set_ylabel("random pickers", color=MUTED, fontsize=9)
    axes.grid(False)
    rows = -(-(len(marks) + 1) // 3)
    figure.subplots_adjust(right=0.94, top=0.80 - 0.045 * rows)
    axes.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, labelcolor=TEXT, ncol=3,
                borderaxespad=0.2, handlelength=1.6, columnspacing=1.6)
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def by_year(values: dict, errors: dict, path, title: str, subtitle: str) -> None:
    """One bar per year for one measure, each with a whisker of two standard errors either way."""
    figure, axes = _frame(title, subtitle)
    years = list(values)
    heights = [values[year] for year in years]
    axes.bar(range(len(years)), heights, width=0.55, color=PALETTE[0], zorder=2)
    axes.errorbar(range(len(years)), heights, yerr=[2 * errors[year] for year in years], fmt="none", ecolor=MUTED,
                  elinewidth=1.2, capsize=4, zorder=3)
    axes.axhline(0, color=TEXT, linewidth=0.8, zorder=1)
    for position, height in enumerate(heights):
        reach = 2 * errors[years[position]]
        axes.annotate(f"{height:+.3f}", xy=(position, height + reach if height >= 0 else height - reach), xytext=(0, 5 if height >= 0 else -5),
                      textcoords="offset points", ha="center", va="bottom" if height >= 0 else "top", color=TEXT, fontsize=9)
    axes.set_xticks(range(len(years)), [str(year) for year in years])
    low, high = axes.get_ylim()
    axes.set_ylim(low - 0.12 * (high - low), high + 0.08 * (high - low))       # room for the figures past the whiskers
    axes.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:+.2f}")
    figure.subplots_adjust(right=0.94)
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)
