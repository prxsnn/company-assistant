"""Draw the README charts from the results files. No number is typed in by hand."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": QUIET,
        "xtick.color": QUIET,
        "ytick.color": QUIET,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 14,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)
RESULTS = Path(__file__).parents[1] / "results"


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def bars(axis: plt.Axes, names: list[str], values: list[float], color: str, title: str) -> None:
    names, values = names[::-1], values[::-1]
    axis.barh(names, values, height=0.55, color=color)
    for row, value in enumerate(values):
        axis.text(value + 0.015, row, f"{value:.1%}", va="center", color=INK)
    axis.set(xlim=(0, 1.12), title=title)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", colors=INK, length=0)


def save(figure: plt.Figure, name: str) -> None:
    (RESULTS / "figures").mkdir(exist_ok=True)
    figure.savefig(RESULTS / "figures" / f"{name}.png")
    plt.close(figure)


def search() -> None:
    data = read("search_test")
    labels = {
        "keywords": "Keywords",
        "+ meaning": "+ meaning",
        "+ extra words": "+ extra words from a model",
        "all, small model": "+ second look, model of 2021",
        "all, new small model": "or second look, model of 2026",
    }
    steps = {labels[k]: v["recall@10"] for k, v in data["steps"].items() if k in labels}
    figure, axis = plt.subplots(figsize=(8, 3))
    title = f"Right documents in the top 10, {data['questions']} questions kept aside"
    bars(axis, list(steps), list(steps.values()), BLUE, title)
    save(figure, "search")


def permissions() -> None:
    data = read("leaks")
    ways = {
        "no permissions": "No permissions",
        "filter the best 10": "Choose 10, then filter",
        "filter before choosing": "Filter, then choose 10",
    }
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 2.4), sharey=True)
    leaked = [data[w]["outsiders shown a forbidden document"] for w in ways]
    bars(
        left, list(ways.values()), leaked, ORANGE, "Without access, but shown a forbidden document"
    )
    found = [data[w]["recall@10 for insiders"] for w in ways]
    bars(right, list(ways.values()), found, BLUE, "With access: right documents found")
    figure.subplots_adjust(wspace=0.2)
    save(figure, "permissions")


if __name__ == "__main__":
    search()
    permissions()
