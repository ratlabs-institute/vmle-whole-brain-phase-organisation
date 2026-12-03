"""Preprocessing validation metrics at rest and during movie-watching.

Paper figure: preprocessing_validation_summary.pdf (Appendix A).

Reads results/paired_differences.csv, written by analyse_conditions.py, in which each
participant's four runs per condition are averaged. One panel per metric (gamma, V1, V2,
V3); each condition is drawn as a box (median, interquartile range, 5th-95th percentile
whiskers) with a diamond for the mean +/- s.d. across participants.
Saves results/validation_summary_figure.pdf.

Usage
-----
    python figure_summary.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from analysis.paths import publish_figure
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    MEAN_COLOR,
    MOVIE,
    REST,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
    style_box,
)

HERE = Path(__file__).parent

# This figure's 2x2 panels are large relative to the shared default STYLE, so
# its tick labels and legend can run larger without crowding the plot.
LARGE_LABEL_STYLE = {
    **STYLE,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
}

SOURCE = HERE / "results" / "paired_differences.csv"
RESULTS = HERE / "results"

METRICS = [
    ("gamma", r"$\gamma$"),
    ("V1", r"$V_1$"),
    ("V2", r"$V_2$"),
    ("V3", r"$V_3$"),
]
CONDITIONS = ["rest", "movie"]
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}
REST_COLOUR = REST
MOVIE_COLOUR = MOVIE
MEDIAN_COLOUR = "black"
MEAN_COLOUR = MEAN_COLOR


def _box_and_diamond(axis, position: float, values: np.ndarray, colour: str) -> None:
    artists = axis.boxplot(
        [values],
        positions=[position],
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": MEDIAN_COLOUR, "linewidth": 1.1},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
    )
    style_box(artists, colour, alpha=0.72)
    axis.errorbar(
        [position], [values.mean()], yerr=[values.std()],
        fmt="D", markersize=2.5, markerfacecolor=MEAN_COLOUR, markeredgecolor=MEAN_COLOUR,
        ecolor=MEAN_COLOUR, elinewidth=0.7, capsize=1.5, linewidth=0, zorder=5,
    )


def plot_summary(table: pd.DataFrame) -> Path:
    with plt.rc_context(LARGE_LABEL_STYLE):
        figure, axes = plt.subplots(
            2, 2, figsize=figure_size(DOUBLE_COLUMN_MM, 82), constrained_layout=True, sharex=True
        )
        for row, axis_row in enumerate(axes):
            for column, axis in enumerate(axis_row):
                metric, metric_label = METRICS[2 * row + column]
                subset = table[table.metric == metric]
                # V3 is of order 1e-4: it is plotted in those units, stated in the title,
                # rather than with an axis multiplier that would collide with the panel letter.
                scale = 1e4 if metric == "V3" else 1.0
                for position, condition in enumerate(CONDITIONS):
                    values = subset[condition].to_numpy() * scale
                    colour = REST_COLOUR if condition == "rest" else MOVIE_COLOUR
                    _box_and_diamond(axis, position, values, colour)
                axis.set_xlim(-0.6, 1.6)
                if metric == "V1":  # a narrow range: ticks every 0.002, three decimals
                    axis.yaxis.set_major_locator(MultipleLocator(0.002))
                    axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
                title = metric_label + (r" ($\times10^{-4}$)" if metric == "V3" else "")
                axis.set_title(title, loc="center", fontsize=8)
                if row == 1:
                    axis.set_xticks([0, 1], [CONDITION_LABELS[c] for c in CONDITIONS])
        handles = [
            Line2D([0], [0], color=MEDIAN_COLOUR, linewidth=1.1, label="Median"),
            Line2D(
                [0], [0], marker="D", color=MEAN_COLOUR, markersize=3,
                linewidth=0, label="Mean $\\pm$ s.d.",
            ),
        ]
        figure.legend(
            handles=handles, loc="outside upper center", ncol=2, handlelength=1.2, fontsize=8,
        )
        label_panels(list(axes.flat))
        output = RESULTS / "validation_summary_figure.pdf"
        save_figure(figure, output)
        plt.close(figure)
    return output


def main() -> None:
    table = pd.read_csv(SOURCE)
    output = plot_summary(table)
    publish_figure(output, "preprocessing_validation_summary.pdf")


if __name__ == "__main__":
    main()
