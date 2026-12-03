"""Order parameter summary statistics, whole brain and per network, at rest and during movie-watching.

Paper figure: order_parameter_summary.pdf (Appendix C).

Reads results/whole_brain_per_subject.csv and network_per_subject_low.csv, written by
compute_order_parameter.py (each participant's runs averaged within condition). For mean
radius, radius s.d., mean frequency and frequency s.d., one panel per condition shows the
whole brain (0) and each of the 8 networks (numbered as in analysis.networks) as a box
(median, interquartile range, 5th-95th percentile whiskers) with a diamond for the mean
+/- s.d. across participants. The network key is a footnote at the bottom of the figure.

Writes results/network_summary_figure/summary.csv (mean and s.d. per network and
condition) and network_summary_figure.pdf.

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

from analysis import networks as d
from analysis.paths import publish_figure
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    LIGHT_GREY,
    MEAN_COLOR,
    STYLE,
    figure_size,
    footnote,
    label_panels,
    save_figure,
    style_box,
)

HERE = Path(__file__).parent

WHOLE_BRAIN_SOURCE = HERE / "results" / "whole_brain_per_subject.csv"
NETWORK_SOURCE = HERE / "results" / "network_per_subject_low.csv"
RESULTS = HERE / "results" / "network_summary_figure"

NETWORK_ORDER = [
    "SomMot",
    "SalVentAttn",
    "DorsAttn",
    "Vis",
    "Default",
    "Limbic",
    "Cont",
    "Subcortex",
]
NETWORK_FULL_NAME = {
    "Cont": "Control",
    "Default": "Default Mode",
    "DorsAttn": "Dorsal Attention",
    "Limbic": "Limbic",
    "SalVentAttn": "Salience/Ventral Attention",
    "SomMot": "Somatomotor",
    "Subcortex": "Subcortex",
    "Vis": "Visual",
}
NETWORKS = [NETWORK_FULL_NAME[network] for network in NETWORK_ORDER]
CATEGORIES = ["Global"] + NETWORKS
TICK_LABELS = ["0"] + [str(d.NETWORK_NUMBER[network]) for network in NETWORK_ORDER]
CONDITIONS = ["rest", "movie"]
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}
METRICS = [
    ("mean_radius", r"Mean radius"),
    ("std_radius", r"Radius temporal s.d."),
    ("mean_frequency_mhz", r"Mean frequency (mHz)"),
    ("std_frequency_mhz", r"Frequency temporal s.d. (mHz)"),
]
WHOLE_BRAIN_COLOUR = LIGHT_GREY
MEDIAN_COLOUR = "black"
MEAN_COLOUR = MEAN_COLOR


def per_subject_condition_values() -> pd.DataFrame:
    """One row per (subject, condition, category), category being 'Global'
    or one of the 8 networks."""
    whole_brain = pd.read_csv(WHOLE_BRAIN_SOURCE, dtype={"subject": str})
    whole_brain = whole_brain.assign(category="Global")

    network = pd.read_csv(NETWORK_SOURCE, dtype={"subject": str})
    network = network[network.network.isin(NETWORK_ORDER)].copy()
    network["category"] = network["network"].map(NETWORK_FULL_NAME)

    columns = ["subject", "condition", "category", "mean_radius", "std_radius", "mean_frequency_hz", "std_frequency_hz"]
    combined = pd.concat([whole_brain[columns], network[columns]], ignore_index=True)
    combined["mean_frequency_mhz"] = combined["mean_frequency_hz"] * 1000
    combined["std_frequency_mhz"] = combined["std_frequency_hz"] * 1000
    return combined


def summarise(per_subject: pd.DataFrame) -> pd.DataFrame:
    metric_names = [metric for metric, _ in METRICS]
    summary = per_subject.groupby(["category", "condition"], as_index=False)[metric_names].agg(["mean", "std"])
    summary.columns = ["category", "condition"] + [
        f"{metric}_{statistic}" for metric, statistic in summary.columns[2:]
    ]
    return summary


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


def plot_summary(per_subject: pd.DataFrame) -> Path:
    positions = np.arange(len(CATEGORIES))
    with plt.rc_context(STYLE):
        # Row 0 is reserved blank space for the median/mean legend.
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 164), constrained_layout=True)
        figure.set_dpi(plt.rcParams["savefig.dpi"])  # avoid hinting-width drift between draw() and the final save
        gs = figure.add_gridspec(5, 2, height_ratios=[3, 60, 60, 60, 60], hspace=0.25, wspace=0.18)

        title_top = figure.add_subplot(gs[0, :])
        title_top.axis("off")

        axes = {}
        for row, (metric, metric_label) in enumerate(METRICS):
            for column, condition in enumerate(CONDITIONS):
                axis = figure.add_subplot(gs[row + 1, column])
                axes[(row, column)] = axis
                subset = per_subject[per_subject.condition == condition]
                for position, category in zip(positions, CATEGORIES):
                    values = subset.loc[subset.category == category, metric].to_numpy()
                    _box_and_diamond(axis, position, values, WHOLE_BRAIN_COLOUR)
                if row == 0:
                    axis.set_title(
                        CONDITION_LABELS[condition], loc="center", fontsize=8, fontweight="bold", pad=8,
                    )
                if column == 0:
                    axis.set_ylabel(metric_label)
                axis.set_xticks(positions, TICK_LABELS, fontsize=5.5)
                if row == len(METRICS) - 1:
                    axis.set_xlabel("Network")
                axis.set_xlim(-0.6, len(CATEGORIES) - 0.4)
            shared_low = min(axes[(row, 0)].get_ylim()[0], axes[(row, 1)].get_ylim()[0])
            shared_high = max(axes[(row, 0)].get_ylim()[1], axes[(row, 1)].get_ylim()[1])
            shared_high = shared_low + (shared_high - shared_low) / 0.8
            axes[(row, 0)].set_ylim(shared_low, shared_high)
            axes[(row, 1)].set_ylim(shared_low, shared_high)

        handles = [
            Line2D([0], [0], color=MEDIAN_COLOUR, linewidth=1.1, label="Median"),
            Line2D(
                [0], [0], marker="D", color=MEAN_COLOUR, markersize=2,
                linewidth=0, label="Mean $\\pm$ s.d.",
            ),
        ]

        # The median/mean legend sits alone at the top (row 0 of `gs`); the
        # network key is a one-line footnote along the bottom edge.
        mean_median_legend = figure.legend(
            handles=handles, loc="center", bbox_to_anchor=(0.5, 0.5), ncol=2,
            handlelength=1.2, fontsize=5.5, frameon=False, columnspacing=1.0, handletextpad=0.4,
        )
        figure.canvas.draw()
        title_bbox = title_top.get_window_extent(renderer=figure.canvas.get_renderer())
        title_y_frac = ((title_bbox.y0 + title_bbox.y1) / 2) / (figure.get_size_inches()[1] * figure.dpi)
        mean_median_legend.set_bbox_to_anchor((0.5, title_y_frac), transform=figure.transFigure)

        label_panels([axes[(row, column)] for row in range(len(METRICS)) for column in range(2)], fontsize=8)
        output = RESULTS / "network_summary_figure.pdf"
        footnote(figure, ["0: Global"] + [f"{d.NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)
    return output


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_subject = per_subject_condition_values()

    summary = summarise(per_subject)
    summary.to_csv(RESULTS / "summary.csv", index=False)

    output = plot_summary(per_subject)
    publish_figure(output, "order_parameter_summary.pdf")


if __name__ == "__main__":
    main()
