"""First-order mode's coupling with the order parameter, globally and per network.

Paper figure: vmle_first_order_networks.pdf (Results, first-order analysis).

The top row gives the first-order mode's combined coupling (combined_coupling.py) with the
global order parameter (ID 0) and with each of the 8 networks' own order parameter, at rest
(left) and during movie-watching (right), as boxes (median, IQR, 5th-95th percentile
whiskers) with a mean +/- s.d. diamond over participants. Networks are coloured by their
k-means (k=2) cluster on the cohort-mean coupling and by their silhouette score; global
keeps a fixed colour. A dashed line marks the chance level.

The bottom row gives each participant's rest-minus-movie difference, coloured as at rest,
with an asterisk where the paired Wilcoxon test is significant after correction
(q < 0.05), as in analyse_conditions.py (results/condition_comparisons/first_order_coupling.csv).
The network key is a one-line footnote at the bottom of the figure.

The data and statistics come from analyse_first_order_coupling.py
(per_subject_condition_means), analyse_first_order_clusters.py (network means and the k=2
clustering) and analyse_second_order_clusters.py (network numbering and cluster colour
maps), imported as modules, so every number matches those scripts.

Usage
-----
    python figure_first_order_networks.py
"""

from __future__ import annotations

import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.networks import NETWORK_NUMBER, NETWORKS_NUMBERED
from analysis.paths import publish_figure
from analysis.viz.style import (
    box_legend_handles,
    stat_box,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    footnote,
    save_figure,
    stacked_colourbars,
)

import analyse_first_order_clusters as c
import analyse_first_order_coupling as s
import analyse_second_order_clusters as d
import combined_coupling as cc

HERE = Path(__file__).parent

RESULTS = HERE / "results" / "first_order_networks"
OUTPUT = "first_order_networks.pdf"
PAPER_NAME = "vmle_first_order_networks.pdf"
HEIGHT_MM = 160

MEASURE = cc.COUPLING
ID_ORDERED_NETWORKS = s.NETWORK_ORDER
CATEGORIES_BY_ID = ["Global"] + [s.NETWORK_FULL_NAME[n] for n in ID_ORDERED_NETWORKS]
TICK_LABELS = ["0"] + [str(NETWORK_NUMBER[n]) for n in ID_ORDERED_NETWORKS]
COMPARISONS = HERE / "results" / "condition_comparisons"
# The difference row spans both columns, so its x axis is about this many times as wide.
DIFFERENCE_STRETCH = 2.18
# The boxes are spread over each panel's width, at the same box width in both rows.
SPACING = (CATEGORY_SPAN := 17.2) / 9
DIFFERENCE_SPACING = CATEGORY_SPAN * DIFFERENCE_STRETCH / 9
SIGNIFICANCE = 0.05


def paired_differences(subset: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Each participant's rest-minus-movie value, one column per category (global and the
    networks' full names)."""
    wide = subset.pivot_table(index=["subject", "category"], columns="condition", values=measure)
    return (wide["rest"] - wide["movie"]).unstack("category").dropna()


def comparison_stats(path: Path, measure: str, mode: int | None = None) -> pd.DataFrame:
    """The paired rest-versus-movie statistics of analyse_conditions.py, indexed by the
    networks' short names (and Global)."""
    table = pd.read_csv(path)
    table = table[table.metric == measure]
    if mode is not None:
        table = table[table["mode"] == mode]
    return table.drop_duplicates("network").set_index("network")


def difference_limits(differences: list[pd.DataFrame]) -> tuple[float, float]:
    """Symmetric limits around 0 holding every box's whiskers, with room for an asterisk."""
    reach = max(max(abs(frame.quantile(0.05).min()), abs(frame.quantile(0.95).max())) for frame in differences)
    return -1.12 * reach, 1.25 * reach


def draw_differences(axis, differences: pd.DataFrame, stats: pd.DataFrame, colours: dict, spacing: float = 1.0) -> None:
    """Boxes of the rest-minus-movie differences of global (position 0) and the networks
    in ID order, a dashed line at 0, and an asterisk above each box whose q < SIGNIFICANCE."""
    axis.axhline(0, color="0.5", linestyle="--", linewidth=0.6, zorder=0)
    for position, short in enumerate(["Global"] + list(ID_ORDERED_NETWORKS)):
        category = "Global" if short == "Global" else s.NETWORK_FULL_NAME[short]
        values = differences[category]
        x = position * spacing
        stat_box(axis, x, values, colours[short])
        if stats.loc[short, "q"] < SIGNIFICANCE:
            axis.text(x, values.quantile(0.95), "*", ha="center", va="bottom", fontsize=7, color="#202020")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_subject = s.per_subject_condition_means()

    # Shared y limits holding every box's whiskers and the chance level.
    low, high = cc.CHANCE_LINE[MEASURE], cc.CHANCE_LINE[MEASURE]
    for condition in s.CONDITIONS:
        grouped = per_subject[per_subject.condition == condition].groupby("category")[MEASURE]
        high = max(high, grouped.quantile(0.95).reindex(CATEGORIES_BY_ID).max())
        low = min(low, grouped.quantile(0.05).reindex(CATEGORIES_BY_ID).min())
    pad = 0.08 * (high - low)
    ylim = (low - pad, high + pad)

    dataset = cc.read_network_coupling(c.SOURCE, 1)
    clusters = {}
    for condition in c.CONDITIONS:
        labels, silhouette, _ = c.cluster_k2(c.network_means(dataset, condition, MEASURE), c.SEED)
        clusters[condition] = (labels, silhouette)

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, HEIGHT_MM), constrained_layout=True)
        figure.set_dpi(plt.rcParams["savefig.dpi"])  # avoid hinting-width drift between draw() and the final save
        # Rows: legend band, the two conditions, the difference row and a thin bottom row.
        gs = figure.add_gridspec(4, 2, height_ratios=[0.08, 1.3, 1.3, 0.02], hspace=0.22, wspace=0.18)

        title_top = figure.add_subplot(gs[0, :])
        title_top.axis("off")
        letters = iter(string.ascii_lowercase)

        for col, condition in enumerate(s.CONDITIONS):
            axis = figure.add_subplot(gs[1, col])
            subset = per_subject[per_subject.condition == condition]
            labels, silhouette = clusters[condition]
            axis.axhline(cc.CHANCE_LINE[MEASURE], color="0.5", linestyle="--", linewidth=0.6, zorder=0)
            stat_box(axis, 0, subset.loc[subset.category == "Global", MEASURE], s.WHOLE_BRAIN_COLOUR)
            for position, network in enumerate(ID_ORDERED_NETWORKS, start=1):
                values = subset.loc[subset.category == s.NETWORK_FULL_NAME[network], MEASURE]
                colour = d.CLUSTER_CMAPS[labels[network]](float(np.clip(silhouette[network], 0, 1)))
                stat_box(axis, position * SPACING, values, colour)
            axis.set_xticks(np.arange(9) * SPACING, TICK_LABELS)
            axis.set_xlim(-SPACING / 2, 8.5 * SPACING)
            axis.set_ylim(*ylim)
            axis.set_title(s.CONDITION_LABELS[condition], fontsize=8, fontweight="bold", pad=11)
            if col == 0:
                axis.set_ylabel(cc.LABELS[MEASURE])
            axis.text(-0.02, 1.08, next(letters), transform=axis.transAxes, fontsize=8, fontweight="bold", ha="right")

        # Rest minus movie, across both columns, coloured as at rest.
        axis = figure.add_subplot(gs[2, :])
        labels, silhouette = clusters["rest"]
        colours = {"Global": s.WHOLE_BRAIN_COLOUR} | {
            n: d.CLUSTER_CMAPS[labels[n]](float(np.clip(silhouette[n], 0, 1))) for n in ID_ORDERED_NETWORKS
        }
        differences = paired_differences(per_subject, MEASURE)
        stats = comparison_stats(COMPARISONS / "first_order_coupling.csv", MEASURE)
        draw_differences(axis, differences, stats, colours, DIFFERENCE_SPACING)
        axis.set_xticks(np.arange(9) * DIFFERENCE_SPACING, TICK_LABELS)
        axis.set_xlim(-DIFFERENCE_SPACING / 2, 8.5 * DIFFERENCE_SPACING)
        axis.set_ylim(*difference_limits([differences]))
        axis.set_title("Rest − movie", fontsize=8, fontweight="bold", pad=11)
        axis.set_xlabel("Network")
        axis.set_ylabel(f"{cc.LABELS[MEASURE]} difference")
        axis.text(-0.02 / DIFFERENCE_STRETCH, 1.08, next(letters), transform=axis.transAxes, fontsize=8, fontweight="bold", ha="right")

        # The median/mean legend sits alone in the top band; the network key is a
        # one-line footnote along the bottom edge.
        legend = figure.legend(
            handles=box_legend_handles(), loc="center", bbox_to_anchor=(0.5, 0.5), ncol=2,
            handlelength=1.2, fontsize=5.5, frameon=False, columnspacing=1.0, handletextpad=0.4,
        )
        figure.canvas.draw()
        title_bbox = title_top.get_window_extent(renderer=figure.canvas.get_renderer())
        title_y_frac = ((title_bbox.y0 + title_bbox.y1) / 2) / (figure.get_size_inches()[1] * figure.dpi)
        legend.set_bbox_to_anchor((0.5, title_y_frac), transform=figure.transFigure)

        # Both bars encode the silhouette of the two clusters, told apart by colour, so
        # one shared label replaces naming each cluster. They are placed once the layout
        # is frozen.
        figure.set_layout_engine(None)
        stacked_colourbars(figure, [d.CLUSTER_CMAPS[0], d.CLUSTER_CMAPS[1]], [axis], "Silhouette score")

        output = RESULTS / OUTPUT
        footnote(figure, ["0: Global"] + [f"{NETWORK_NUMBER[n]}: {s.NETWORK_FULL_NAME[n]}" for n in NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)

    print(f"Saved {publish_figure(output, PAPER_NAME)}")


if __name__ == "__main__":
    main()
