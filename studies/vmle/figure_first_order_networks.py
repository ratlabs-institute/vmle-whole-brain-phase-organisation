"""First-order mode's coupling with the order parameter, globally and per network.

Paper figure: vmle_first_order_networks.pdf (Results, first-order analysis).

Each of the 4 panels gives the first-order mode's coupling with the global order parameter
(ID 0) and with each of the 8 networks' own order parameter, for radius correlation (a, b)
and phase-locking (c, d), at rest (a, c) and during movie-watching (b, d), as boxes
(median, IQR, 5th-95th percentile whiskers) with a mean +/- s.d. diamond over
participants. Networks are coloured by their k-means (k=2) cluster on the cohort-mean
coupling and by their silhouette score; global keeps a fixed colour. An inset table gives
each network's mean +/- s.d. and silhouette score, and a dashed line marks the chance level.
The network key is a one-line footnote at the bottom of the figure.

The data and statistics come from analyse_first_order_coupling.py
(per_subject_condition_means), analyse_first_order_clusters.py (network means, s.d. and
the k=2 clustering) and analyse_second_order_clusters.py (network numbering, cluster colour
maps, table style), imported as modules, so every number matches those scripts.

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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from analysis.paths import publish_figure
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    footnote,
    save_figure,
    stacked_colourbars,
    style_box,
)

import analyse_first_order_clusters as c
import analyse_first_order_coupling as s
import analyse_second_order_clusters as d

HERE = Path(__file__).parent

RESULTS = HERE / "results" / "first_order_networks"

ID_ORDERED_NETWORKS = s.NETWORK_ORDER
CATEGORIES_BY_ID = ["Global"] + [s.NETWORK_FULL_NAME[n] for n in ID_ORDERED_NETWORKS]
TICK_LABELS = ["0"] + [str(d.NETWORK_NUMBER[n]) for n in ID_ORDERED_NETWORKS]
MEASURE_YLABEL = {"radius_correlation_mean": "Radius correlation", "phase_locking_mean": "Phase-locking"}
MEASURES = [m for m, _ in s.MEASURES]
# Chance level of each coupling measure for unrelated trajectories, as
# stated in the paper (Results, von Mises Laplacian Eigenmaps), drawn as a dashed line per panel.
CHANCE_LEVEL = {"radius_correlation_mean": 0.0, "phase_locking_mean": 0.5}
GLOBAL_POSITION = 0
# A blank margin to the right of network 8, wide enough for
# place_network_table()'s table and never touched by a box, whisker, or
# diamond -- the x-axis itself never plots anything out there.
CATEGORY_XLIM = (-0.6, 16.6)


def box_and_diamond(axis, position, values, colour) -> None:
    """Median, IQR, 5th-95th whisker box with a mean +/- s.d. diamond at one x
    position. The box and whiskers take the given colour (cluster colour for a network,
    a fixed colour for global); the diamond keeps a fixed colour throughout."""
    artists = axis.boxplot(
        [values], positions=[position], widths=0.6, patch_artist=True, showfliers=False,
        whis=(5, 95), medianprops={"color": s.MEDIAN_COLOUR, "linewidth": 1.1},
        whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7},
    )
    style_box(artists, colour, alpha=0.72)
    axis.errorbar(
        [position], [values.mean()], yerr=[values.std()],
        fmt="D", markersize=1.6, markerfacecolor=s.MEAN_COLOUR, markeredgecolor=s.MEAN_COLOUR,
        ecolor=s.MEAN_COLOUR, elinewidth=0.7, capsize=1.5, linewidth=0, zorder=5,
    )


def place_network_table(axis, cell_text: list[list[str]]) -> None:
    """Inset table giving global's and each network's ID, mean +/- s.d. and
    silhouette score, styled like the second-order network tables. It sits in the
    blank margin that CATEGORY_XLIM reserves to the right of network 8, so it never
    covers a box or whisker."""
    col_labels = ["#", "Mean ± s.d.", "Silhouette"]
    table_width, table_height = 0.44, 0.60
    column_widths = (0.12, 0.50, 0.38)
    bbox = [0.995 - table_width, 0.995 - table_height, table_width, table_height]
    # Cells with only some edges visible are drawn as open paths, which do not
    # fill, so a white rectangle behind the table provides the opaque background.
    backing = Rectangle(
        (bbox[0], bbox[1]), bbox[2], bbox[3], transform=axis.transAxes,
        facecolor="white", edgecolor="none", zorder=9,
    )
    axis.add_patch(backing)
    table = axis.table(
        cellText=cell_text, colLabels=col_labels, colWidths=column_widths,
        bbox=bbox, cellLoc="center",
    )
    d.style_table(table, len(cell_text))
    table.set_fontsize(5.5)
    table.set_zorder(10)
    for cell in table.get_celld().values():
        cell.set_zorder(10)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    per_subject = s.per_subject_condition_means()

    box_data = {}
    for measure in MEASURES:
        for condition in s.CONDITIONS:
            subset = per_subject[per_subject.condition == condition]
            box_data[(measure, condition)] = subset

    measure_ylim = {}
    for measure in MEASURES:
        all_low, all_high = np.inf, -np.inf
        for condition in s.CONDITIONS:
            subset = box_data[(measure, condition)]
            top95 = subset.groupby("category")[measure].quantile(0.95).reindex(CATEGORIES_BY_ID)
            bottom5 = subset.groupby("category")[measure].quantile(0.05).reindex(CATEGORIES_BY_ID)
            all_high = max(all_high, top95.max())
            all_low = min(all_low, bottom5.min())
        all_low = min(all_low, CHANCE_LEVEL[measure])
        all_high = max(all_high, CHANCE_LEVEL[measure])
        pad = 0.08 * (all_high - all_low)
        measure_ylim[measure] = (all_low - pad, all_high + pad)

    dataset = pd.read_csv(c.SOURCE)
    cluster_data = {}
    for measure in MEASURES:
        for condition in c.CONDITIONS:
            means = c.network_means(dataset, condition, measure)
            stds = c.network_stds(dataset, condition, measure)
            labels, silhouette, _ = c.cluster_k2(means, c.SEED)
            cluster_data[(measure, condition)] = (means, stds, labels, silhouette)

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 159), constrained_layout=True)
        figure.set_dpi(plt.rcParams["savefig.dpi"])  # avoid hinting-width drift between draw() and the final save
        gs = figure.add_gridspec(
            4, 2,
            height_ratios=[0.08, 1.3, 1.3, 0.02],
            hspace=0.22, wspace=0.18,
        )

        title_top = figure.add_subplot(gs[0, :])
        title_top.axis("off")

        letters = iter(string.ascii_lowercase)
        axes = {}

        for row_offset, measure in enumerate(MEASURES):
            grid_row = 1 + row_offset
            for col, condition in enumerate(s.CONDITIONS):
                axis = figure.add_subplot(gs[grid_row, col])
                axes[(row_offset, col)] = axis
                subset = box_data[(measure, condition)]
                _, _, labels, silhouette = cluster_data[(measure, condition)]

                axis.axhline(CHANCE_LEVEL[measure], color="0.5", linestyle="--", linewidth=0.6, zorder=0)
                global_values = subset.loc[subset.category == "Global", measure]
                box_and_diamond(axis, GLOBAL_POSITION, global_values, s.WHOLE_BRAIN_COLOUR)

                network_stats = {}
                for position, network in enumerate(ID_ORDERED_NETWORKS, start=1):
                    category = s.NETWORK_FULL_NAME[network]
                    values = subset.loc[subset.category == category, measure]
                    confidence = float(np.clip(silhouette[network], 0, 1))
                    colour = d.CLUSTER_CMAPS[labels[network]](confidence)
                    box_and_diamond(axis, position, values, colour)
                    network_stats[network] = (values.mean(), values.std())

                cell_text = [["0", f"{global_values.mean():.2f}±{global_values.std():.2f}", "--"]] + [
                    [
                        str(d.NETWORK_NUMBER[n]),
                        f"{network_stats[n][0]:.2f}±{network_stats[n][1]:.2f}",
                        f"{silhouette[n]:.2f}",
                    ]
                    for n in d.NETWORKS_NUMBERED
                ]
                place_network_table(axis, cell_text)
                axis.set_xticks(range(0, 9), TICK_LABELS)
                axis.set_xlim(*CATEGORY_XLIM)
                axis.set_ylim(*measure_ylim[measure])
                if row_offset == 0:
                    axis.set_title(s.CONDITION_LABELS[condition], fontsize=8, fontweight="bold", pad=11)
                if row_offset == len(MEASURES) - 1:
                    axis.set_xlabel("Network")
                if col == 0:
                    axis.set_ylabel(MEASURE_YLABEL[measure])
                axis.text(-0.02, 1.08, next(letters), transform=axis.transAxes, fontsize=8, fontweight="bold", ha="right")

        handles = [
            Line2D([0], [0], color=s.MEDIAN_COLOUR, linewidth=1.1, label="Median"),
            Line2D([0], [0], marker="D", color=s.MEAN_COLOUR, markersize=2, linewidth=0, label="Mean $\\pm$ s.d."),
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

        # Both bars encode the same quantity (silhouette) for the two
        # clusters; which is which is shown by colour, so one shared label
        # (on the bottom bar) replaces naming each cluster. They are placed
        # once the layout is frozen, as in figure_second_order_networks.py.
        figure.set_layout_engine(None)
        stacked_colourbars(
            figure, [d.CLUSTER_CMAPS[0], d.CLUSTER_CMAPS[1]], [axes[(1, 0)], axes[(1, 1)]], "Silhouette score",
        )

        output = RESULTS / "first_order_networks.pdf"
        footnote(figure, ["0: Global"] + [f"{d.NETWORK_NUMBER[n]}: {s.NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)

    destination = publish_figure(output, "vmle_first_order_networks.pdf")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
