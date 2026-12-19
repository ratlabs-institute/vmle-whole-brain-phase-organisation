"""Second-order modes' coupling with the order parameter, and the network clusters.

Paper figure: vmle_second_order_networks.pdf (Results, second-order analysis).

Top block: each mode's combined coupling (combined_coupling.py) with the global order
parameter (ID 0) and with each of the 8 networks' own order parameter, at rest, during
movie-watching, and as each participant's rest-minus-movie difference, as boxes (median,
IQR, 5th-95th percentile whiskers) with a mean +/- s.d. diamond over participants.
Networks are coloured by the bottom block's 2-D (mode 1, mode 2) k-means cluster and
silhouette score for that condition, so a network has the same colour in its mode-1 and
mode-2 panels; the differences are coloured as at rest, and global keeps a fixed colour.
An asterisk marks a difference whose paired Wilcoxon test is significant after correction
(q < 0.05), as in analyse_conditions.py (results/condition_comparisons/second_order_coupling.csv).

Bottom block: the 8 networks' mean coupling with mode 1 (x) and mode 2 (y) at rest and
during movie-watching, clustered by k-means (k=2), with each cluster's hull and two colour
bars giving the silhouette scale; and each network's mean difference in coupling with mode 1
against that with mode 2, with 95% confidence intervals. Markers that would overlap are
spread apart by the smallest displacement that separates them (spread_markers); the
clustering uses the true values.

Dashed lines mark the chance level, or no difference. The network key is a one-line
footnote at the bottom of the figure.

The data and statistics come from analyse_second_order_coupling.py and
analyse_second_order_clusters.py, imported as modules, so every number and cluster label
matches those scripts.

Usage
-----
    python figure_second_order_networks.py
"""

from __future__ import annotations

import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation

from analysis.networks import NETWORK_NUMBER, NETWORKS_NUMBERED
from analysis.paths import publish_figure
from analysis.viz.style import (
    white_text,
    box_legend_handles,
    stat_box,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    footnote,
    save_figure,
    spread_markers,
    stacked_colourbars,
)

from figure_first_order_networks import comparison_stats, difference_limits, draw_differences, paired_differences
import analyse_second_order_clusters as d
import analyse_second_order_coupling as s
import combined_coupling as cc

HERE = Path(__file__).parent

RESULTS = HERE / "results" / "second_order_networks"
OUTPUT = "second_order_networks.pdf"
PAPER_NAME = "vmle_second_order_networks.pdf"
HEIGHT_MM = 162

MEASURE = cc.COUPLING
ID_ORDERED_NETWORKS = s.NETWORK_ORDER
CATEGORIES_BY_ID = ["Global"] + [s.NETWORK_FULL_NAME[n] for n in ID_ORDERED_NETWORKS]
TICK_LABELS = ["0"] + [str(NETWORK_NUMBER[n]) for n in ID_ORDERED_NETWORKS]
MARKER_AREA = 50  # scatter marker area (pt^2) in the bottom block
HULL_MARGIN = 3.0  # space (pt) between a node's edge and its cluster hull
NODE_FONTSIZE = 5  # network number inside each marker
NODE_CAP_HEIGHT = 0.727  # Inter's digit height as a fraction of the font size
NODE_OUTLINE = white_text()["path_effects"]  # keeps the white numbers legible on the palest markers
COMPARISONS = HERE / "results" / "condition_comparisons" / "second_order_coupling.csv"
CHANCE_LINE = {"color": "0.5", "linestyle": "--", "linewidth": 0.6, "zorder": 0}


def panel_letter(axis, letter: str, y: float) -> None:
    axis.text(-0.02, y, letter, transform=axis.transAxes, fontsize=8, fontweight="bold", ha="right")


def draw_nodes(axis, x, y, labels, silhouette, networks) -> dict:
    """A marker per network, coloured by cluster and silhouette, with its number inside;
    returns each network's (marker, number) so they can be spread apart later."""
    # Baseline-anchored digits shifted down by half their cap height, so each number sits
    # at the visual centre of its marker.
    offset = ScaledTranslation(0, -NODE_CAP_HEIGHT * NODE_FONTSIZE / 2 / 72, axis.figure.dpi_scale_trans)
    markers = {}
    for network in networks:
        colour = d.CLUSTER_CMAPS[labels[network]](float(np.clip(silhouette[network], 0, 1)))
        dot = axis.scatter(x[network], y[network], color=colour, s=MARKER_AREA, zorder=3, edgecolor="black", linewidth=0.4)
        number = axis.text(
            x[network], y[network], f"{NETWORK_NUMBER[network]}", fontsize=NODE_FONTSIZE, fontweight="bold",
            color="white", ha="center", va="baseline", zorder=4, transform=axis.transData + offset,
            path_effects=NODE_OUTLINE,
        )
        markers[network] = (dot, number)
    return markers


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_subject = s.per_subject_condition_means()
    dataset = cc.read_network_coupling(d.SOURCE, 2)
    positions = np.arange(len(CATEGORIES_BY_ID))

    # Shared y limits of the top block, holding every box's whiskers and the chance level.
    low, high = cc.CHANCE_LINE[MEASURE], cc.CHANCE_LINE[MEASURE]
    for mode in s.MODES:
        for condition in s.CONDITIONS:
            subset = per_subject[(per_subject["mode"] == mode) & (per_subject.condition == condition)]
            grouped = subset.groupby("category")[MEASURE]
            high = max(high, grouped.quantile(0.95).reindex(CATEGORIES_BY_ID).max())
            low = min(low, grouped.quantile(0.05).reindex(CATEGORIES_BY_ID).min())
    pad = 0.08 * (high - low)
    ylim = (low - pad, high + pad)

    # Cluster labels and silhouette come from the joint (mode 1, mode 2) clustering of the
    # bottom block, so the same two colours label a network in both top-block rows.
    means, clusters = {}, {}
    for condition in s.CONDITIONS:
        means[condition] = (d.network_means(dataset, condition, 1, MEASURE), d.network_means(dataset, condition, 2, MEASURE))
        clusters[condition] = d.cluster_networks(*means[condition], seed=0)
    rest_labels, rest_silhouette = clusters["rest"]
    rest_colours = {"Global": s.WHOLE_BRAIN_COLOUR} | {
        n: d.CLUSTER_CMAPS[rest_labels[n]](float(np.clip(rest_silhouette[n], 0, 1))) for n in ID_ORDERED_NETWORKS
    }
    differences = {mode: paired_differences(per_subject[per_subject["mode"] == mode], MEASURE) for mode in s.MODES}
    stats = {mode: comparison_stats(COMPARISONS, MEASURE, mode) for mode in s.MODES}

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM - 3.5, HEIGHT_MM), constrained_layout=True)
        figure.set_dpi(plt.rcParams["savefig.dpi"])  # avoid hinting-width drift between draw() and the final save
        # Rows: legend band, two box-plot rows, spacer, the scatter row and a thin bottom row.
        gs = figure.add_gridspec(6, 1, height_ratios=[3, 46, 46, 1.75, 55, 0.5], hspace=0.15)
        title_top = figure.add_subplot(gs[0, 0])
        title_top.axis("off")
        letters = iter(string.ascii_lowercase)

        top_axes = {}
        for row, mode in enumerate(s.MODES, start=1):
            grid = gs[row, 0].subgridspec(1, 3, wspace=0.22)
            for col, condition in enumerate(s.CONDITIONS):
                axis = figure.add_subplot(grid[0, col])
                top_axes[(row, col)] = axis
                subset = per_subject[(per_subject["mode"] == mode) & (per_subject.condition == condition)]
                labels, silhouette = clusters[condition]
                axis.axhline(cc.CHANCE_LINE[MEASURE], **CHANCE_LINE)
                for position, category in zip(positions, CATEGORIES_BY_ID):
                    values = subset.loc[subset.category == category, MEASURE].to_numpy()
                    if category == "Global":
                        colour = s.WHOLE_BRAIN_COLOUR
                    else:
                        network = ID_ORDERED_NETWORKS[position - 1]
                        colour = d.CLUSTER_CMAPS[labels[network]](float(np.clip(silhouette[network], 0, 1)))
                    stat_box(axis, position, values, colour)
                if row == 1:
                    axis.set_title(s.CONDITION_LABELS[condition], fontsize=8, fontweight="bold", pad=11)
                axis.set_ylim(*ylim)
                if col == 0:
                    axis.set_ylabel(cc.LABELS[MEASURE])
            # Rest minus movie, coloured as at rest.
            axis = figure.add_subplot(grid[0, 2])
            top_axes[(row, 2)] = axis
            draw_differences(axis, differences[mode], stats[mode], rest_colours)
            if row == 1:
                axis.set_title("Rest − movie", fontsize=8, fontweight="bold", pad=11)
            axis.set_ylim(*difference_limits(list(differences.values())))
            axis.set_ylabel(f"{cc.LABELS[MEASURE]} difference")
            for col in range(3):
                axis = top_axes[(row, col)]
                axis.set_xlim(-0.6, len(CATEGORIES_BY_ID) - 0.4)
                axis.set_xticks(positions, TICK_LABELS, fontsize=5.5)
                if row == 2:
                    axis.set_xlabel("Network")
                panel_letter(axis, next(letters), 1.08)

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

        # Bottom block: (mode 1, mode 2) at rest and during movie-watching, then the differences.
        bottom_grid = gs[4, 0].subgridspec(1, 3, wspace=0.22)
        xlim, scatter_ylim = d.shared_limits(list(means.values()))
        scatter_panels = []  # (axis, x, y, markers, cluster groups or None)
        for col, condition in enumerate(s.CONDITIONS):
            axis = figure.add_subplot(bottom_grid[0, col])
            mode1, mode2 = means[condition]
            labels, silhouette = clusters[condition]
            axis.axhline(cc.CHANCE_LINE[MEASURE], **CHANCE_LINE)
            axis.axvline(cc.CHANCE_LINE[MEASURE], **CHANCE_LINE)
            markers = draw_nodes(axis, mode1, mode2, labels, silhouette, mode1.index)
            groups = [
                (labels.index[labels == label].tolist(), d.CLUSTER_CMAPS[label](0.75)) for label in sorted(labels.unique())
            ]
            scatter_panels.append((axis, mode1, mode2, markers, groups))
            axis.set_xlim(xlim)
            axis.set_ylim(scatter_ylim)
            axis.set_title(condition.title(), fontsize=8, fontweight="bold", pad=13)
            axis.set_xlabel("mode 1")
            if col == 0:
                axis.set_ylabel("mode 2")
            panel_letter(axis, next(letters), 1.1)

        # Each network's mean rest-minus-movie difference in coupling with mode 1 against
        # that with mode 2, with 95% confidence intervals, coloured as at rest.
        axis = figure.add_subplot(bottom_grid[0, 2])
        network_stats = {mode: stats[mode].loc[list(ID_ORDERED_NETWORKS)] for mode in s.MODES}
        change1, change2 = network_stats[1]["mean_difference"], network_stats[2]["mean_difference"]
        axis.axhline(0, **CHANCE_LINE)
        axis.axvline(0, **CHANCE_LINE)
        axis.errorbar(
            change1, change2,
            xerr=[change1 - network_stats[1]["ci_low"], network_stats[1]["ci_high"] - change1],
            yerr=[change2 - network_stats[2]["ci_low"], network_stats[2]["ci_high"] - change2],
            fmt="none", ecolor="0.55", elinewidth=0.5, capsize=0, zorder=2,
        )
        markers = draw_nodes(axis, change1, change2, rest_labels, rest_silhouette, ID_ORDERED_NETWORKS)
        scatter_panels.append((axis, change1, change2, markers, None))
        low = min(network_stats[1]["ci_low"].min(), network_stats[2]["ci_low"].min())
        high = max(network_stats[1]["ci_high"].max(), network_stats[2]["ci_high"].max())
        pad = 0.1 * (high - low)
        axis.set_xlim(low - pad, high + pad)
        axis.set_ylim(low - pad, high + pad)
        axis.set_title("Rest − movie", fontsize=8, fontweight="bold", pad=13)
        axis.set_xlabel("mode 1")
        panel_letter(axis, next(letters), 1.1)

        # Mode labels to the right of the top block, then the layout is frozen.
        figure.canvas.draw()
        right_x = max(top_axes[(row, 2)].get_position().x1 for row in (1, 2)) + 0.012
        for row, mode in zip((1, 2), s.MODES):
            position = top_axes[(row, 0)].get_position()
            figure.text(right_x, (position.y0 + position.y1) / 2, f"Mode {mode}", rotation=270, ha="left", va="center", fontsize=8, fontweight="bold")
        figure.set_layout_engine(None)
        figure.canvas.draw()

        # Markers are spread, and the cluster hulls drawn around them, only on the final
        # axes: constrained_layout moves the axes while content is added, so measuring
        # distances earlier would use stale sizes. Each hull is rounded on the page by the
        # marker radius plus a margin, so every node lies fully inside it.
        hull_radius = np.sqrt(MARKER_AREA) / 2 + HULL_MARGIN
        for axis, x_values, y_values, markers, groups in scatter_panels:
            networks = list(markers)
            x, y = spread_markers(axis, x_values[networks].to_numpy(), y_values[networks].to_numpy(), MARKER_AREA)
            for network, xi, yi in zip(networks, x, y):
                dot, number = markers[network]
                dot.set_offsets([[xi, yi]])
                number.set_position((xi, yi))
            for members, colour in groups or []:
                centres = np.array([markers[network][0].get_offsets()[0] for network in members])
                d.draw_marker_hull(axis, centres, colour, hull_radius)

        bottom_axes = [panel[0] for panel in scatter_panels]
        position = bottom_axes[0].get_position()
        figure.text(bottom_axes[-1].get_position().x1 + 0.012, (position.y0 + position.y1) / 2, cc.LABELS[MEASURE],
                    rotation=270, ha="left", va="center", fontsize=8, fontweight="bold")
        stacked_colourbars(figure, [d.CLUSTER_CMAPS[0], d.CLUSTER_CMAPS[1]], bottom_axes, "Silhouette score")

        output = RESULTS / OUTPUT
        footnote(figure, ["0: Global"] + [f"{NETWORK_NUMBER[n]}: {s.NETWORK_FULL_NAME[n]}" for n in NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)

    print(f"Saved {publish_figure(output, PAPER_NAME)}")


if __name__ == "__main__":
    main()
