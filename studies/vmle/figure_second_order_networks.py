"""Second-order modes' coupling with the order parameter, and the network clusters.

Paper figure: vmle_second_order_networks.pdf (Results, second-order analysis).

Top block (a-h): each mode's coupling with the global order parameter (ID 0) and with each
of the 8 networks' own order parameter, for radius correlation and phase-locking, at rest
and during movie-watching, as boxes (median, IQR, 5th-95th percentile whiskers) with a
mean +/- s.d. diamond over participants. Networks are coloured by the bottom block's 2-D
(mode 1, mode 2) k-means cluster and silhouette score for that measure and condition, so a
network has the same colour in its mode-1 and mode-2 panels; global keeps a fixed colour.

Bottom block (i-l): the 8 networks' mean coupling with mode 1 (x) and mode 2 (y),
clustered by k-means (k=2), with inset tables of the exact values and silhouette scores
and two colour bars giving the silhouette scale. Markers that would overlap are spread
apart by the smallest displacement that separates them (spread_markers); the tables,
hulls and clustering use the true values.

Dashed lines mark the chance level of each measure. The network key is a one-line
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
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from analysis.paths import publish_figure
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    footnote,
    save_figure,
    spread_markers,
    stacked_colourbars,
    style_box,
)

import analyse_second_order_clusters as d
import analyse_second_order_coupling as s

HERE = Path(__file__).parent

RESULTS = HERE / "results" / "second_order_networks"

ID_ORDERED_NETWORKS = s.NETWORK_ORDER
CATEGORIES_BY_ID = ["Global"] + [s.NETWORK_FULL_NAME[n] for n in ID_ORDERED_NETWORKS]
TICK_LABELS = ["0"] + [str(d.NETWORK_NUMBER[n]) for n in ID_ORDERED_NETWORKS]
MARKER_AREA = 35  # scatter marker area (pt^2) in panels i-l
NODE_FONTSIZE = 5  # network number inside each marker
NODE_CAP_HEIGHT = 0.727  # Inter's digit height as a fraction of the font size
MEASURE_YLABEL = {"radius_correlation_mean": "Radius correlation", "phase_locking_mean": "Phase-locking"}


# Chance level of each coupling measure for unrelated trajectories, as
# stated in the paper (Results, von Mises Laplacian Eigenmaps), drawn as
# dashed lines in every panel.
CHANCE_LEVEL = {"radius_correlation_mean": 0.0, "phase_locking_mean": 0.5}
CHANCE_LINE = {"color": "0.5", "linestyle": "--", "linewidth": 0.6, "zorder": 0}


def box_and_smaller_diamond(axis, position, values, colour) -> None:
    """Median, IQR, 5th-95th whisker box with a small mean +/- s.d. diamond at one x
    position, the box and whiskers in the given colour."""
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


def place_top_table_full_label(axis, cell_text, mode1, mode2, forced_corner=None):
    """Inset table of each network's mode-1 and mode-2 mean +/- s.d. and silhouette
    score, placed in whichever top corner of the axis covers fewest markers (measured
    from the drawn bounding boxes), or in ``forced_corner`` ("left" or "right") if given."""
    figure = axis.figure
    marker_radius_px = np.sqrt(MARKER_AREA) / 2 * figure.dpi / 72
    col_labels = ["#", "Mode 1", "Mode 2", "Silhouette"]
    table_width = 0.6
    table_top = 1.08  # the table reaches into the free band above the axes, giving its rows more room
    table_height = 0.7
    font_size = 4.8
    column_widths = (0.07, 0.33, 0.33, 0.27)
    corners = {"left": 0.02, "right": 0.98 - table_width}
    # Thin empty rows below the header and after the last row keep the body
    # text clear of the rules.
    blank = [""] * len(col_labels)
    cell_text = [blank] + cell_text + [blank]
    last_row = len(cell_text)

    def styled(table) -> None:
        d.style_table(table, last_row)
        for (row, _), cell in table.get_celld().items():
            if row == 0:
                cell.set_height(cell.get_height() * 1.2)
            elif row in (1, last_row):
                cell.set_height(cell.get_height() * 0.45)
        table.set_fontsize(font_size)

    if forced_corner is not None:
        corner_x = corners[forced_corner]
    else:
        scored_corners = []
        for label, candidate_x in corners.items():
            bbox = [candidate_x, table_top - table_height, table_width, table_height]
            candidate = axis.table(
                cellText=cell_text, colLabels=col_labels, colWidths=column_widths,
                bbox=bbox, cellLoc="center", zorder=2,
            )
            styled(candidate)
            figure.canvas.draw()
            window = candidate.get_window_extent(renderer=figure.canvas.get_renderer())
            padded = window.expanded(
                1 + 2 * marker_radius_px / window.width, 1 + 2 * marker_radius_px / window.height
            )
            overlaps = sum(
                padded.contains(*axis.transData.transform((x, y))) for x, y in zip(mode1, mode2)
            )
            candidate.remove()
            scored_corners.append((overlaps, label))
        _, best_label = min(scored_corners, key=lambda scored: scored[0])
        corner_x = corners[best_label]

    bbox = [corner_x, table_top - table_height, table_width, table_height]
    final_table = axis.table(
        cellText=cell_text, colLabels=col_labels, colWidths=column_widths,
        bbox=bbox, cellLoc="center", zorder=2,
    )
    styled(final_table)
    return final_table


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_subject = s.per_subject_condition_means()
    dataset = pd.read_csv(d.SOURCE)
    positions = np.arange(len(CATEGORIES_BY_ID))
    col_specs = [(measure, condition) for measure, _ in s.MEASURES for condition in s.CONDITIONS]

    box_data = {}
    for mode in s.MODES:
        for measure, _ in s.MEASURES:
            for condition in s.CONDITIONS:
                subset = per_subject[(per_subject["mode"] == mode) & (per_subject.condition == condition)]
                box_data[(mode, measure, condition)] = subset

    measure_ylim = {}
    for measure, _ in s.MEASURES:
        all_low, all_high = np.inf, -np.inf
        for mode in s.MODES:
            for condition in s.CONDITIONS:
                subset = box_data[(mode, measure, condition)]
                top95 = subset.groupby("category")[measure].quantile(0.95).reindex(CATEGORIES_BY_ID)
                bottom5 = subset.groupby("category")[measure].quantile(0.05).reindex(CATEGORIES_BY_ID)
                all_high = max(all_high, top95.max())
                all_low = min(all_low, bottom5.min())
        all_low = min(all_low, CHANCE_LEVEL[measure])
        all_high = max(all_high, CHANCE_LEVEL[measure])
        pad = 0.08 * (all_high - all_low)
        measure_ylim[measure] = (all_low - pad, all_high + pad)

    # Cluster labels/silhouette are computed jointly from mode 1 and mode 2
    # (the bottom block's own 2-D clustering), so the same two colours
    # label a network in both its mode-1 and mode-2 top-block panel.
    cluster_label_data = {}
    for measure, _ in s.MEASURES:
        for condition in s.CONDITIONS:
            mode1 = d.network_means(dataset, condition, 1, measure)
            mode2 = d.network_means(dataset, condition, 2, measure)
            labels, silhouette = d.cluster_networks(mode1, mode2, seed=0)
            cluster_label_data[(measure, condition)] = (labels, silhouette)

    with plt.rc_context(STYLE):
        # Rows: legend band, two box-plot rows, spacer, two scatter rows and a
        # thin bottom row left empty.
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM - 3.5, 160), constrained_layout=True)
        figure.set_dpi(plt.rcParams["savefig.dpi"])  # avoid hinting-width drift between draw() and the final save
        gs = figure.add_gridspec(
            7, 4,
            height_ratios=[3, 46, 46, 1.75, 55, 55, 0.5],
            hspace=0.15, wspace=0.22,
        )

        title_top = figure.add_subplot(gs[0, :])
        title_top.axis("off")

        letters = iter(string.ascii_lowercase)
        top_axes = {}

        for row, mode in enumerate(s.MODES, start=1):
            for col, (measure, condition) in enumerate(col_specs):
                axis = figure.add_subplot(gs[row, col])
                top_axes[(row, col)] = axis
                subset = box_data[(mode, measure, condition)]
                labels, silhouette = cluster_label_data[(measure, condition)]
                axis.axhline(CHANCE_LEVEL[measure], **CHANCE_LINE)
                for position, category in zip(positions, CATEGORIES_BY_ID):
                    values = subset.loc[subset.category == category, measure].to_numpy()
                    if category == "Global":
                        colour = s.WHOLE_BRAIN_COLOUR
                    else:
                        network = ID_ORDERED_NETWORKS[position - 1]
                        confidence = float(np.clip(silhouette[network], 0, 1))
                        colour = d.CLUSTER_CMAPS[labels[network]](confidence)
                    box_and_smaller_diamond(axis, position, values, colour)
                if row == 1:
                    axis.set_title(s.CONDITION_LABELS[condition], fontsize=8, fontweight="bold", pad=11)
                axis.set_xlim(-0.6, len(CATEGORIES_BY_ID) - 0.4)
                axis.set_ylim(*measure_ylim[measure])
                axis.set_xticks(positions, TICK_LABELS, fontsize=5.5)
                if row == 2:
                    axis.set_xlabel("Network")
                if col in (0, 2):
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

        bottom_axes = {}
        pending_tables = []
        for row_offset, measure in enumerate(d.MEASURES):
            grid_row = 4 + row_offset
            per_condition = {
                condition: (
                    d.network_means(dataset, condition, 1, measure),
                    d.network_means(dataset, condition, 2, measure),
                    d.network_stds(dataset, condition, 1, measure),
                    d.network_stds(dataset, condition, 2, measure),
                )
                for condition in d.CONDITIONS
            }
            xlim, ylim = d.shared_limits([(m1, m2) for m1, m2, _, _ in per_condition.values()])
            # Extra headroom above the data for the inset table, so it does
            # not cover markers. This pads only the top.
            ylim = (ylim[0], ylim[1] + 0.55 * (ylim[1] - ylim[0]))
            for col_offset, condition in enumerate(d.CONDITIONS):
                col_start = col_offset * 2
                axis = figure.add_subplot(gs[grid_row, col_start:col_start + 2])
                bottom_axes[(row_offset, col_offset)] = axis
                mode1, mode2, std1, std2 = per_condition[condition]
                labels, silhouette = cluster_label_data[(measure, condition)]
                data_span = max(mode1.max() - mode1.min(), mode2.max() - mode2.min())
                round_radius = 0.09 * data_span
                for cluster_label in sorted(labels.unique()):
                    members = labels.index[labels == cluster_label].tolist()
                    d.draw_cluster_hull(axis, mode1, mode2, members, d.CLUSTER_CMAPS[cluster_label](0.75), round_radius)
                axis.axhline(CHANCE_LEVEL[measure], **CHANCE_LINE)
                axis.axvline(CHANCE_LEVEL[measure], **CHANCE_LINE)
                markers = {}
                # Baseline-anchored digits shifted down by half their cap height,
                # so each number sits at the visual centre of its marker.
                node_offset = ScaledTranslation(0, -NODE_CAP_HEIGHT * NODE_FONTSIZE / 2 / 72, figure.dpi_scale_trans)
                for network in mode1.index:
                    confidence = float(np.clip(silhouette[network], 0, 1))
                    x, y = mode1.loc[network], mode2.loc[network]
                    dot = axis.scatter(x, y, color=d.CLUSTER_CMAPS[labels[network]](confidence), s=MARKER_AREA, zorder=3, edgecolor="black", linewidth=0.4)
                    number = axis.text(
                        x, y, f"{d.NETWORK_NUMBER[network]}", fontsize=NODE_FONTSIZE, fontweight="bold",
                        color="black", ha="center", va="baseline", zorder=4, transform=axis.transData + node_offset,
                    )
                    markers[network] = (dot, number)
                axis.set_xlim(xlim)
                axis.set_ylim(ylim)
                if row_offset == 0:
                    axis.set_title(condition.title(), fontsize=8, fontweight="bold", pad=13)
                # x-axis label on the bottom row only, y-axis label on the left column only
                if row_offset == len(d.MEASURES) - 1:
                    axis.set_xlabel("mode 1")
                if col_offset == 0:
                    axis.set_ylabel("mode 2")
                axis.text(-0.02, 1.1, next(letters), transform=axis.transAxes, fontsize=8, fontweight="bold", ha="right")
                cell_text = d.build_cell_text(mode1, mode2, std1, std2, silhouette)
                forced_corner = "right" if (row_offset == 0 and col_offset == 1) else None
                pending_tables.append((axis, cell_text, mode1, mode2, markers, forced_corner))

        # Markers are spread and inset tables placed only once every panel
        # exists: constrained_layout keeps moving axes while content is
        # added, so measuring distances earlier would use stale sizes.
        figure.canvas.draw()
        for axis, cell_text, mode1, mode2, markers, forced_corner in pending_tables:
            networks = list(markers)
            x, y = spread_markers(axis, mode1[networks].to_numpy(), mode2[networks].to_numpy(), MARKER_AREA)
            for network, xi, yi in zip(networks, x, y):
                dot, number = markers[network]
                dot.set_offsets([[xi, yi]])
                number.set_position((xi, yi))
            # The corner check uses the drawn (spread) positions.
            place_top_table_full_label(
                axis, cell_text, pd.Series(x, index=networks), pd.Series(y, index=networks), forced_corner,
            )

        # Mode labels to the right of the top block. The layout is then frozen
        # so the colour bars (one per cluster, sharing one silhouette label)
        # can be placed below panels k and l by stacked_colourbars.
        figure.canvas.draw()
        right_x = max(top_axes[(row, 3)].get_position().x1 for row in (1, 2)) + 0.012
        for row, mode in zip((1, 2), s.MODES):
            top_y = top_axes[(row, 0)].get_position().y1
            bottom_y = top_axes[(row, 0)].get_position().y0
            figure.text(right_x, (top_y + bottom_y) / 2, f"Mode {mode}", rotation=270, ha="left", va="center", fontsize=8, fontweight="bold")

        figure.set_layout_engine(None)
        figure.canvas.draw()

        # Placing the tables let the layout move the axes once more, so the
        # markers are spread again on the final (now frozen) axes.
        for axis, _, mode1, mode2, markers, _ in pending_tables:
            networks = list(markers)
            x, y = spread_markers(axis, mode1[networks].to_numpy(), mode2[networks].to_numpy(), MARKER_AREA)
            for network, xi, yi in zip(networks, x, y):
                dot, number = markers[network]
                dot.set_offsets([[xi, yi]])
                number.set_position((xi, yi))

        right_x2 = max(bottom_axes[(r, 1)].get_position().x1 for r in (0, 1)) + 0.012
        for row_offset, measure in enumerate(d.MEASURES):
            top_y = bottom_axes[(row_offset, 0)].get_position().y1
            bottom_y = bottom_axes[(row_offset, 0)].get_position().y0
            figure.text(right_x2, (top_y + bottom_y) / 2, MEASURE_YLABEL[measure], rotation=270, ha="left", va="center", fontsize=8, fontweight="bold")

        stacked_colourbars(
            figure, [d.CLUSTER_CMAPS[0], d.CLUSTER_CMAPS[1]], [bottom_axes[(1, 0)], bottom_axes[(1, 1)]],
            "Silhouette score",
        )

        output = RESULTS / "second_order_networks.pdf"
        footnote(figure, ["0: Global"] + [f"{d.NETWORK_NUMBER[n]}: {s.NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)

    destination = publish_figure(output, "vmle_second_order_networks.pdf")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
