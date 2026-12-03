"""Second-order vMLE trajectories of one representative participant, both modes, all runs.

Paper figure: vmle_second_order_example.pdf (Appendix D, second-order analysis).

Reads trajectories.npz, coordinate_metrics.csv and selections.csv from
results/second_order_example/, written by compute_second_order_example.py.

Usage
-----
    python figure_second_order_example.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as CurvePath
from matplotlib.transforms import Bbox

from analysis.paths import REPO, publish_figure
from analysis.viz.disk import draw_trajectory
from analysis.viz.style import (
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
)

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "second_order_example"


RUNS = ["R1", "R2", "R3", "R4", "M1", "M2", "M3", "M4"]
RUN_INDICES = [1, 2, 3, 4]
MODES = [1, 2]
CONDITIONS = ["rest", "movie"]
CONDITION_PREFIX = {"rest": "R", "movie": "M"}
CONDITION_TITLE = {"rest": "Rest", "movie": "Movie"}
# One continuous lettering across both mode blocks (16 panels each); past
# "z" it continues "aa", "bb", ...
PANEL_LETTERS = [chr(code) for code in range(ord("a"), ord("z") + 1)] + [
    chr(code) * 2 for code in range(ord("a"), ord("z") + 1)
]
PANELS_PER_MODE = 16
CONDITION_COLOURS = CONDITION_COLORS


def _wrapped_for_plotting(
    time: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    jumps = np.where(np.abs(np.diff(phase)) > np.pi)[0] + 1
    return np.insert(time.astype(float), jumps, np.nan), np.insert(phase, jumps, np.nan)


def _metric_row(metrics: pd.DataFrame, run: str, mode: int) -> pd.Series:
    return metrics[(metrics.run == run) & (metrics["mode"] == mode)].iloc[0]


def _annotate_mode(panel: plt.Axes, row: pd.Series, kappa: float, mode: int) -> None:
    panel.text(
        0.5,
        -0.12,
        (
            rf"$\kappa={kappa:.2f}$" + "\n"
            rf"$r_{mode}={row.mean_radius:.2f}\pm{row.std_radius:.2f}$" + "\n"
            rf"$f_{mode}={1000 * row.mean_frequency_hz:.0f}\pm"
            rf"{1000 * row.std_frequency_hz:.0f}$ mHz" + "\n"
            rf"$d_{mode}={row.direction_fraction:.2f}$"
        ),
        transform=panel.transAxes,
        ha="center",
        va="top",
        fontsize=5,
        linespacing=1.0,
    )


def plot_trajectories() -> Path:
    """Two mode blocks (rows 1-4 mode 1, rows 5-8 mode 2), each laid out like the
    first-order example figure: four columns, one per run index, a rest disk and a movie
    disk, each annotated with its selected kappa and summary statistics, then that
    index's rest and movie radius and phase traces overlaid. Run index is given once as
    a column header, condition as a row label left of each mode's disk rows, and mode as
    a label with a brace left of each block. Panel letters run on continuously through
    both blocks (a-z, then aa-ff)."""
    metrics = pd.read_csv(RESULTS / "coordinate_metrics.csv")
    selections = pd.read_csv(RESULTS / "selections.csv").set_index("run")
    archive = np.load(RESULTS / "trajectories.npz")
    trajectories = {key: archive[key] for key in archive.files}
    n_columns = len(RUN_INDICES)
    rows_per_mode = 4
    display_radius = {
        mode: 1.04 * max(np.abs(trajectories[f"{run}_mode{mode}"]).max() for run in RUNS)
        for mode in MODES
    }

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 195), constrained_layout=True)
        # Disk rows only need to hold the disk (see DISK_SCALE below) and its
        # annotation. An empty spacer row (ratio MODE_GAP) separates the two
        # mode blocks.
        MODE_GAP = 0.8
        block_ratios = [1.45, 1.45, 1.0, 1.0]
        height_ratios = block_ratios + [MODE_GAP] + block_ratios
        grid = figure.add_gridspec(
            len(height_ratios), n_columns, height_ratios=height_ratios, hspace=0.3, wspace=0.18,
        )

        disk_axes = {mode: {condition: [] for condition in CONDITIONS} for mode in MODES}
        radius_axes = {mode: [] for mode in MODES}
        phase_axes = {mode: [] for mode in MODES}
        points_by_mode = {}

        for mode_index, mode in enumerate(MODES):
            base_row = mode_index * (rows_per_mode + 1)
            points = None
            for row, condition in enumerate(CONDITIONS):
                for col, index in enumerate(RUN_INDICES):
                    run = f"{CONDITION_PREFIX[condition]}{index}"
                    panel = figure.add_subplot(grid[base_row + row, col])
                    trajectory = trajectories[f"{run}_mode{mode}"]
                    points = draw_trajectory(panel, trajectory, radius=display_radius[mode], point_size=0.2)
                    _annotate_mode(
                        panel, _metric_row(metrics, run, mode),
                        float(selections.loc[run, "selected_kappa"]), mode,
                    )
                    disk_axes[mode][condition].append(panel)
            points_by_mode[mode] = points

            radius_axes[mode] = [figure.add_subplot(grid[base_row + 2, col]) for col in range(n_columns)]
            phase_axes[mode] = [
                figure.add_subplot(grid[base_row + 3, col], sharex=radius_axes[mode][col])
                for col in range(n_columns)
            ]

            for col, index in enumerate(RUN_INDICES):
                radius_axis, phase_axis = radius_axes[mode][col], phase_axes[mode][col]
                for condition in CONDITIONS:
                    run = f"{CONDITION_PREFIX[condition]}{index}"
                    trajectory = trajectories[f"{run}_mode{mode}"]
                    time = np.arange(trajectory.size)
                    colour = CONDITION_COLOURS[condition]
                    radius_axis.plot(
                        time, np.abs(trajectory), color=colour, linewidth=0.6, label=CONDITION_TITLE[condition],
                    )
                    phase_time, phase = _wrapped_for_plotting(time, np.angle(trajectory))
                    phase_axis.plot(
                        phase_time, phase, color=colour, linewidth=0.6, label=CONDITION_TITLE[condition],
                    )

                radius_axis.set_ylim(0, display_radius[mode])
                plt.setp(radius_axis.get_xticklabels(), visible=False)

                phase_axis.set_ylim(-np.pi, np.pi)
                phase_axis.set_yticks([-np.pi, 0, np.pi])
                if mode_index == len(MODES) - 1:
                    phase_axis.set_xlabel("Time (TR)")
                else:
                    plt.setp(phase_axis.get_xticklabels(), visible=False)

                if col == 0:
                    radius_axis.set_ylabel(rf"$r_{mode}(t)$")
                    phase_axis.set_ylabel(rf"$\theta_{mode}(t)$ (rad)")
                    phase_axis.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
                else:
                    plt.setp(radius_axis.get_yticklabels(), visible=False)
                    plt.setp(phase_axis.get_yticklabels(), visible=False)

            figure.align_ylabels([radius_axes[mode][0], phase_axes[mode][0]])
            # Disk letters are placed later, once the disks are centred.
            first = mode_index * PANELS_PER_MODE + 8
            for letter, panel in zip(PANEL_LETTERS[first:first + 8], radius_axes[mode] + phase_axes[mode]):
                panel.text(
                    -0.02, 1.02, letter, transform=panel.transAxes,
                    fontsize=8, fontweight="bold", ha="right", va="bottom",
                )

        for mode in MODES:
            mode_disk_axes = disk_axes[mode]["rest"] + disk_axes[mode]["movie"]
            colourbar = figure.colorbar(
                points_by_mode[mode], ax=mode_disk_axes, shrink=0.9, pad=0.02, aspect=40, location="right",
            )
            colourbar.set_label("Time (TR)", rotation=270, labelpad=8)

        legend_handles = [
            Line2D([0], [0], color=CONDITION_COLOURS[condition], linewidth=1.2, label=CONDITION_TITLE[condition])
            for condition in CONDITIONS
        ]
        figure.legend(handles=legend_handles, loc="outside upper center", ncol=2, handlelength=1.2)

        # Reserve a left margin for the row and mode labels, a right margin
        # for the colour bars and a top margin for the Run N column headers;
        # the labels are added below as plain text, which constrained_layout
        # does not make room for.
        figure.get_layout_engine().set(rect=(0.08, 0, 0.865, 0.94))
        figure.canvas.draw()

        # Give each disk an exactly square physical box, DISK_SCALE times its
        # column's radius/phase width and centred in the column. A disk keeps
        # an equal aspect, so its size follows its box width, not its row height.
        DISK_SCALE = 0.95
        figure.set_layout_engine(None)
        figure_width_in, figure_height_in = figure.get_size_inches()
        for mode in MODES:
            for col in range(n_columns):
                reference = radius_axes[mode][col].get_position()
                width = reference.width * DISK_SCALE
                physical_width = width * figure_width_in
                height = physical_width / figure_height_in
                x0 = reference.x0 + (reference.width - width) / 2
                for condition in CONDITIONS:
                    axis = disk_axes[mode][condition][col]
                    position = axis.get_position()
                    centre_y = (position.y0 + position.y1) / 2
                    axis.set_position([x0, centre_y - height / 2, width, height])
        figure.canvas.draw()

        # Disk letters are placed at the column's left edge, in line with the
        # radius/phase letters below, rather than at the narrower, centred disk.
        for mode_index, mode in enumerate(MODES):
            first = mode_index * PANELS_PER_MODE
            letters = iter(PANEL_LETTERS[first:first + 8])
            for condition in CONDITIONS:
                for col in range(n_columns):
                    axis = disk_axes[mode][condition][col]
                    position = axis.get_position()
                    column = radius_axes[mode][col].get_position()
                    x_fig = column.x0 - 0.02 * column.width
                    y_fig = position.y1 + 0.02 * position.height
                    figure.text(
                        x_fig, y_fig, next(letters),
                        transform=figure.transFigure,
                        fontsize=8, fontweight="bold", ha="right", va="bottom",
                    )

        # Run N headers, centred over the disks (and so over their columns).
        for col, index in enumerate(RUN_INDICES):
            top_bbox = disk_axes[MODES[0]]["rest"][col].get_position()
            centre_x = (top_bbox.x0 + top_bbox.x1) / 2
            figure.text(
                centre_x, top_bbox.y1 + 0.012, f"Run {index}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

        # Rest/Movie row labels for the disk rows, aligned to the actual leftmost extent
        # of the Radius/Phase y-axis labels below (not just the axis edge),
        # so both sets of rotated text share one left edge.
        renderer = figure.canvas.get_renderer()
        fig_width_px = figure.get_size_inches()[0] * figure.dpi
        label_left_px = min(
            axis.yaxis.label.get_window_extent(renderer=renderer).x0
            for mode in MODES
            for axis in (radius_axes[mode][0], phase_axes[mode][0])
        )
        left_x = label_left_px / fig_width_px
        # Each rotated label is placed provisionally, then measured and shifted
        # so its rendered left edge matches the radius/phase labels'.
        row_labels = []
        for mode in MODES:
            for condition in CONDITIONS:
                bbox = disk_axes[mode][condition][0].get_position()
                centre_y = (bbox.y0 + bbox.y1) / 2
                row_labels.append(
                    figure.text(
                        left_x, centre_y, CONDITION_TITLE[condition],
                        ha="center", va="center", fontsize=8, fontweight="bold", rotation=90,
                    )
                )
        figure.canvas.draw()
        for text in row_labels:
            extent = text.get_window_extent(renderer=renderer)
            shift = label_left_px - extent.x0
            x, y = text.get_position()
            text.set_position((x + shift / fig_width_px, y))

        # One larger Mode 1/Mode 2 label per block, left of the row labels,
        # with a thin curly brace spanning the block's four rows.
        row_label_left = min(text.get_window_extent(renderer=renderer).x0 for text in row_labels) / fig_width_px
        brace_right = row_label_left - 0.006
        brace_width = 0.008
        for mode in MODES:
            top_disk = disk_axes[mode]["rest"][0].get_position()
            # Span the block's full ink, from above the disk letters down past
            # the bottom of the rotated Phase label, with a small margin.
            fig_height_px = figure.get_size_inches()[1] * figure.dpi
            phase_label = phase_axes[mode][0].yaxis.label.get_window_extent(renderer=renderer)
            top = top_disk.y1 + 0.02 * top_disk.height + 0.006
            bottom = min(phase_axes[mode][0].get_position().y0, phase_label.y0 / fig_height_px) - 0.002
            middle = (bottom + top) / 2
            tip = brace_right - brace_width
            arm = brace_right - brace_width / 2
            # Rounded hooks at both ends and a point at the middle aimed at
            # the label, each a cubic curve joined by straight arms.
            hook = 0.012
            curve = [CurvePath.CURVE4] * 3
            vertices = [
                (brace_right, top), (arm, top), (arm, top), (arm, top - hook),
                (arm, middle + hook),
                (arm, middle), (arm, middle), (tip, middle),
                (arm, middle), (arm, middle), (arm, middle - hook),
                (arm, bottom + hook),
                (arm, bottom), (arm, bottom), (brace_right, bottom),
            ]
            codes = [CurvePath.MOVETO] + curve + [CurvePath.LINETO] + curve + curve + [CurvePath.LINETO] + curve
            figure.add_artist(PathPatch(
                CurvePath(vertices, codes), transform=figure.transFigure,
                facecolor="none", edgecolor="0.2", linewidth=0.7,
            ))
            figure.text(
                tip - 0.004, middle, f"Mode {mode}",
                ha="right", va="center", fontsize=8, fontweight="bold", rotation=90,
            )

        # Saved on the full 150 mm canvas rather than cropped to the drawn
        # content (the shared STYLE's tight bbox), so the figure keeps its
        # designed size and aspect on the page.
        output = RESULTS / "second_order_trajectories.pdf"
        figure.savefig(output, bbox_inches=Bbox.from_bounds(0, 0, *figure.get_size_inches()))
        plt.close(figure)
    return output


def main() -> None:
    output = plot_trajectories()
    destination = publish_figure(output, "vmle_second_order_example.pdf")
    print(f"Saved {destination.relative_to(REPO)}")


if __name__ == "__main__":
    main()
