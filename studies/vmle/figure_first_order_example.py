"""First-order vMLE trajectories of one representative participant, all eight runs.

Paper figure: vmle_first_order_example.pdf (Appendix D, first-order analysis).

Reads trajectories.npz, coordinate_metrics.csv and selections.csv from
results/first_order_example/, written by compute_first_order_example.py. One column per
run index: the rest and movie trajectories on the disk, each annotated with its selected
bandwidth kappa and its radius, frequency and direction-fraction summary, then the two
runs' radius and phase traces overlaid.

Usage
-----
    python figure_first_order_example.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analysis.paths import publish_figure
from analysis.viz.disk import draw_trajectory
from analysis.viz.style import (
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
)

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "first_order_example"

RUNS = ["R1", "R2", "R3", "R4", "M1", "M2", "M3", "M4"]
RUN_INDICES = [1, 2, 3, 4]
CONDITIONS = ["rest", "movie"]
CONDITION_PREFIX = {"rest": "R", "movie": "M"}
CONDITION_TITLE = {"rest": "Rest", "movie": "Movie"}
CONDITION_COLOURS = CONDITION_COLORS


def _wrapped_for_plotting(
    time: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    jumps = np.where(np.abs(np.diff(phase)) > np.pi)[0] + 1
    return np.insert(time.astype(float), jumps, np.nan), np.insert(phase, jumps, np.nan)


def _metric_row(metrics: pd.DataFrame, run: str) -> pd.Series:
    return metrics[(metrics.run == run) & (metrics.coordinate == "vMLE_first_order")].iloc[0]


def _annotate_mode(panel: plt.Axes, row: pd.Series, kappa: float) -> None:
    panel.text(
        0.5,
        -0.10,
        (
            rf"$\kappa={kappa:.2f}$" + "\n"
            rf"$r_1={row.mean_radius:.2f}\pm{row.std_radius:.2f}$" + "\n"
            rf"$f_1={1000 * row.mean_frequency_hz:.0f}\pm"
            rf"{1000 * row.std_frequency_hz:.0f}$ mHz" + "\n"
            rf"$d_1={row.direction_fraction:.2f}$"
        ),
        transform=panel.transAxes,
        ha="center",
        va="top",
        fontsize=5,
    )


def plot_trajectories() -> Path:
    """Four columns, one per run index (1-4): a rest disk and a movie disk
    stacked on top (rows 1-2), then that index's rest and movie radius and
    phase traces overlaid together below (rows 3-4). Run index is given once
    as a column header above row 1, and condition once as a row label to the
    left of rows 1-2, matching the order-parameter illustration figure."""
    metrics = pd.read_csv(RESULTS / "coordinate_metrics.csv")
    selections = pd.read_csv(RESULTS / "selections.csv").set_index("run")
    archive = np.load(RESULTS / "trajectories.npz")
    trajectories = {run: archive[f"{run}_vmle_first_order"] for run in RUNS}
    display_radius = 1.04 * max(np.abs(path).max() for path in trajectories.values())
    n_columns = len(RUN_INDICES)

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 127), constrained_layout=True)
        grid = figure.add_gridspec(4, n_columns, height_ratios=[1, 1, 0.8, 0.8], hspace=0.15, wspace=0.3)

        disk_axes = {condition: [] for condition in CONDITIONS}
        points = None
        for row, condition in enumerate(CONDITIONS):
            for col, index in enumerate(RUN_INDICES):
                run = f"{CONDITION_PREFIX[condition]}{index}"
                panel = figure.add_subplot(grid[row, col])
                points = draw_trajectory(panel, trajectories[run], radius=display_radius, point_size=0.2)
                _annotate_mode(
                    panel, _metric_row(metrics, run), float(selections.loc[run, "selected_kappa"]),
                )
                disk_axes[condition].append(panel)

        all_disk_axes = disk_axes["rest"] + disk_axes["movie"]
        colourbar = figure.colorbar(points, ax=all_disk_axes, shrink=0.9, pad=0.02, aspect=40, location="right")
        colourbar.set_label("Time (TR)", rotation=270, labelpad=8)

        radius_axes = [figure.add_subplot(grid[2, col]) for col in range(n_columns)]
        phase_axes = [
            figure.add_subplot(grid[3, col], sharex=radius_axes[col]) for col in range(n_columns)
        ]

        for col, index in enumerate(RUN_INDICES):
            radius_axis, phase_axis = radius_axes[col], phase_axes[col]
            for condition in CONDITIONS:
                run = f"{CONDITION_PREFIX[condition]}{index}"
                trajectory = trajectories[run]
                time = np.arange(trajectory.size)
                colour = CONDITION_COLOURS[condition]
                radius_axis.plot(
                    time, np.abs(trajectory), color=colour, linewidth=0.6, label=CONDITION_TITLE[condition],
                )
                phase_time, phase = _wrapped_for_plotting(time, np.angle(trajectory))
                phase_axis.plot(
                    phase_time, phase, color=colour, linewidth=0.6, label=CONDITION_TITLE[condition],
                )

            radius_axis.set_ylim(0, display_radius)
            plt.setp(radius_axis.get_xticklabels(), visible=False)

            phase_axis.set_ylim(-np.pi, np.pi)
            phase_axis.set_yticks([-np.pi, 0, np.pi])
            phase_axis.set_xlabel("Time (TR)")

            if col == 0:
                radius_axis.set_ylabel(r"$r_1(t)$")
                phase_axis.set_ylabel(r"$\theta_1(t)$ (rad)")
                phase_axis.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
            else:
                plt.setp(radius_axis.get_yticklabels(), visible=False)
                plt.setp(phase_axis.get_yticklabels(), visible=False)

        figure.align_ylabels([radius_axes[0], phase_axes[0]])
        label_panels(all_disk_axes + radius_axes + phase_axes)

        legend_handles = [
            Line2D([0], [0], color=CONDITION_COLOURS[condition], linewidth=1.2, label=CONDITION_TITLE[condition])
            for condition in CONDITIONS
        ]
        figure.legend(handles=legend_handles, loc="outside upper center", ncol=2, handlelength=1.2)

        # Reserve a left margin for the Rest/Movie row labels and a top
        # margin for the Run N column headers, both added below as plain
        # text, which constrained_layout does not make room for.
        figure.get_layout_engine().set(rect=(0.045, 0, 1, 0.92))
        figure.canvas.draw()

        # Align each disk with the radius/phase axes below it. Disk axes keep
        # an equal aspect, so they are given an exactly square physical box,
        # which matplotlib then draws unchanged.
        figure.set_layout_engine(None)
        figure_width_in, figure_height_in = figure.get_size_inches()
        for col in range(n_columns):
            reference = radius_axes[col].get_position()
            physical_width = reference.width * figure_width_in
            height = physical_width / figure_height_in
            for condition in CONDITIONS:
                axis = disk_axes[condition][col]
                position = axis.get_position()
                centre_y = (position.y0 + position.y1) / 2
                axis.set_position([reference.x0, centre_y - height / 2, reference.width, height])
        figure.canvas.draw()

        for col, index in enumerate(RUN_INDICES):
            bbox = radius_axes[col].get_position()
            centre_x = (bbox.x0 + bbox.x1) / 2
            top_bbox = disk_axes["rest"][col].get_position()
            figure.text(
                centre_x, top_bbox.y1 + 0.015, f"Run {index}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

        left_x = radius_axes[0].get_position().x0 - 0.015
        for condition in CONDITIONS:
            bbox = disk_axes[condition][0].get_position()
            centre_y = (bbox.y0 + bbox.y1) / 2
            figure.text(
                left_x, centre_y, CONDITION_TITLE[condition],
                ha="right", va="center", fontsize=8, fontweight="bold", rotation=90,
            )

        output = RESULTS / "first_order_trajectories.pdf"
        save_figure(figure, output)
        plt.close(figure)
    return output


def main() -> None:
    publish_figure(plot_trajectories(), "vmle_first_order_example.pdf")


if __name__ == "__main__":
    main()
