"""
Order parameter trajectories of the example participant.

Paper figure: order_parameter_example.pdf (Appendix C).

Reads results/single_<run>_Schaefer400_trajectory.npy and single_subject_summary.csv,
written by compute_example.py. For each of the four rest runs (R1-R4) and four movie runs
(M1-M4), draws the trajectory on the unit disk, coloured by time and annotated with its
mean radius, mean frequency and direction fraction, and below them the radius r(t) and
mean phase Psi(t) of each run index, rest and movie overlaid.
Saves results/illustration_Functional.pdf.

Usage
-----
    python figure_example.py
"""

from pathlib import Path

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

RESULTS_DIR = Path(__file__).with_name("results")
# Atlas label of the result files -> name used in the output file name.
ATLAS_DISPLAY_NAMES = {"Schaefer400": "Functional"}
RUN_INDICES = [1, 2, 3, 4]
CONDITIONS = ["rest", "movie"]
CONDITION_PREFIX = {"rest": "R", "movie": "M"}
CONDITION_TITLE = {"rest": "Rest", "movie": "Movie"}

ALL_RUNS = [f"{CONDITION_PREFIX[condition]}{index}" for condition in CONDITIONS for index in RUN_INDICES]


def load_trajectory(run: str, atlas_label: str) -> np.ndarray:
    return np.load(RESULTS_DIR / f"single_{run}_{atlas_label}_trajectory.npy")


def summary_row(summary: pd.DataFrame, run: str, atlas_label: str) -> pd.Series:
    return summary[(summary["run"] == run) & (summary["atlas_label"] == atlas_label)].iloc[0]


def annotate(panel: plt.Axes, row: pd.Series) -> None:
    """Print a row's mean +- std radius, frequency, and direction consistency below a trajectory panel."""
    text = (
        f"r = {row['mean_radius']:.2f} $\\pm$ {row['std_radius']:.2f}\n"
        f"f = {row['mean_frequency_hz']:.3f} $\\pm$ {row['std_frequency_hz']:.3f} Hz\n"
        f"d = {row['direction_fraction']:.2f}"
    )
    panel.text(
        0.5, -0.12, text,
        transform=panel.transAxes,
        ha="center", va="top", fontsize=5,
    )


def _wrapped_for_plotting(time: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Break a wrapped phase's line at each +-2pi wraparound, so the plot doesn't draw a vertical jump line across it."""
    jumps = np.where(np.abs(np.diff(phase)) > np.pi)[0] + 1
    return np.insert(time.astype(float), jumps, np.nan), np.insert(phase, jumps, np.nan)


def plot_main_examples(summary: pd.DataFrame, atlas_label: str, display_name: str) -> Path:
    """Four columns, one per run index (1-4): a rest disk and a movie disk
    stacked on top (rows 1-2), then that index's rest and movie radius and
    phase traces overlaid together below (rows 3-4). Run index is given once
    as a column header above row 1, and condition once as a row label to the
    left of rows 1-2, rather than repeating both in every disk's title."""
    trajectories = {run: load_trajectory(run, atlas_label) for run in ALL_RUNS}
    n_columns = len(RUN_INDICES)

    figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 123), constrained_layout=True)
    grid = figure.add_gridspec(4, n_columns, height_ratios=[1, 1, 0.8, 0.8], hspace=0.15, wspace=0.3)

    disk_axes = {condition: [] for condition in CONDITIONS}
    points = None
    for row, condition in enumerate(CONDITIONS):
        for col, index in enumerate(RUN_INDICES):
            run = f"{CONDITION_PREFIX[condition]}{index}"
            panel = figure.add_subplot(grid[row, col])
            points = draw_trajectory(panel, trajectories[run], radius=1.0, point_size=0.2)
            # Anchor the equal-aspect disk to the left edge of its box, so it
            # stays aligned with the column positions set below.
            panel.set_anchor("W")
            annotate(panel, summary_row(summary, run, atlas_label))
            disk_axes[condition].append(panel)

    all_disk_axes = disk_axes["rest"] + disk_axes["movie"]
    colorbar = figure.colorbar(points, ax=all_disk_axes, shrink=0.9, pad=0.02, aspect=40, location="right")
    colorbar.set_label("Time (TR)", rotation=270, labelpad=8)

    radius_axes = [figure.add_subplot(grid[2, col]) for col in range(n_columns)]
    phase_axes = [
        figure.add_subplot(grid[3, col], sharex=radius_axes[col]) for col in range(n_columns)
    ]

    for col, index in enumerate(RUN_INDICES):
        radius_axis, phase_axis = radius_axes[col], phase_axes[col]
        for condition in CONDITIONS:
            run = f"{CONDITION_PREFIX[condition]}{index}"
            trajectory = trajectories[run]
            radius = np.abs(trajectory)
            phase = np.angle(trajectory)
            time = np.arange(trajectory.size)
            color = CONDITION_COLORS[condition]
            radius_axis.plot(time, radius, color=color, linewidth=0.6, label=CONDITION_TITLE[condition])
            phase_time, phase_plot = _wrapped_for_plotting(time, phase)
            phase_axis.plot(phase_time, phase_plot, color=color, linewidth=0.6, label=CONDITION_TITLE[condition])

        radius_axis.set_ylim(0, 1)
        plt.setp(radius_axis.get_xticklabels(), visible=False)

        phase_axis.set_ylim(-np.pi, np.pi)
        phase_axis.set_yticks([-np.pi, 0, np.pi])
        phase_axis.set_xlabel("Time (TR)")

        if col == 0:
            radius_axis.set_ylabel("$r(t)$")
            phase_axis.set_ylabel("$\\Psi(t)$ (rad)")
            phase_axis.set_yticklabels(["$-\\pi$", "0", "$\\pi$"])
        else:
            plt.setp(radius_axis.get_yticklabels(), visible=False)
            plt.setp(phase_axis.get_yticklabels(), visible=False)

    figure.align_ylabels([radius_axes[0], phase_axes[0]])
    label_panels(all_disk_axes + radius_axes + phase_axes)

    legend_handles = [
        Line2D([0], [0], color=CONDITION_COLORS[condition], linewidth=1.2, label=CONDITION_TITLE[condition])
        for condition in CONDITIONS
    ]
    figure.legend(handles=legend_handles, loc="outside upper center", ncol=2, handlelength=1.2)

    # Reserve a left margin for the Rest/Movie row labels and a top margin
    # for the Run N column headers, both added as plain text below (plain
    # text does not take part in constrained_layout, unlike the legend).
    figure.get_layout_engine().set(rect=(0.045, 0, 1, 0.92))
    figure.canvas.draw()

    # Align each disk with the radius/phase panels of its column. Each disk box
    # is given an exact 1:1 physical aspect, so equal-aspect drawing never
    # shrinks it away from the position set here.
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

    output = RESULTS_DIR / f"illustration_{display_name}.pdf"
    save_figure(figure, output)
    plt.close(figure)
    print(f"Saved {output}")
    return output


def main() -> None:
    summary = pd.read_csv(RESULTS_DIR / "single_subject_summary.csv")
    if set(summary["run"]) != set(ALL_RUNS):
        raise RuntimeError(
            "single_subject_summary.csv does not contain all eight runs. "
            "Run compute_example.py before plotting."
        )

    with plt.rc_context(STYLE):
        for atlas_label, display_name in ATLAS_DISPLAY_NAMES.items():
            output = plot_main_examples(summary, atlas_label, display_name)
    publish_figure(output, "order_parameter_example.pdf")


if __name__ == "__main__":
    main()
