"""Functional connectivity figures and summary tables (Appendix B).

Paper figures: connectivity_matrices.pdf and connectivity_dataset_summary.pdf.

Reads the results of compute_connectivity.py and draws:
    connectivity_matrices.pdf          the region matrices averaged over participants, rest
                                       and movie, Pearson and Fisher-Lee: mean (top) and s.d.
                                       across participants (bottom)
    connectivity_dataset_summary.pdf   the fraction of matrix entries above the null threshold
                                       per participant and condition, region and timepoint
                                       domains, with mean +/- s.d. and minimum

The per-participant values come from analyse_conditions.py's participant_condition.csv.

Usage
-----
    python figure_connectivity.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from analysis.paths import publish_figure
from analysis.viz.style import (
    CONNECTIVITY_COLORS,
    DOUBLE_COLUMN_MM,
    MEAN_COLOR,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
    style_box,
)

RESULTS = Path(__file__).with_name("results")
REGION = RESULTS / "region"
LABELS = ["Rest", "Movie"]
ATLAS = "Schaefer400"
METHODS = {"correlation": "Pearson", "fisher": "Fisher–Lee"}
# Not blue/orange, which mean rest/movie elsewhere in the paper: these colours
# distinguish the two correlation measures.
COLORS = CONNECTIVITY_COLORS
MEAN_COLOUR = MEAN_COLOR

# This figure is a single wide panel with a lot of empty vertical space, so
# its labels and legend can run larger than the shared default STYLE without
# crowding the plot.
LARGE_LABEL_STYLE = {
    **STYLE,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}


def load_matrix(condition: str, atlas: str, method: str, statistic: str) -> np.ndarray:
    return np.load(REGION / f"{condition}_{atlas}_{method}_{statistic}.npy")


def plot_matrix(
    ax,
    matrix: np.ndarray,
    title: str | None,
    *,
    standard_deviation: bool,
    vmax: float | None = None,
):
    """Draw one matrix panel and return its image handle (no colorbar).

    ``title`` is only given for the top (mean) row: the bottom (s.d.) row
    sits in the same column, so repeating Rest/Movie there would be
    redundant.
    """
    matrix = matrix.copy()
    np.fill_diagonal(matrix, np.nan)
    if standard_deviation:
        cmap = plt.get_cmap("viridis").copy()  # sequential: spread is never negative
        vmin = 0
        vmax = float(np.nanmax(matrix)) if vmax is None else vmax
    else:
        cmap = plt.get_cmap("RdBu_r").copy()  # diverging around zero correlation
        limit = 1.0 if vmax is None else vmax
        vmin, vmax = -limit, limit
    cmap.set_bad("0.85")
    image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap)
    if title:
        ax.set_title(title, loc="center", fontsize=8, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def plot_pooled_region() -> list[Path]:
    """Plot participant-hierarchical rest and movie regional matrices.

    Pearson and Fisher–Lee sit side by side in one figure, as two
    overarching column groups, each split into its rest and movie columns:
    a mean row (a scale symmetric around zero, fitted to the largest absolute
    mean of either method) and a s.d. row below
    it (scaled to the largest s.d. across both methods). Each row shares a
    single thin colorbar, since the scale is already identical across
    methods within a row, so the whole figure needs only two colorbars in
    total.
    """
    columns = [(method, condition) for method in METHODS for condition in ("rest", "movie")]
    condition_labels = {"rest": "Rest", "movie": "Movie"}
    # Symmetric around zero and fitted to the off-diagonal correlations: the 99.5th
    # percentile of their magnitude, so the few near-1 neighbouring pairs do not wash
    # out the structure of the rest (they show at full colour).
    off_diagonal = [
        np.abs(matrix[~np.eye(len(matrix), dtype=bool)])
        for matrix in (
            load_matrix(condition, ATLAS, method, "mean")
            for method in METHODS
            for condition in ("rest", "movie")
        )
    ]
    mean_limit = float(np.ceil(10 * np.nanpercentile(np.concatenate(off_diagonal), 99.5)) / 10)
    std_limit = max(
        float(np.nanmax(load_matrix(condition, ATLAS, method, "std")))
        for method in METHODS
        for condition in ("rest", "movie")
    )

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2, 4, figsize=figure_size(DOUBLE_COLUMN_MM, 86), constrained_layout=True
        )
        mean_images, std_images = [], []
        for column, (method, condition) in enumerate(columns):
            mean = load_matrix(condition, ATLAS, method, "mean")
            std = load_matrix(condition, ATLAS, method, "std")
            mean_images.append(
                plot_matrix(
                    axes[0, column], mean, condition_labels[condition],
                    standard_deviation=False,
                    vmax=mean_limit,
                )
            )
            std_images.append(
                plot_matrix(
                    axes[1, column], std, None,
                    standard_deviation=True,
                    vmax=std_limit,
                )
            )
        axes[0, 0].set_ylabel("Mean", fontweight="bold")
        axes[1, 0].set_ylabel("S.D.", fontweight="bold")
        mean_colorbar = fig.colorbar(
            mean_images[0], ax=list(axes[0, :]), shrink=0.8, aspect=35, pad=0.015
        )
        std_colorbar = fig.colorbar(
            std_images[0], ax=list(axes[1, :]), shrink=0.8, aspect=35, pad=0.015
        )
        for colorbar in (mean_colorbar, std_colorbar):
            colorbar.ax.tick_params()
        label_panels(axes.flatten())

        fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))
        fig.canvas.draw()
        for method_index, method in enumerate(METHODS):
            left_axis = axes[0, 2 * method_index]
            right_axis = axes[0, 2 * method_index + 1]
            centre_x = (left_axis.get_position().x0 + right_axis.get_position().x1) / 2
            fig.text(
                centre_x, 0.985, METHODS[method].replace("--", "–"),
                ha="center", va="top", fontsize=8, fontweight="bold",
            )

        output = RESULTS / "connectivity_region_Functional.pdf"
        save_figure(fig, output)
        plt.close(fig)
        print(f"Saved {output}")
    return [output]


def _boxplot(
    ax,
    condition_table: pd.DataFrame,
    method: str,
    offset: float,
) -> None:
    values = [
        condition_table[
            (condition_table.condition == condition) & (condition_table.method == method)
        ]["fraction_above_threshold"].to_numpy()
        for condition in ("rest", "movie")
    ]
    positions = np.arange(len(LABELS)) + offset
    artists = ax.boxplot(
        values,
        positions=positions,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": "black", "linewidth": 0.8},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
    )
    style_box(artists, COLORS[method], alpha=0.72)

    means = [series.mean() for series in values]
    stds = [series.std() for series in values]
    ax.errorbar(
        positions, means, yerr=stds,
        fmt="D", markersize=2, markerfacecolor=MEAN_COLOUR, markeredgecolor=MEAN_COLOUR,
        ecolor=MEAN_COLOUR, elinewidth=0.6, capsize=1.5, linewidth=0, zorder=5,
    )

    worst = [series.min() for series in values]
    ax.scatter(positions, worst, marker="x", color="black", s=12, linewidths=0.8, zorder=6)


def plot_dataset_summaries() -> list[Path]:
    """Plot the distribution of condition-level (rest, movie) excess-structure
    fractions, region and timepoint domains side by side in one figure."""
    condition_table = pd.read_csv(RESULTS / "participant_condition.csv")
    domains = [("region", "regional connectivity"), ("timepoint", "brain-state similarity")]

    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=figure_size(DOUBLE_COLUMN_MM, 64), constrained_layout=True
        )
        for axis, (domain, name) in zip(axes, domains):
            condition_subset = condition_table[
                (condition_table.atlas_label == ATLAS) & (condition_table.domain == domain)
            ]
            _boxplot(axis, condition_subset, "correlation", -0.18)
            _boxplot(axis, condition_subset, "fisher", 0.18)
            axis.axhline(0.05, color="0.35", linestyle="--", linewidth=0.8)
            axis.set_xticks(np.arange(len(LABELS)), LABELS)
            axis.set_xlim(-0.6, len(LABELS) - 0.4)
            axis.set_ylim(0, 0.8)
            axis.set_ylabel("fraction above surrogate threshold")
            axis.set_title(name, loc="center", fontsize=8, fontweight="bold")
        handles = [
            Line2D([0], [0], color=COLORS[method], linewidth=6, label=title)
            for method, title in METHODS.items()
        ]
        handles.append(
            Line2D(
                [0], [0], marker="D", color=MEAN_COLOUR, markersize=3,
                linewidth=0, label="Mean $\\pm$ s.d.",
            )
        )
        handles.append(
            Line2D([0], [0], color="0.35", linestyle="--", linewidth=0.8, label="Nominal reference")
        )
        handles.append(
            Line2D([0], [0], marker="x", color="black", markersize=4, linewidth=0, label="Minimum")
        )
        fig.legend(
            handles=handles, loc="outside upper center", ncol=5,
            handlelength=1.2, fontsize=8,
        )
        label_panels(axes)
        output = RESULTS / "connectivity_dataset_summary.pdf"
        save_figure(fig, output)
        plt.close(fig)
        print(f"Saved {output}")
    return [output]


PAPER_NAMES = {
    "connectivity_region_Functional.pdf": "connectivity_matrices.pdf",
    "connectivity_dataset_summary.pdf": "connectivity_dataset_summary.pdf",
}


def copy_figures(outputs: list[Path]) -> None:
    for output in outputs:
        if output.name in PAPER_NAMES:
            publish_figure(output, PAPER_NAMES[output.name])


def main() -> None:
    outputs = plot_pooled_region() + plot_dataset_summaries()
    copy_figures(outputs)


if __name__ == "__main__":
    main()
