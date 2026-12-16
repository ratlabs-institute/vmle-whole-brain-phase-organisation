"""Eigenvalue spectrum across the bandwidth sweep, with both null references.

Paper figure: vmle_spectrum.pdf (Results, modal structure).

Reads results/spectrum/observed_spectra.npy (participants x runs x kappas x eigenvalues,
from compute_spectrum.py), results/random_phase_null.npy (100 uniform surrogates, from
compute_spectrum_random_null.py) and results/spectrum/shift_null.npz (circular-shift
surrogates on a coarser kappa grid, from compute_spectrum_shift_null.py). Each participant's
four runs per condition are averaged first, and the 20 non-trivial eigenvalues are shown
individually.

Top row: each eigenvalue against kappa, rest and movie, with both null references.
Bottom rows: the spectrum as bars against rank at four representative kappas, with both
null references. Also writes results/spectrum/spectrum_columns_table.csv, the numbers
behind the bar panels.

Usage
-----
    python figure_spectrum.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from analysis.paths import publish_figure
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
)

STUDY = Path(__file__).parent

GROUP_DIR = STUDY / "results" / "spectrum"
RESULTS = STUDY / "results"
CONDITION_RUNS = {"rest": [0, 1, 2, 3], "movie": [4, 5, 6, 7]}
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}
REPRESENTATIVE_KAPPAS = [0.25, 0.50, 1.00, 2.00]
NULL_COLOR = "0.4"
# The 2 * MAX_MODES non-trivial eigenvalues saved by the compute scripts.
N_EIGENVALUES_SHOWN = 20


def load_pooled() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
    """Return kappas, raw per-subject spectra pooled by condition, and n_values.

    pooled_by_subject[condition] has shape subjects x kappas x eigenvalues.
    """
    spectra = np.load(GROUP_DIR / "observed_spectra.npy")[..., :N_EIGENVALUES_SHOWN]
    kappas = np.load(GROUP_DIR / "kappas.npy")
    pooled_by_subject = {
        condition: spectra[:, run_indices].mean(axis=1)
        for condition, run_indices in CONDITION_RUNS.items()
    }
    return kappas, pooled_by_subject, N_EIGENVALUES_SHOWN


def load_null() -> tuple[np.ndarray, np.ndarray]:
    """Return the random-phase null's mean and s.d. across its 100 surrogates.

    Both arrays are shaped kappas x eigenvalues; this null does not depend
    on subject, run, or condition, so the same reference applies everywhere.
    """
    null_spectra = np.load(RESULTS / "random_phase_null.npy")[..., :N_EIGENVALUES_SHOWN]
    return null_spectra.mean(axis=0), null_spectra.std(axis=0)


def load_shift_null(kappas: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the circular-shift null's mean and s.d., interpolated onto ``kappas``.

    compute_spectrum_shift_null.py evaluates this dataset-specific null on a coarser
    grid (see its own docstring for the reduced design); PchipInterpolator
    gives a smooth, shape-preserving (non-overshooting) curve on the finer
    grid used for display, appropriate since these null spectra saturate
    monotonically and have no fine structure the coarse grid could miss.
    """
    with np.load(GROUP_DIR / "shift_null.npz") as data:
        coarse_kappas = data["kappas"]
        result = {}
        for condition in ("rest", "movie"):
            mean = data[f"{condition}_mean"][:, :N_EIGENVALUES_SHOWN]
            std = data[f"{condition}_std"][:, :N_EIGENVALUES_SHOWN]
            interpolated_mean = PchipInterpolator(coarse_kappas, mean, axis=0)(kappas)
            interpolated_std = PchipInterpolator(coarse_kappas, std, axis=0)(kappas)
            result[condition] = (interpolated_mean, interpolated_std)
    return result


def plot_combined(kappas, pooled_by_subject, n_values, null_mean, null_std, shift_null) -> Path:
    """Draw the spectrum figure: eigenvalue against kappa (top) and against rank at
    the representative kappas (bottom)."""
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, n_values))
    null_colors = plt.get_cmap("Greys")(np.linspace(0.35, 0.95, n_values))
    pink_red = mcolors.LinearSegmentedColormap.from_list("pink_red", ["#FFAFC5", "#8B0000"])
    shift_colors = pink_red(np.linspace(0, 1, n_values))
    kappa_indices = [int(np.argmin(np.abs(kappas - value))) for value in REPRESENTATIVE_KAPPAS]
    ranks = np.arange(1, n_values + 1)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 188), constrained_layout=True)
        outer_gs = fig.add_gridspec(2, 1, height_ratios=[0.36, 3.55], hspace=0.08)
        colourbar_gs = outer_gs[0].subgridspec(3, 1, hspace=1.1)
        gs = outer_gs[1].subgridspec(3, 4, height_ratios=[1.35, 1, 1], hspace=0.55, wspace=0.35)

        top_axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4])]
        top_axes[1].sharey(top_axes[0])
        for ax, condition in zip(top_axes, CONDITION_RUNS, strict=True):
            subject_values = pooled_by_subject[condition]
            mean, std = subject_values.mean(axis=0), subject_values.std(axis=0)
            shift_mean, shift_std = shift_null[condition]
            for index in range(n_values):
                color = colors[index]
                ax.plot(kappas, mean[:, index], color=color, linewidth=0.8, label=f"{index + 1}", zorder=2)
                ax.fill_between(
                    kappas, mean[:, index] - std[:, index], mean[:, index] + std[:, index],
                    color=color, alpha=0.1, linewidth=0, zorder=1,
                )
                ax.plot(
                    kappas, null_mean[:, index], color=null_colors[index], linewidth=0.7,
                    linestyle="--", alpha=0.9, zorder=3,
                )
                ax.plot(
                    kappas, shift_mean[:, index], color=shift_colors[index], linewidth=0.7,
                    linestyle=":", alpha=0.9, zorder=4,
                )
            null_lower = (null_mean - null_std).min(axis=1)
            null_upper = (null_mean + null_std).max(axis=1)
            ax.fill_between(kappas, null_lower, null_upper, color=NULL_COLOR, alpha=0.18, linewidth=0, zorder=2.5)
            shift_lower = (shift_mean - shift_std).min(axis=1)
            shift_upper = (shift_mean + shift_std).max(axis=1)
            ax.fill_between(kappas, shift_lower, shift_upper, color=pink_red(0.6), alpha=0.18, linewidth=0, zorder=3.5)
            ax.set_title(CONDITION_LABELS[condition], loc="center", fontsize=8, fontweight="bold")
            ax.set_xlabel(r"bandwidth $\kappa$")
            ax.set_ylim(0, 1.02)
            ax.set_xlim(kappas[0], kappas[-1])
        top_axes[0].set_ylabel("eigenvalue")
        null_proxies = [
            plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle="-", label="data"),
            plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle="--", label="uniform surrogate"),
            plt.Line2D([0], [0], color="black", linewidth=0.8, linestyle=":", label="circular-shift surrogate"),
        ]
        fig.legend(
            handles=null_proxies, loc="outside upper center", ncol=3, handlelength=1.6,
            frameon=False,
        )

        bottom_axes = [
            [fig.add_subplot(gs[row + 1, col]) for col in range(4)] for row in range(2)
        ]
        for row_axes in bottom_axes:
            for ax in row_axes[1:]:
                ax.sharey(row_axes[0])
                ax.sharex(row_axes[0])
        for row, condition in enumerate(CONDITION_RUNS):
            subject_values = pooled_by_subject[condition]
            mean, std = subject_values.mean(axis=0), subject_values.std(axis=0)
            shift_mean, shift_std = shift_null[condition]
            for col, kappa_index in enumerate(kappa_indices):
                ax = bottom_axes[row][col]
                ax.bar(ranks, mean[kappa_index], color=colors, width=0.8)
                ax.errorbar(
                    ranks, mean[kappa_index], yerr=std[kappa_index],
                    fmt="none", ecolor="0.3", elinewidth=0.6, capsize=1.5,
                )
                ax.errorbar(
                    ranks - 0.15, null_mean[kappa_index], yerr=null_std[kappa_index],
                    fmt="none", ecolor=NULL_COLOR, elinewidth=0.6, capsize=1.2, zorder=4,
                )
                ax.scatter(
                    ranks - 0.15, null_mean[kappa_index], marker="D", s=4,
                    facecolors="white", edgecolors=null_colors, linewidths=0.5, zorder=5,
                )
                for rank, mean_value, std_value, shift_color in zip(
                    ranks, shift_mean[kappa_index], shift_std[kappa_index], shift_colors
                ):
                    ax.errorbar(
                        rank + 0.15, mean_value, yerr=std_value,
                        fmt="none", ecolor=shift_color, elinewidth=0.6, capsize=1.2, zorder=4,
                    )
                ax.scatter(
                    ranks + 0.15, shift_mean[kappa_index], marker="^", s=5,
                    facecolors="white", edgecolors=shift_colors, linewidths=0.5, zorder=5,
                )
                if row == 0:
                    ax.set_title(rf"$\mathbf{{\kappa={kappas[kappa_index]:.2f}}}$", fontsize=8)
                if col == 0:
                    ax.set_ylabel("eigenvalue")
                    # No group mean minus one s.d. falls below 0.41, so the axis starts at 0.3.
                    ax.set_ylim(0.3, 1.02)
                if row == 1:
                    ax.set_xlabel("rank")
        bar_axes = []
        for series_index, (series_colors, label) in enumerate((
            (colors, "Data"),
            (null_colors, "Uniform surrogate"),
            (shift_colors, "Circular-shift surrogate"),
        )):
            bar_axis = fig.add_subplot(colourbar_gs[series_index, 0])
            segmented_cmap = mcolors.ListedColormap(series_colors)
            segmented_norm = mcolors.BoundaryNorm(np.arange(0.5, n_values + 1.5, 1), n_values)
            mappable = plt.cm.ScalarMappable(cmap=segmented_cmap, norm=segmented_norm)
            colourbar = fig.colorbar(
                mappable, cax=bar_axis, orientation="horizontal",
                ticks=range(1, n_values + 1) if series_index == 0 else [],
            )
            colourbar.ax.xaxis.set_tick_params(
                which="both", top=True, bottom=False, length=0,
                labeltop=True, labelbottom=False,labelrotation=0,
            )
            colourbar.outline.set_linewidth(0.5)
            bar_axes.append((bar_axis, label))

        # Align the colour-bar labels with panel a's y-axis label, measured
        # after a draw pass once every axis exists.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ylabel_bbox = top_axes[0].yaxis.label.get_window_extent(renderer=renderer)
        label_x = fig.transFigure.inverted().transform((ylabel_bbox.x0, 0))[0]

        # Bold "Rest"/"Movie" row labels to the right of each bottom row.
        right_x = max(bottom_axes[row][3].get_position().x1 for row in range(2)) + 0.015
        for row, condition in enumerate(CONDITION_RUNS):
            top_y = bottom_axes[row][0].get_position().y1
            bottom_y = bottom_axes[row][0].get_position().y0
            fig.text(
                right_x, (top_y + bottom_y) / 2, CONDITION_LABELS[condition],
                rotation=270, ha="left", va="center", fontsize=8, fontweight="bold",
            )

        fig.set_layout_engine(None)
        label_texts = [
            fig.text(
                label_x, bar_axis.get_position().y0 + bar_axis.get_position().height / 2,
                label, fontsize=6, ha="left", va="center",
            )
            for bar_axis, label in bar_axes
        ]

        # Start the colour bars just right of the widest label.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_right = max(
            fig.transFigure.inverted().transform(
                (text.get_window_extent(renderer=renderer).x1, 0)
            )[0]
            for text in label_texts
        )
        bar_left = label_right + 0.01
        for bar_axis, _ in bar_axes:
            position = bar_axis.get_position()
            bar_axis.set_position([bar_left, position.y0, position.x1 - bar_left, position.height])

        label_panels(top_axes + bottom_axes[0] + bottom_axes[1])
        output = GROUP_DIR / "spectrum_combined.pdf"
        save_figure(fig, output)
        plt.close(fig)
    print(f"Saved {output}")
    return output


def build_table(kappas, pooled_by_subject, n_values, null_mean, null_std) -> Path:
    """Save the numbers behind the bar panels (data and uniform surrogate), one row per
    kappa and rank."""
    kappa_indices = [int(np.argmin(np.abs(kappas - value))) for value in REPRESENTATIVE_KAPPAS]
    means = {
        condition: pooled_by_subject[condition].mean(axis=0) for condition in CONDITION_RUNS
    }
    stds = {
        condition: pooled_by_subject[condition].std(axis=0) for condition in CONDITION_RUNS
    }

    rows = []
    for kappa_index in kappa_indices:
        for rank in range(n_values):
            rows.append(
                {
                    "kappa": kappas[kappa_index],
                    "rank": rank + 1,
                    "R_mean": means["rest"][kappa_index, rank],
                    "R_std": stds["rest"][kappa_index, rank],
                    "M_mean": means["movie"][kappa_index, rank],
                    "M_std": stds["movie"][kappa_index, rank],
                    "null_mean": null_mean[kappa_index, rank],
                    "null_std": null_std[kappa_index, rank],
                }
            )
    table = pd.DataFrame(rows)
    output = GROUP_DIR / "spectrum_columns_table.csv"
    table.to_csv(output, index=False)
    print(f"Saved {output}")
    return output


def main() -> None:
    kappas, pooled_by_subject, n_values = load_pooled()
    null_mean, null_std = load_null()
    shift_null = load_shift_null(kappas)
    output = plot_combined(kappas, pooled_by_subject, n_values, null_mean, null_std, shift_null)
    publish_figure(output, "vmle_spectrum.pdf")
    build_table(kappas, pooled_by_subject, n_values, null_mean, null_std)


if __name__ == "__main__":
    main()
