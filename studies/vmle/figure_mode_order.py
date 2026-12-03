"""Resolved mode order across the cohort.

Paper figure: vmle_mode_order.pdf (Results, modal structure).

Reads the bandwidth sweep in results/cohort_sweep_full/ (written by
compute_cohort_sweep_full.py): for each of the 1,416 participant-run datasets and each of
200 kappa values from 0.01 to 2.00, the supported order, i.e. the number of consecutive
eigenvector pairs, counting from pair 1, that are resolved beyond the uniform
surrogate and organised beyond the circular-shift surrogate.

For every dataset it takes the largest order reached anywhere in the sweep, then shows,
by condition, (a) the number of datasets reaching at least each order, (b) the
distribution of the dataset maxima and (c, d) for each maximum order, the fraction of
those datasets resolving it at each kappa. The maxima are read with
analyse_mode_order.maximum_orders(), which also writes them as tables.

Usage
-----
    python figure_mode_order.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.paths import publish_figure
from analysis.viz.style import (
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
)

from analyse_mode_order import maximum_orders

STUDY = Path(__file__).parent

RESULTS = STUDY / "results"
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}


def main() -> None:
    table, order_profiles, kappas, max_modes = maximum_orders()
    orders = np.arange(1, max_modes + 1)
    observed_orders = np.array(sorted(table["max_order"].unique()))
    condition_heights = {
        condition: np.array([
            int(((table["max_order"] == order_value) & (table["condition"] == condition)).sum())
            for order_value in orders
        ])
        for condition in CONDITION_LABELS
    }
    condition_prevalence = {
        condition: np.array([
            int(((table["max_order"] >= order_value) & (table["condition"] == condition)).sum())
            for order_value in orders
        ])
        for condition in CONDITION_LABELS
    }

    condition_maximum_support = {}
    for condition in CONDITION_LABELS:
        condition_support = np.full((len(observed_orders), len(kappas)), np.nan)
        for row_index, order_value in enumerate(observed_orders):
            members = (table["max_order"].to_numpy() == order_value) & (
                table["condition"].to_numpy() == condition
            )
            if members.any():
                condition_support[row_index] = (order_profiles[members] == order_value).mean(axis=0)
        condition_maximum_support[condition] = condition_support
    condition_n = {
        condition: np.array(
            [
                int(((table["max_order"] == order_value) & (table["condition"] == condition)).sum())
                for order_value in observed_orders
            ]
        )
        for condition in CONDITION_LABELS
    }

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 140), constrained_layout=True)
        outer_gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.2)
        top_gs = outer_gs[0].subgridspec(1, 2, wspace=0.02)
        bottom_gs = outer_gs[1].subgridspec(1, 2, wspace=0.1)
        axes = [
            fig.add_subplot(top_gs[0, 0]),
            fig.add_subplot(top_gs[0, 1]),
            fig.add_subplot(bottom_gs[0, 0]),
            fig.add_subplot(bottom_gs[0, 1]),
        ]

        width = 0.4
        pair_gap = 0.07
        centre_offset = width / 2 + pair_gap
        legend_handles = {}
        for offset, condition in zip((-1, 1), CONDITION_LABELS, strict=True):
            bars = axes[0].bar(
                orders + offset * centre_offset,
                condition_prevalence[condition],
                width=width,
                color=CONDITION_COLORS[condition],
                label=CONDITION_LABELS[condition],
            )
            legend_handles[condition] = bars
            axes[0].bar_label(
                bars,
                labels=[str(value) if value else "" for value in condition_prevalence[condition]],
                padding=2,
                fontsize=5.5,
                rotation=90,
            )
        axes[0].set_xlabel("resolved order")
        axes[0].set_ylabel("datasets reaching\nat least this order")
        axes[0].set_xticks(orders)
        axes[0].margins(y=0.42)

        for offset, condition in zip((-1, 1), CONDITION_LABELS, strict=True):
            bars = axes[1].bar(
                orders + offset * centre_offset,
                condition_heights[condition],
                width=width,
                color=CONDITION_COLORS[condition],
                label=CONDITION_LABELS[condition],
            )
            axes[1].bar_label(
                bars,
                labels=[str(h) if h else "" for h in condition_heights[condition]],
                padding=2,
                fontsize=5.5,
                rotation=90,
            )
        axes[1].set_xlabel("maximum resolved order")
        axes[1].set_ylabel("datasets")
        axes[1].set_xticks(orders)
        axes[1].margins(y=0.3)
        fig.legend(
            [legend_handles["rest"], legend_handles["movie"]],
            [CONDITION_LABELS["rest"], CONDITION_LABELS["movie"]],
            loc="outside upper center", ncol=2, frameon=False, handlelength=1.0,
        )

        condition_axes = {"rest": axes[2], "movie": axes[3]}
        for condition, axis in condition_axes.items():
            image = axis.imshow(
                condition_maximum_support[condition],
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="viridis",
                vmin=0,
                vmax=1,
                extent=(kappas[0] - 0.005, kappas[-1] + 0.005, 0.5, len(observed_orders) + 0.5),
            )
            axis.set_xlabel(r"bandwidth $\kappa$")
            axis.set_yticks(
                np.arange(1, len(observed_orders) + 1),
                [
                    f"{order_value}  ($n={condition_n[condition][row_index]}$)"
                    for row_index, order_value in enumerate(observed_orders)
                ],
            )
            axis.set_xticks([0.01, 0.5, 1.0, 1.5, 2.0])
            axis.set_title(CONDITION_LABELS[condition], loc="center", fontsize=8, fontweight="bold")
        axes[2].set_ylabel("dataset maximum order")
        colourbar = fig.colorbar(image, ax=[axes[2], axes[3]], pad=0.02, fraction=0.05)
        colourbar.set_label(
            "fraction resolving its maximum", rotation=270, labelpad=10
        )
        colourbar.ax.tick_params()
        label_panels(list(axes))
        combined_figure = RESULTS / "mode_order_combined.pdf"
        save_figure(fig, combined_figure)
        plt.close(fig)
    print(f"Saved {combined_figure}")
    publish_figure(combined_figure, "vmle_mode_order.pdf")


if __name__ == "__main__":
    main()
