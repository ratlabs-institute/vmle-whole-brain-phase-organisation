"""Resolved mode order across the cohort.

Paper figure: vmle_mode_order.pdf (Results, modal structure).

Reads the bandwidth sweep in results/cohort_sweep_full/ (written by
compute_cohort_sweep_full.py): for each of the 1,416 participant-run datasets and each of
200 kappa values from 0.01 to 2.00, the supported order, i.e. the number of consecutive
eigenvector pairs, counting from pair 1, that are resolved beyond the uniform
surrogate and organised beyond the circular-shift surrogate.

For every dataset it takes the largest order reached anywhere in the sweep, then shows,
by condition, (a) the number of datasets reaching at least each order, (b) the
distribution of the dataset maxima, (c) each participant's rest-minus-movie mean maximum
order with d_z, styled as in figure_second_order_mode_coupling.py, (d, e) for each maximum order, the fraction of
those datasets resolving it at each kappa, (f) for each target order, the percentage of the
datasets reaching it that have a stable interval for it, and (g) the kappa_M selected from
that interval. The maxima are read with
analyse_mode_order.maximum_orders(), which also writes them as tables.

Usage
-----
    python figure_mode_order.py
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from analysis.paired_comparison import paired_comparison
from analysis.paths import publish_figure
from analysis.vmle_selection import select_target_order
from analysis.viz.style import (
    box_legend_handles,
    stat_box,
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    label_panels,
    save_figure,
)

from analyse_mode_order import MIN_INTERVAL_GRID_POINTS, maximum_orders
from figure_second_order_mode_coupling import _difference

STUDY = Path(__file__).parent

RESULTS = STUDY / "results"
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}


def stability(table: pd.DataFrame, profiles: np.ndarray, kappas: np.ndarray) -> pd.DataFrame:
    """For every dataset and each order it reaches, the bandwidth kappa_M selected exactly as
    in the cohort scripts; orders without a stable interval are left out."""
    rows = []
    for row, order in zip(table.itertuples(), profiles, strict=True):
        scan = SimpleNamespace(kappas=kappas, order=order)
        for target in range(1, int(order.max()) + 1):
            selection = select_target_order(scan, target, MIN_INTERVAL_GRID_POINTS)
            if selection is None:
                continue
            rows.append({
                "subject": row.subject, "run": row.run, "condition": row.condition, "order": target,
                "kappa": selection.kappa,
            })
    return pd.DataFrame(rows)


def main() -> None:
    table, order_profiles, kappas, max_modes = maximum_orders()
    # Orders no dataset reaches are left off the bar charts.
    orders = np.arange(1, int(table["max_order"].max()) + 1)
    per_participant = table.groupby(["subject", "condition"])["max_order"].mean().unstack()
    comparison = paired_comparison(per_participant["rest"].to_numpy(), per_participant["movie"].to_numpy())
    comparison["q"] = comparison["p"]  # a single test, so nothing to correct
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
        fig = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 176), constrained_layout=True)
        outer_gs = fig.add_gridspec(4, 1, height_ratios=[0.06, 1.1, 1, 1], hspace=0.26)
        legend_axis = fig.add_subplot(outer_gs[0])
        legend_axis.axis("off")
        top_gs = outer_gs[1].subgridspec(1, 3, width_ratios=[2, 2, 0.55], wspace=0.08)
        bottom_gs = outer_gs[2].subgridspec(1, 2, wspace=0.1)
        stability_gs = outer_gs[3].subgridspec(1, 2, wspace=0.16)
        axes = [
            fig.add_subplot(top_gs[0, 0]),
            fig.add_subplot(top_gs[0, 1]),
            fig.add_subplot(top_gs[0, 2]),
            fig.add_subplot(bottom_gs[0, 0]),
            fig.add_subplot(bottom_gs[0, 1]),
            *(fig.add_subplot(stability_gs[0, column]) for column in range(2)),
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
        axes[0].margins(y=0.25)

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
        axes[1].margins(y=0.2)

        _difference(axes[2], per_participant, comparison)
        axes[2].set_ylabel("maximum order difference")

        legend_axis.legend(
            handles=[
                Patch(facecolor=CONDITION_COLORS["rest"], label="Rest (R)"),
                Patch(facecolor=CONDITION_COLORS["movie"], label="Movie (M)"),
                *box_legend_handles(),
            ],
            loc="center", ncol=4, frameon=False, handlelength=1.2, columnspacing=1.4,
        )

        condition_axes = {"rest": axes[3], "movie": axes[4]}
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
        axes[3].set_ylabel("maximum resolved order")
        colourbar = fig.colorbar(image, ax=[axes[3], axes[4]], pad=0.02, fraction=0.05)
        colourbar.set_label(
            "fraction resolving its maximum", rotation=270, labelpad=10
        )
        colourbar.ax.tick_params()

        # f: the share of datasets reaching each order that also have a stable interval for it;
        # g: the kappa_M selected from that interval, by target order.
        stable = stability(table, order_profiles, kappas)
        for offset, condition in zip((-1, 1), CONDITION_LABELS, strict=True):
            subset = stable[stable["condition"] == condition]
            selected = subset.groupby("order").size().reindex(orders, fill_value=0)
            percent = 100 * selected / condition_prevalence[condition]
            axes[5].plot(orders + offset * 0.08, percent, color=CONDITION_COLORS[condition], linewidth=0.9, marker="o", markersize=3)
            print(condition, percent.round(1).tolist())
            values = [subset.loc[subset["order"] == target, "kappa"].to_numpy() for target in orders]
            for target, target_values in zip(orders, values, strict=True):
                stat_box(axes[6], target + offset * 0.2, target_values, CONDITION_COLORS[condition], width=0.32)
        axes[5].set_xticks(orders)
        axes[5].set_ylim(95, 100.5)
        axes[5].set_xlabel("target order $M$")
        axes[5].set_ylabel("stable interval (% of datasets)")
        axes[5].set_title("Stability", fontsize=8, fontweight="bold")
        axes[6].set_xticks(orders, [str(target) for target in orders])
        axes[6].set_xlabel("target order $M$")
        axes[6].set_ylabel(r"selected $\kappa_M$")
        axes[6].set_title("Selected bandwidth", fontsize=8, fontweight="bold")

        label_panels(list(axes))
        combined_figure = RESULTS / "mode_order_combined.pdf"
        save_figure(fig, combined_figure)
        plt.close(fig)
    print(f"Saved {combined_figure}")
    publish_figure(combined_figure, "vmle_mode_order.pdf")


if __name__ == "__main__":
    main()
