"""
Variance decomposition of the order parameter summary statistics, whole brain and per network.

Paper figure: order_parameter_variance.pdf (Appendix C).

For mean radius, radius s.d., mean frequency and frequency s.d., splits the variance across
runs into the fractions between participants, between conditions within a participant, and
between runs within a condition, for the whole brain (0) and each of the 8 networks
(numbered as in analysis.networks), as preprocessing_validation/figure_variance.py does for
the validation metrics. One panel per statistic; each bar segment is labelled with its
fraction and with that fraction times the total s.d., which is given above each bar. The
network key is a footnote at the bottom of the figure.

Reads results/whole_brain_per_run.csv and network_per_run_low.csv, written by
compute_order_parameter.py. Writes results/variance_decomposition_whole_brain.csv,
variance_decomposition_network.csv and variance_decomposition_network.pdf, and prints both
tables.

Usage
-----
    python figure_variance.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import networks as d
from analysis.paths import publish_figure
from analysis.variance import variance_decomposition
from analysis.viz.style import (
    DOUBLE_COLUMN_MM,
    STYLE,
    VARIANCE_COLORS,
    bar_number,
    figure_size,
    footnote,
    format_number,
    label_panels,
    save_figure,
)

LEVELS = ["subject", "condition", "run"]
LEVEL_NAMES = {"subject": "participant", "condition": "condition", "run": "run"}
COLORS = VARIANCE_COLORS  # participant, condition, run, bottom to top
METRICS = {
    "mean_radius": "mean radius",
    "std_radius": "radius s.d.",
    "mean_frequency_hz": "mean frequency (mHz)",
    "std_frequency_hz": "frequency s.d. (mHz)",
}
SCALES = {
    "mean_radius": 1,
    "std_radius": 1,
    "mean_frequency_hz": 1000,
    "std_frequency_hz": 1000,
}
RESULTS_DIR = Path(__file__).with_name("results")

# Larger labels than the shared STYLE, matching the other variance
# decomposition figures.
LARGE_LABEL_STYLE = {
    **STYLE,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}
NETWORK_FULL_NAME = {
    "Cont": "Control",
    "Default": "Default Mode",
    "DorsAttn": "Dorsal Attention",
    "Limbic": "Limbic",
    "SalVentAttn": "Salience/Ventral Attention",
    "SomMot": "Somatomotor",
    "Subcortex": "Subcortex",
    "Vis": "Visual",
}


def whole_brain_decomposition() -> pd.DataFrame:
    """Decompose the four whole-brain statistics."""
    table = pd.read_csv(RESULTS_DIR / "whole_brain_per_run.csv").copy()
    for metric, scale in SCALES.items():
        table[metric] = table[metric] * scale
    rows = [
        {
            "metric": metric,
            **variance_decomposition(table, metric),
            "total_sd": table[metric].std(),
        }
        for metric in METRICS
    ]
    return pd.DataFrame(rows)


def network_decomposition() -> pd.DataFrame:
    """Decompose the four statistics, separately for each network."""
    table = pd.read_csv(RESULTS_DIR / "network_per_run_low.csv").copy()
    for metric, scale in SCALES.items():
        table[metric] = table[metric] * scale
    rows = [
        {
            "network": network,
            "metric": metric,
            **variance_decomposition(group, metric),
            "total_sd": group[metric].std(),
        }
        for network, group in table.groupby("network", sort=False)
        for metric in METRICS
    ]
    return pd.DataFrame(rows)


def _stacked_bar(
    ax, labels, decomposition: pd.DataFrame, show_weighted: bool = False, large_text: bool = False,
) -> None:
    bottom = np.zeros(len(decomposition))
    total_sd = decomposition["total_sd"].to_numpy()
    # Two numbers per segment need the smallest size when nine bars share the width.
    bar_fontsize = (5 if len(labels) > 4 else 6) if show_weighted else 6
    sd_fontsize = 7 if large_text else 6
    for level, color in zip(LEVELS, COLORS, strict=True):
        heights = decomposition[level].to_numpy()
        ax.bar(labels, heights, bottom=bottom, color=color, width=0.9, label=LEVEL_NAMES[level])
        for x, (bottom_value, height) in enumerate(zip(bottom, heights, strict=True)):
            if show_weighted:
                text = f"{bar_number(height, decimals=2)} | {bar_number(height * total_sd[x])}"
            else:
                text = f"{bar_number(height, decimals=2)}"
            ax.text(
                x, bottom_value + height / 2, text,
                ha="center", va="center", color="#202020", fontsize=bar_fontsize,
            )
        bottom += heights
    for x, sd in enumerate(total_sd):
        ax.text(
            x, 1.04, format_number(sd),
            ha="center", va="bottom", fontsize=sd_fontsize, color="0.2",
        )
    ax.set_ylabel("fraction of variance")
    ax.set_ylim(0, 1.17)


def plot_network(whole_brain: pd.DataFrame, decomposition: pd.DataFrame) -> Path:
    """Stacked bar chart, one panel per metric: whole brain followed by the 8
    networks, ordered by number (0 = global, 1-8 the networks). The number
    key is a footnote at the bottom of the figure."""
    order = d.NETWORKS_NUMBERED
    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, axes = plt.subplots(
            len(METRICS), 1, figsize=figure_size(DOUBLE_COLUMN_MM, 44 * len(METRICS)),
            constrained_layout=True, sharex=True,
        )
        for row, metric in enumerate(METRICS):
            ax = axes[row]
            network_subset = (
                decomposition[decomposition.metric == metric]
                .set_index("network")
                .loc[order]
                .reset_index()
            )
            whole_brain_subset = whole_brain[whole_brain.metric == metric]
            subset = pd.concat([whole_brain_subset, network_subset], ignore_index=True)
            labels = ["0"] + [str(d.NETWORK_NUMBER[network]) for network in network_subset["network"]]
            _stacked_bar(ax, labels, subset, show_weighted=True, large_text=True)
            ax.set_title(METRICS[metric], loc="left")
            if row == len(METRICS) - 1:
                plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if row == 0:
                fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3, handlelength=1.2, frameon=False)
        label_panels(axes)


        output = RESULTS_DIR / "variance_decomposition_network.pdf"
        footnote(fig, ["0: Global"] + [f"{d.NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(fig, output)
        plt.close(fig)
    return output


def main() -> None:
    whole_brain = whole_brain_decomposition()
    whole_brain.to_csv(RESULTS_DIR / "variance_decomposition_whole_brain.csv", index=False)
    print(whole_brain.to_string(index=False))

    network = network_decomposition()
    network.to_csv(RESULTS_DIR / "variance_decomposition_network.csv", index=False)
    print(network.to_string(index=False))

    network_figure = plot_network(whole_brain, network)

    publish_figure(network_figure, "order_parameter_variance.pdf")


if __name__ == "__main__":
    main()
