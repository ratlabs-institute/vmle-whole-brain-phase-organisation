"""Variance decomposition of the first-order mode's statistics.

Paper figures: vmle_first_order_variance_whole_brain.pdf and
vmle_first_order_variance_networks.pdf (Appendix D, first-order analysis).

Splits the variance of each statistic into participant, condition (within participant)
and run (within condition) fractions, as order_parameter/figure_variance.py does for the
order parameter. The whole-brain figure covers the first-order mode's mean radius, radius
s.d., mean frequency and frequency s.d.; the network figure covers its coupling (the combined
coupling, radius correlation, phase-locking) with the global order parameter (ID 0) and with each network's
order parameter. Each segment shows its fraction and that fraction times the total s.d.,
which is printed above each bar.

Reads first_order_cohort/dataset_metrics.csv, first_order_cohort/run_comparison.csv and
first_order_coupling/dataset_network_coupling.csv; prints the decompositions and saves
them as CSV in results/first_order_variance/.

Usage
-----
    python figure_first_order_variance.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.paths import publish_figure
from analysis.variance import variance_decomposition
from analysis.viz.style import (
    white_text,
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

import analyse_second_order_clusters as d
import combined_coupling as cc

HERE = Path(__file__).parent

NETWORK_FULL_NAME = {
    "Cont": "Control",
    "Default": "Default mode",
    "DorsAttn": "Dorsal attention",
    "Limbic": "Limbic",
    "SalVentAttn": "Salience/ventral attention",
    "SomMot": "Somatomotor",
    "Subcortex": "Subcortex",
    "Vis": "Visual",
}
LEVELS = ["subject", "condition", "run"]
LEVEL_NAMES = {"subject": "participant", "condition": "condition", "run": "run"}
COLORS = VARIANCE_COLORS  # participant, condition, run (sky blue, yellow, reddish purple; bottom to top)
WHOLE_BRAIN_METRICS = {
    "vmle_mean_radius": "mean radius",
    "vmle_std_radius": "radius s.d.",
    "vmle_mean_frequency_hz": "mean frequency (mHz)",
    "vmle_std_frequency_hz": "frequency s.d. (mHz)",
}
# Frequencies are stored in Hz and shown in mHz (fractions are scale-invariant),
# so the weighted-s.d. labels fit the bar width.
WHOLE_BRAIN_SCALES = {"vmle_mean_frequency_hz": 1000, "vmle_std_frequency_hz": 1000}
NETWORK_METRICS = {measure: label.lower() for measure, label in cc.LABELS.items()}
WHOLE_BRAIN_SOURCE = HERE / "results" / "first_order_cohort" / "dataset_metrics.csv"
WHOLE_BRAIN_COUPLING_SOURCE = HERE / "results" / "first_order_cohort" / "run_comparison.csv"
NETWORK_SOURCE = HERE / "results" / "first_order_coupling" / "dataset_network_coupling.csv"
RESULTS_DIR = HERE / "results" / "first_order_variance"

# These figures are only a handful of bars across the full document width, so
# their labels and legend can run larger than the shared default STYLE
# without crowding the plot, matching order_parameter/figure_variance.py.
LARGE_LABEL_STYLE = {
    **STYLE,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}


def whole_brain_decomposition() -> pd.DataFrame:
    table = pd.read_csv(WHOLE_BRAIN_SOURCE, dtype={"subject": str}).copy()
    for metric, scale in WHOLE_BRAIN_SCALES.items():
        table[metric] = table[metric] * scale
    rows = [
        {"metric": metric, **variance_decomposition(table, metric)}
        for metric in WHOLE_BRAIN_METRICS
    ]
    return pd.DataFrame(rows)


def whole_brain_coupling_decomposition() -> pd.DataFrame:
    """Decompose the first-order mode's own coupling with the whole-brain order
    parameter, to sit alongside the per-network coupling as a reference
    column."""
    table = pd.read_csv(WHOLE_BRAIN_COUPLING_SOURCE, dtype={"subject": str})
    table = table.rename(columns={"phase_locking_1_1_mean": "phase_locking_mean"})
    table = cc.add_coupling(table, "Global", 1)
    rows = [
        {"metric": metric, **variance_decomposition(table, metric)}
        for metric in NETWORK_METRICS
    ]
    return pd.DataFrame(rows)


def network_decomposition() -> pd.DataFrame:
    table = cc.add_coupling(pd.read_csv(NETWORK_SOURCE, dtype={"subject": str}), "network", 1)
    rows = [
        {
            "network": network,
            "metric": metric,
            **variance_decomposition(group, metric),
        }
        for network, group in table.groupby("network", sort=False)
        for metric in NETWORK_METRICS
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
            text = f"{bar_number(height, decimals=2)} | {bar_number(np.sqrt(height) * total_sd[x])}" if show_weighted else f"{bar_number(height, decimals=2)}"
            ax.text(x, bottom_value + height / 2, text, ha="center", va="center", gid="segment", **white_text(), fontsize=bar_fontsize)
        bottom += heights
    for x, sd in enumerate(total_sd):
        ax.text(x, 1.04, format_number(sd), ha="center", va="bottom", fontsize=sd_fontsize, color="0.2")
    ax.set_ylabel("fraction of variance")
    ax.set_ylim(0, 1.17)


def plot_whole_brain(decomposition: pd.DataFrame) -> Path:
    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, ax = plt.subplots(figsize=figure_size(DOUBLE_COLUMN_MM, 80), constrained_layout=True)
        labels = [WHOLE_BRAIN_METRICS[metric] for metric in decomposition.metric]
        _stacked_bar(ax, labels, decomposition, show_weighted=True, large_text=True)
        fig.legend(loc="outside upper center", ncol=3, handlelength=1.2, frameon=False)
        output = RESULTS_DIR / "first_order_variance_decomposition_whole_brain.pdf"
        save_figure(fig, output)
        plt.close(fig)
    return output


def plot_network(whole_brain_coupling: pd.DataFrame, decomposition: pd.DataFrame) -> Path:
    """Networks are identified and ordered by their number (0 = global, 1-8 the
    networks), with the network key as a one-line footnote at the bottom."""
    order = d.NETWORKS_NUMBERED
    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, axes = plt.subplots(
            len(NETWORK_METRICS), 1, figsize=figure_size(DOUBLE_COLUMN_MM, 64 * len(NETWORK_METRICS)),
            constrained_layout=True, sharex=True,
        )
        for row, metric in enumerate(NETWORK_METRICS):
            ax = axes[row]
            network_subset = decomposition[decomposition.metric == metric].set_index("network").loc[order].reset_index()
            whole_brain_subset = whole_brain_coupling[whole_brain_coupling.metric == metric]
            subset = pd.concat([whole_brain_subset, network_subset], ignore_index=True)
            labels = ["0"] + [str(d.NETWORK_NUMBER[network]) for network in network_subset["network"]]
            _stacked_bar(ax, labels, subset, show_weighted=True, large_text=True)
            ax.set_title(NETWORK_METRICS[metric], loc="left")
            if row == len(NETWORK_METRICS) - 1:
                plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if row == 0:
                fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3, handlelength=1.2, frameon=False)
        label_panels(axes)


        output = RESULTS_DIR / "first_order_variance_decomposition_network.pdf"
        footnote(fig, ["0: Global"] + [f"{d.NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(fig, output)
        plt.close(fig)
    return output


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    whole_brain = whole_brain_decomposition()
    whole_brain.to_csv(RESULTS_DIR / "variance_decomposition_whole_brain.csv", index=False)
    print(whole_brain.to_string(index=False))

    whole_brain_coupling = whole_brain_coupling_decomposition()
    whole_brain_coupling.to_csv(RESULTS_DIR / "variance_decomposition_whole_brain_coupling.csv", index=False)
    print(whole_brain_coupling.to_string(index=False))

    network = network_decomposition()
    network.to_csv(RESULTS_DIR / "variance_decomposition_network.csv", index=False)
    print(network.to_string(index=False))

    whole_brain_figure = plot_whole_brain(whole_brain)
    network_figure = plot_network(whole_brain_coupling, network)

    publish_figure(whole_brain_figure, "vmle_first_order_variance_whole_brain.pdf")
    publish_figure(network_figure, "vmle_first_order_variance_networks.pdf")


if __name__ == "__main__":
    main()
