"""Per-dataset clustering agreement of the networks, second-order representation.

Paper figure: vmle_second_order_cluster_agreement.pdf (Appendix D, second-order analysis).

Instead of averaging over participants and runs before clustering the 8 networks once,
this clusters each dataset's (one participant, one run) 8 networks separately by their
standardised (mode 1, mode 2) coupling (k-means, k=2), then measures how often datasets
agree. Since k-means labels are arbitrary per dataset, agreement is pairwise: for every
pair of networks, the fraction of datasets in which the two share a cluster. Repeated for the
three coupling measures (the combined coupling, radius correlation, phase-locking) and both conditions.

Reads results/second_order_coupling/mode_network_dataset.csv. Prints each co-clustering
matrix with the mean within- and between-group rates (sensory/attention, transmodal,
subcortex) and writes the matrices, their summary (CSV) and the heatmap figure to
results/second_order_cluster_agreement/.

Usage
-----
    python figure_second_order_cluster_agreement.py
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from analysis.paths import publish_figure
from analysis.viz.style import (
    white_text,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    footnote,
    label_panels,
    save_figure,
)

import analyse_second_order_clusters as d

import combined_coupling as cc

HERE = Path(__file__).parent

SOURCE = HERE / "results" / "second_order_coupling" / "mode_network_dataset.csv"
RESULTS = HERE / "results" / "second_order_cluster_agreement"
CONDITIONS = ["rest", "movie"]
MEASURES = cc.MEASURES
# The figure shows the combined coupling only; the tables also cover its two components.
PLOTTED = [cc.COUPLING]
MEASURE_LABELS = cc.LABELS
NETWORKS = ["SalVentAttn", "SomMot", "DorsAttn", "Vis", "Subcortex", "Cont", "Default", "Limbic"]
SENSORY = ["SalVentAttn", "SomMot", "DorsAttn", "Vis"]
TRANSMODAL = ["Cont", "Default", "Limbic"]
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


def dataset_labels(dataset: pd.DataFrame, condition: str, measure: str, seed: int) -> np.ndarray:
    """Cluster each (subject, run) dataset's own 8 networks into k=2 groups.

    Returns an (n_datasets, 8) array of cluster labels, columns ordered as
    NETWORKS. Labels are arbitrary per row (0/1 is not comparable across
    rows); only same/different-cluster comparisons within a row are
    meaningful.
    """
    subset = dataset[dataset.condition == condition]
    all_labels = []
    for _, group in subset.groupby(["subject", "run"]):
        wide = group.pivot_table(index="network", columns="mode", values=measure)
        if list(wide.index.sort_values()) != sorted(NETWORKS) or wide.isna().any().any():
            continue
        wide = wide.loc[NETWORKS]
        features = StandardScaler().fit_transform(wide.to_numpy())
        labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(features)
        all_labels.append(labels)
    return np.array(all_labels)


def co_clustering_matrix(all_labels: np.ndarray) -> pd.DataFrame:
    """Fraction of datasets in which each pair of networks shares a cluster."""
    n_networks = all_labels.shape[1]
    agreement = np.zeros((n_networks, n_networks))
    for i, j in combinations(range(n_networks), 2):
        same = (all_labels[:, i] == all_labels[:, j]).mean()
        agreement[i, j] = agreement[j, i] = same
    np.fill_diagonal(agreement, 1.0)
    return pd.DataFrame(agreement, index=NETWORKS, columns=NETWORKS)


def summarise(co_cluster: pd.DataFrame) -> dict[str, float]:
    """Mean co-clustering rate within each a priori group versus between them."""
    def mean_of(pairs):
        values = [co_cluster.loc[a, b] for a, b in pairs]
        return float(np.mean(values)) if values else float("nan")

    within_sensory = mean_of(combinations(SENSORY, 2))
    within_transmodal = mean_of(combinations(TRANSMODAL, 2))
    between = mean_of((a, b) for a in SENSORY for b in TRANSMODAL)
    subcortex_vs_sensory = mean_of((("Subcortex", n) for n in SENSORY))
    subcortex_vs_transmodal = mean_of((("Subcortex", n) for n in TRANSMODAL))
    return {
        "within_sensory": within_sensory,
        "within_transmodal": within_transmodal,
        "between_sensory_transmodal": between,
        "subcortex_vs_sensory": subcortex_vs_sensory,
        "subcortex_vs_transmodal": subcortex_vs_transmodal,
    }


def plot_agreement_heatmaps(matrices: dict[tuple[str, str], pd.DataFrame]) -> Path:
    """Heatmaps (plotted measure x condition) of the co-clustering matrix, with networks
    ordered sensory/attention, subcortex, transmodal so the two-block structure is
    visible. Networks are identified by their number, with the network key as a
    one-line footnote at the bottom."""
    n_networks = len(NETWORKS)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(PLOTTED), 2, figsize=figure_size(DOUBLE_COLUMN_MM, 92 * len(PLOTTED)), constrained_layout=True,
            sharex=True, sharey=True, squeeze=False,
        )

        tick_labels = [str(d.NETWORK_NUMBER[network]) for network in NETWORKS]
        image = None
        for row, measure in enumerate(PLOTTED):
            for col, condition in enumerate(CONDITIONS):
                axis = axes[row, col]
                matrix = matrices[(measure, condition)]
                image = axis.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
                for r in range(n_networks):
                    for c in range(n_networks):
                        value = matrix.iloc[r, c]
                        axis.text(
                            c, r, f"{value:.2f}", ha="center", va="center", fontsize=5,
                            **white_text(),
                        )
                for boundary in (3.5, 4.5):
                    axis.axhline(boundary, color="white", linewidth=1.1)
                    axis.axvline(boundary, color="white", linewidth=1.1)
                axis.set_xticks(range(n_networks), tick_labels, fontsize=6)
                axis.set_yticks(range(n_networks), tick_labels, fontsize=6)
                if col != 0:
                    plt.setp(axis.get_yticklabels(), visible=False)
                if row != len(PLOTTED) - 1:
                    plt.setp(axis.get_xticklabels(), visible=False)

        colourbar = figure.colorbar(
            image, ax=axes.ravel().tolist(), location="bottom", fraction=0.045, aspect=50, pad=0.02,
        )
        colourbar.ax.tick_params()
        colourbar.set_label("co-clustering fraction", labelpad=4)
        label_panels(list(axes.flatten()))

        # Bold column headers (Rest/Movie) and row headers (measures, on the
        # right), placed from the axis boxes after layout, in a top/right
        # margin reserved for them.
        figure.get_layout_engine().set(rect=(0, 0, 0.90, 0.95))
        figure.canvas.draw()
        for col, condition in enumerate(CONDITIONS):
            bbox = axes[0, col].get_position()
            centre_x = (bbox.x0 + bbox.x1) / 2
            figure.text(
                centre_x, bbox.y1 + 0.015, condition.title(),
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )
        for row, measure in enumerate(PLOTTED if len(PLOTTED) > 1 else []):
            bbox = axes[row, 1].get_position()
            centre_y = (bbox.y0 + bbox.y1) / 2
            figure.text(
                bbox.x1 + 0.015, centre_y, MEASURE_LABELS[measure],
                rotation=270, ha="left", va="center", fontsize=8, fontweight="bold",
            )

        output = RESULTS / "second_order_cluster_agreement.pdf"
        footnote(figure, [f"{d.NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)
    print(f"Saved {output}")
    return output


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = cc.read_network_coupling(SOURCE, 2)

    rows = []
    matrices = {}
    for measure in MEASURES:
        for condition in CONDITIONS:
            all_labels = dataset_labels(dataset, condition, measure, seed=0)
            co_cluster = co_clustering_matrix(all_labels)
            summary = summarise(co_cluster)
            print(f"\n--- {measure}, {condition}: {len(all_labels)} datasets clustered ---")
            print(co_cluster.round(2).to_string())
            for key, value in summary.items():
                print(f"  {key}: {value:.3f}")
            co_cluster.to_csv(RESULTS / f"{measure}_{condition}_co_clustering.csv")
            rows.append({"measure": measure, "condition": condition, "n_datasets": len(all_labels), **summary})
            matrices[(measure, condition)] = co_cluster

    summary_table = pd.DataFrame(rows)
    output = RESULTS / "summary.csv"
    summary_table.to_csv(output, index=False)
    print(f"\nSaved {output}")

    figure_path = plot_agreement_heatmaps(matrices)
    publish_figure(figure_path, "vmle_second_order_cluster_agreement.pdf")


if __name__ == "__main__":
    main()
