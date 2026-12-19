"""Shared by the two cluster-agreement figure scripts.

Each dataset's 8 networks are clustered on their own (k-means, k=2). As cluster labels are
arbitrary per dataset, agreement is measured pairwise: for every pair of networks, the
fraction of datasets in which the two share a cluster.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.networks import NETWORK_FULL_NAME, NETWORK_NUMBER, NETWORKS_NUMBERED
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

import combined_coupling as cc

CONDITIONS = ["rest", "movie"]
# Sensory/attention first, then subcortex, then transmodal, so the two groups show as blocks.
NETWORKS = ["SalVentAttn", "SomMot", "DorsAttn", "Vis", "Subcortex", "Cont", "Default", "Limbic"]
SENSORY = ["SalVentAttn", "SomMot", "DorsAttn", "Vis"]
TRANSMODAL = ["Cont", "Default", "Limbic"]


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

    return {
        "within_sensory": mean_of(combinations(SENSORY, 2)),
        "within_transmodal": mean_of(combinations(TRANSMODAL, 2)),
        "between_sensory_transmodal": mean_of((a, b) for a in SENSORY for b in TRANSMODAL),
        "subcortex_vs_sensory": mean_of(("Subcortex", n) for n in SENSORY),
        "subcortex_vs_transmodal": mean_of(("Subcortex", n) for n in TRANSMODAL),
    }


def membership(matrices: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """For each network, the mean fraction of datasets in which it shared a cluster with the
    sensory/attention networks (c1) and with the transmodal networks (c2), itself left out."""
    rows = []
    for (measure, condition), co_cluster in matrices.items():
        for network in NETWORKS:
            rows.append({
                "measure": measure, "condition": condition, "network": network,
                "c1": co_cluster.loc[network, [n for n in SENSORY if n != network]].mean(),
                "c2": co_cluster.loc[network, [n for n in TRANSMODAL if n != network]].mean(),
            })
    return pd.DataFrame(rows)


def plot_agreement_heatmaps(matrices: dict[tuple[str, str], pd.DataFrame], output: Path) -> None:
    """Heatmaps of the combined coupling's co-clustering matrix at rest and during the movie.
    Networks are identified by their number, with the network key as a footnote."""
    n_networks = len(NETWORKS)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            1, 2, figsize=figure_size(DOUBLE_COLUMN_MM, 92), constrained_layout=True,
            sharex=True, sharey=True, squeeze=False,
        )

        tick_labels = [str(NETWORK_NUMBER[network]) for network in NETWORKS]
        image = None
        for col, condition in enumerate(CONDITIONS):
            axis = axes[0, col]
            matrix = matrices[(cc.COUPLING, condition)]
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

        colourbar = figure.colorbar(
            image, ax=axes.ravel().tolist(), location="bottom", fraction=0.045, aspect=50, pad=0.02,
        )
        colourbar.ax.tick_params()
        colourbar.set_label("co-clustering fraction", labelpad=4)
        label_panels(list(axes.flatten()))

        # Bold column headers, placed from the axis boxes after layout, in a margin kept for them.
        figure.get_layout_engine().set(rect=(0, 0, 0.90, 0.95))
        figure.canvas.draw()
        for col, condition in enumerate(CONDITIONS):
            bbox = axes[0, col].get_position()
            centre_x = (bbox.x0 + bbox.x1) / 2
            figure.text(
                centre_x, bbox.y1 + 0.015, condition.title(),
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

        footnote(figure, [f"{NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)
    print(f"Saved {output}")


def run(order: int, source: Path, results: Path, dataset_labels: Callable[..., np.ndarray]) -> None:
    """Cluster every dataset with dataset_labels, print and save the co-clustering matrices,
    their summary and the cluster membership (CSV), and draw the paper figure."""
    name = {1: "first_order", 2: "second_order"}[order]
    results.mkdir(parents=True, exist_ok=True)
    dataset = cc.read_network_coupling(source, order)

    rows = []
    matrices = {}
    for measure in cc.MEASURES:
        for condition in CONDITIONS:
            all_labels = dataset_labels(dataset, condition, measure, seed=0)
            co_cluster = co_clustering_matrix(all_labels)
            summary = summarise(co_cluster)
            print(f"\n--- {measure}, {condition}: {len(all_labels)} datasets clustered ---")
            print(co_cluster.round(2).to_string())
            for key, value in summary.items():
                print(f"  {key}: {value:.3f}")
            co_cluster.to_csv(results / f"{measure}_{condition}_co_clustering.csv")
            rows.append({"measure": measure, "condition": condition, "n_datasets": len(all_labels), **summary})
            matrices[(measure, condition)] = co_cluster

    pd.DataFrame(rows).to_csv(results / "summary.csv", index=False)
    membership(matrices).to_csv(results / "cluster_membership.csv", index=False)
    print(f"\nSaved the co-clustering matrices, summary.csv and cluster_membership.csv to {results}")

    figure_path = results / f"{name}_cluster_agreement.pdf"
    plot_agreement_heatmaps(matrices, figure_path)
    publish_figure(figure_path, f"vmle_{name}_cluster_agreement.pdf")
