"""Per-dataset clustering agreement of the networks, second-order representation.

Paper figure: vmle_second_order_cluster_agreement.pdf (Appendix D, second-order analysis).

Instead of averaging over participants and runs before clustering the 8 networks once,
this clusters each dataset's (one participant, one run) 8 networks separately by their
standardised (mode 1, mode 2) coupling (k-means, k=2), then measures how often datasets
agree (cluster_agreement.py). Repeated for the three coupling measures and both conditions.

Reads results/second_order_coupling/mode_network_dataset.csv. Prints each co-clustering
matrix and writes to results/second_order_cluster_agreement/ the matrices, their summary and
cluster_membership.csv (the fractions of the cluster-membership table in Appendix D), and
the heatmap figure.

Usage
-----
    python figure_second_order_cluster_agreement.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import cluster_agreement as agreement

HERE = Path(__file__).parent

SOURCE = HERE / "results" / "second_order_coupling" / "mode_network_dataset.csv"
RESULTS = HERE / "results" / "second_order_cluster_agreement"


def dataset_labels(dataset: pd.DataFrame, condition: str, measure: str, seed: int) -> np.ndarray:
    """Cluster each dataset's own 8 networks into two groups by their coupling with both modes.

    Returns an (n_datasets, 8) array of labels, columns ordered as agreement.NETWORKS.
    Labels are arbitrary per row, so only same-or-different comparisons within a row mean
    anything.
    """
    subset = dataset[dataset.condition == condition]
    all_labels = []
    for _, group in subset.groupby(["subject", "run"]):
        wide = group.pivot_table(index="network", columns="mode", values=measure)
        if list(wide.index.sort_values()) != sorted(agreement.NETWORKS) or wide.isna().any().any():
            continue
        wide = wide.loc[agreement.NETWORKS]
        features = StandardScaler().fit_transform(wide.to_numpy())
        labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(features)
        all_labels.append(labels)
    return np.array(all_labels)


if __name__ == "__main__":
    agreement.run(2, SOURCE, RESULTS, dataset_labels)
