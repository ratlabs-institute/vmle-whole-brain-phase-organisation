"""Per-dataset clustering agreement of the networks, first-order representation.

Paper figure: vmle_first_order_cluster_agreement.pdf (Appendix D, first-order analysis).

Instead of averaging over participants and runs before clustering the 8 networks once,
this clusters each dataset's (one participant, one run) 8 networks separately by their
coupling with the first-order mode (k-means, k=2), then measures how often datasets agree
(cluster_agreement.py). Repeated for the three coupling measures and both conditions.

Reads results/first_order_coupling/dataset_network_coupling.csv. Prints each co-clustering
matrix and writes to results/first_order_cluster_agreement/ the matrices, their summary and
cluster_membership.csv (the fractions of the cluster-membership table in Appendix D), and
the heatmap figure.

Usage
-----
    python figure_first_order_cluster_agreement.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import cluster_agreement as agreement

HERE = Path(__file__).parent

SOURCE = HERE / "results" / "first_order_coupling" / "dataset_network_coupling.csv"
RESULTS = HERE / "results" / "first_order_cluster_agreement"


def dataset_labels(dataset: pd.DataFrame, condition: str, measure: str, seed: int) -> np.ndarray:
    """Cluster each dataset's own 8 networks into two groups by their coupling with the mode.

    Returns an (n_datasets, 8) array of labels, columns ordered as agreement.NETWORKS.
    Labels are arbitrary per row, so only same-or-different comparisons within a row mean
    anything.
    """
    subset = dataset[dataset.condition == condition]
    all_labels = []
    for _, group in subset.groupby(["subject", "run"]):
        values = group.set_index("network")[measure].reindex(agreement.NETWORKS)
        if values.isna().any():
            continue
        features = values.to_numpy().reshape(-1, 1)
        labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(features)
        all_labels.append(labels)
    return np.array(all_labels)


if __name__ == "__main__":
    agreement.run(1, SOURCE, RESULTS, dataset_labels)
