"""Two-group k-means clustering of the 8 networks by their first-order coupling.

For each coupling measure (radius correlation, phase-locking) and condition (rest, movie),
each network's mean coupling with the first-order mode is averaged over participants and
runs, and the 8 values are split into two clusters (k-means, k=2, 1-D). A k=1..7 sweep
checks which k has the best silhouette score. figure_first_order_networks.py imports this
module for its network means, s.d. and k=2 clusters.

Reads results/first_order_coupling/dataset_network_coupling.csv, written by
compute_first_order_coupling.py. Prints each panel's network means, s.d., cluster labels and
silhouette scores, and writes results/first_order_clusters/clusters.csv and k_sweep.csv.

Usage
-----
    python analyse_first_order_clusters.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

HERE = Path(__file__).parent

SOURCE = HERE / "results" / "first_order_coupling" / "dataset_network_coupling.csv"
RESULTS = HERE / "results" / "first_order_clusters"

MEASURES = ["radius_correlation_mean", "phase_locking_mean"]
MEASURE_LABELS = {"radius_correlation_mean": "Radius correlation", "phase_locking_mean": "Phase-locking"}
CONDITIONS = ["rest", "movie"]
NETWORKS = ["SalVentAttn", "SomMot", "DorsAttn", "Vis", "Subcortex", "Cont", "Default", "Limbic"]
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
K_MAX = 7
SEED = 0


def network_means(dataset: pd.DataFrame, condition: str, measure: str) -> pd.Series:
    subset = dataset[dataset.condition == condition]
    return subset.groupby("network")[measure].mean().loc[NETWORKS]


def network_stds(dataset: pd.DataFrame, condition: str, measure: str) -> pd.Series:
    subset = dataset[dataset.condition == condition]
    return subset.groupby("network")[measure].std().loc[NETWORKS]


def cluster_k2(values: pd.Series, seed: int) -> tuple[pd.Series, pd.Series, float]:
    """k=2 k-means on the 8 networks' single coupling value. Cluster 0 is always the one
    with the lower mean value, so the colours mean the same in every panel."""
    features = values.to_numpy().reshape(-1, 1)
    raw_labels = KMeans(n_clusters=2, n_init=50, random_state=seed).fit_predict(features)
    silhouette = silhouette_samples(features, raw_labels)
    overall_silhouette = silhouette_score(features, raw_labels)

    mean_by_raw_label = {label: values.to_numpy()[raw_labels == label].mean() for label in (0, 1)}
    lower_label = min(mean_by_raw_label, key=mean_by_raw_label.get)
    labels = np.where(raw_labels == lower_label, 0, 1)
    return (
        pd.Series(labels, index=values.index, name="cluster"),
        pd.Series(silhouette, index=values.index, name="silhouette"),
        overall_silhouette,
    )


def k_sweep(values: pd.Series, k_max: int, seed: int) -> pd.DataFrame:
    features = values.to_numpy().reshape(-1, 1)
    rows = []
    for k in range(1, k_max + 1):
        kmeans = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(features)
        silhouette = silhouette_score(features, kmeans.labels_) if k >= 2 else float("nan")
        rows.append({"k": k, "inertia": kmeans.inertia_, "silhouette": silhouette})
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(SOURCE)

    cluster_rows = []
    sweep_rows = []
    for measure in MEASURES:
        for condition in CONDITIONS:
            means = network_means(dataset, condition, measure)
            stds = network_stds(dataset, condition, measure)
            labels, silhouette, overall = cluster_k2(means, SEED)
            curve = k_sweep(means, K_MAX, SEED)
            best_k = int(curve.loc[curve["silhouette"].idxmax(), "k"])

            print(f"\n--- {MEASURE_LABELS[measure]}, {condition} (k=2) ---")
            summary = pd.DataFrame({
                "mean": means.round(3), "sd": stds.round(3),
                "cluster": labels, "silhouette": silhouette.round(3),
            }).rename(index=NETWORK_FULL_NAME)
            print(summary.sort_values("mean").to_string())
            print(f"overall silhouette (k=2): {overall:.3f}")
            print(f"k-sweep silhouette-best: k={best_k} (silhouette={curve.loc[curve.k == best_k, 'silhouette'].iloc[0]:.3f}); "
                  f"k=2 silhouette={curve.loc[curve.k == 2, 'silhouette'].iloc[0]:.3f}")

            for network in NETWORKS:
                cluster_rows.append({
                    "measure": measure, "condition": condition, "network": network,
                    "mean": means[network], "sd": stds[network],
                    "cluster": int(labels[network]), "silhouette": float(silhouette[network]),
                })
            curve_labelled = curve.copy()
            curve_labelled.insert(0, "condition", condition)
            curve_labelled.insert(0, "measure", measure)
            sweep_rows.append(curve_labelled)

    cluster_table = pd.DataFrame(cluster_rows)
    cluster_output = RESULTS / "clusters.csv"
    cluster_table.to_csv(cluster_output, index=False)
    print(f"\nSaved {cluster_output}")

    sweep_table = pd.concat(sweep_rows, ignore_index=True)
    sweep_output = RESULTS / "k_sweep.csv"
    sweep_table.to_csv(sweep_output, index=False)
    print(f"Saved {sweep_output}")


if __name__ == "__main__":
    main()
