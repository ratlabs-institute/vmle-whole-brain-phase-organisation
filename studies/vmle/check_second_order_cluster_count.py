"""Check of the k=2 choice for clustering the networks by their second-order coupling.

For each coupling measure and condition, sweeps k=1..7 on the 8 standardised network-mean
(mode 1, mode 2) points that analyse_second_order_clusters.py clusters, reporting the
silhouette score and the gap statistic, and repeats the silhouette sweep separately on each
(participant, run) dataset's own 8 networks.

Reads results/second_order_coupling/mode_network_dataset.csv, written by
compute_second_order_coupling.py. Prints the sweeps and writes sweep.csv,
per_dataset_sweep.csv, one gap_statistic_<measure>_<condition>.csv per panel and the LaTeX
table second_order_cluster_count_table.tex (Appendix D, Second-Order Analysis) to
results/second_order_cluster_count/.

Usage
-----
    python check_second_order_cluster_count.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import combined_coupling as cc

HERE = Path(__file__).parent
SOURCE = HERE / "results" / "second_order_coupling" / "mode_network_dataset.csv"
RESULTS = HERE / "results" / "second_order_cluster_count"
MEASURES = cc.MEASURES
MEASURE_LABELS = cc.SHORT_LABELS
CONDITIONS = ["rest", "movie"]
NETWORKS = ["SalVentAttn", "SomMot", "DorsAttn", "Vis", "Subcortex", "Cont", "Default", "Limbic"]
K_MAX = 7
SEED = 0
N_REFERENCE = 500


def network_points(dataset: pd.DataFrame, condition: str, measure: str) -> pd.DataFrame:
    """One row per network: its mean mode 1 and mode 2 value for this
    measure, pooled across participants and eligible runs -- the exact
    points analyse_second_order_clusters.py clusters."""
    subset = dataset[dataset.condition == condition]
    wide = subset.groupby(["network", "mode"])[measure].mean().unstack("mode")
    return wide.rename(columns={1: "mode_1", 2: "mode_2"})


def sweep(points: pd.DataFrame, k_max: int, seed: int) -> pd.DataFrame:
    features = StandardScaler().fit_transform(points.to_numpy())
    rows = []
    for k in range(1, k_max + 1):
        kmeans = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(features)
        silhouette = silhouette_score(features, kmeans.labels_) if k >= 2 else float("nan")
        rows.append({"k": k, "inertia": kmeans.inertia_, "silhouette": silhouette})
    return pd.DataFrame(rows)


def gap_statistic(
    features: np.ndarray, real_curve: pd.DataFrame, k_max: int, n_reference: int, seed: int
) -> pd.DataFrame:
    """Tibshirani et al. (2001) gap statistic for the standardised (mode 1,
    mode 2) feature space, checking whether k=2 reduces within-cluster
    dispersion more than expected under a null with no cluster structure at
    all (k=1), which silhouette cannot address since it has no value there.
    Reference datasets are drawn uniformly over each standardised
    dimension's own range, independently; the statistic compares the real
    log-inertia at each k against the mean log-inertia of these references,
    and the standard decision rule picks the smallest k whose gap is within
    one reference standard error of the next k's gap."""
    rng = np.random.default_rng(seed)
    low = features.min(axis=0)
    high = features.max(axis=0)
    n_points, n_dims = features.shape
    reference_log_inertia = np.zeros((n_reference, k_max))
    for b in range(n_reference):
        reference = rng.uniform(low, high, size=(n_points, n_dims))
        for k in range(1, k_max + 1):
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(reference)
            reference_log_inertia[b, k - 1] = np.log(kmeans.inertia_)

    reference_mean = reference_log_inertia.mean(axis=0)
    reference_sd = reference_log_inertia.std(axis=0, ddof=1)
    standard_error = reference_sd * np.sqrt(1 + 1 / n_reference)
    real_log_inertia = np.log(real_curve.sort_values("k")["inertia"].to_numpy())
    gap = reference_mean - real_log_inertia
    return pd.DataFrame(
        {
            "k": np.arange(1, k_max + 1),
            "gap": gap,
            "standard_error": standard_error,
        }
    )


def gap_best_k(gap_table: pd.DataFrame) -> int:
    """Smallest k such that gap(k) >= gap(k+1) - se(k+1); falls back to the
    largest k evaluated if the criterion is never satisfied."""
    sorted_table = gap_table.sort_values("k").reset_index(drop=True)
    for i in range(len(sorted_table) - 1):
        gap_k = sorted_table.loc[i, "gap"]
        gap_next = sorted_table.loc[i + 1, "gap"]
        se_next = sorted_table.loc[i + 1, "standard_error"]
        if gap_k >= gap_next - se_next:
            return int(sorted_table.loc[i, "k"])
    return int(sorted_table.loc[len(sorted_table) - 1, "k"])


def per_dataset_sweep(dataset: pd.DataFrame, condition: str, measure: str, k_max: int, seed: int) -> pd.DataFrame:
    """Repeat the k-means sweep separately on each (participant, run) dataset's own 8
    networks, the per-dataset data of figure_second_order_cluster_agreement.py. Returns one row per
    (dataset, k) with that dataset's silhouette score."""
    subset = dataset[dataset.condition == condition]
    rows = []
    for _, group in subset.groupby(["subject", "run"]):
        wide = group.pivot_table(index="network", columns="mode", values=measure)
        if list(wide.index.sort_values()) != sorted(NETWORKS) or wide.isna().any().any():
            continue
        wide = wide.loc[NETWORKS]
        features = StandardScaler().fit_transform(wide.to_numpy())
        for k in range(2, k_max + 1):
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(features)
            silhouette = silhouette_score(features, kmeans.labels_)
            rows.append({"k": k, "silhouette": silhouette})
    return pd.DataFrame(rows)


def build_table(
    curves: dict[tuple[str, str], pd.DataFrame],
    per_dataset: dict[tuple[str, str], pd.DataFrame],
) -> str:
    """LaTeX table with a block for the sweep on the 8 cohort-mean points and a block for
    the per-dataset sweep, reported as mean +/- s.d. across datasets."""
    columns = [(measure, condition) for measure in MEASURES for condition in CONDITIONS]
    best_pooled_k = {
        key: int(curve.loc[curve["silhouette"].idxmax(), "k"]) for key, curve in curves.items()
    }
    best_per_dataset_k = {
        key: int(frame.groupby("k")["silhouette"].mean().idxmax()) for key, frame in per_dataset.items()
    }

    pooled_rows = []
    for k in range(2, K_MAX + 1):
        cells = []
        for key in columns:
            value = curves[key].loc[curves[key]["k"] == k, "silhouette"].iloc[0]
            text = f"{value:.3f}"
            cells.append(f"\\textbf{{{text}}}" if k == best_pooled_k[key] else text)
        pooled_rows.append(f"{k} & " + " & ".join(cells) + " \\\\")

    per_dataset_rows = []
    for k in range(2, K_MAX + 1):
        cells = []
        for key in columns:
            values = per_dataset[key].loc[per_dataset[key]["k"] == k, "silhouette"]
            text = f"{values.mean():.2f}$\\pm${values.std():.2f}"
            cells.append(f"\\textbf{{{text}}}" if k == best_per_dataset_k[key] else text)
        per_dataset_rows.append(f"{k} & " + " & ".join(cells) + " \\\\")

    measure_header = " & ".join(f"\\multicolumn{{2}}{{c}}{{{MEASURE_LABELS[measure]}}}" for measure in MEASURES)
    condition_header = " & ".join(condition.title() for _, condition in columns)
    n_columns = 1 + len(columns)
    column_spec = "l" + "@{\\hspace{16pt}}".join("r@{\\hspace{4pt}}r" for _ in MEASURES)
    cmidrules = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MEASURES)))
    return (
        "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
        f"\\begin{{tabular}}{{{column_spec}}}\n\\toprule\n"
        f"$k$ & {measure_header} \\\\\n"
        f"{cmidrules}\n"
        f" & {condition_header} \\\\\n\\midrule\n"
        f"\\multicolumn{{{n_columns}}}{{l}}{{\\textit{{Pooled (cohort-mean)}}}} \\\\\n"
        "\\midrule\n"
        f"{chr(10).join(pooled_rows)}\n"
        "\\midrule\n"
        f"\\multicolumn{{{n_columns}}}{{l}}{{\\textit{{Per-dataset (mean $\\pm$ s.d.)}}}} \\\\\n"
        "\\midrule\n"
        f"{chr(10).join(per_dataset_rows)}\n"
        "\\bottomrule\n\\end{tabular}\n"
        "\\caption{"
        "Silhouette score for $k$-means clustering of the 8 network-mean (mode 1, mode 2) points "
        "(Figure~\\ref{fig:vmle-second-order-networks}), swept over $k=2$--$7$ for each coupling "
        "measure and condition ($k=1$ is omitted, as silhouette is undefined for a single cluster). "
        "The pooled block clusters the single cohort-mean point set, as in the main analysis; the "
        "per-dataset block repeats the same sweep separately on each individual (participant, run) "
        "dataset's own 8 networks, reported as the mean $\\pm$ s.d. across datasets. "
        "The silhouette-best $k$ in each column is shown in bold; $k=2$ is silhouette-best throughout, "
        "in both the pooled and per-dataset sense."
        "} \\label{tab:vmle-second_order-cluster-k-sweep}\n\\end{table}"
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = cc.read_network_coupling(SOURCE, 2)

    all_rows = []
    curves = {}
    per_dataset = {}
    for measure in MEASURES:
        for condition in CONDITIONS:
            points = network_points(dataset, condition, measure)
            curve = sweep(points, K_MAX, SEED)
            curves[(measure, condition)] = curve
            curve_labelled = curve.copy()
            curve_labelled.insert(0, "condition", condition)
            curve_labelled.insert(0, "measure", measure)
            all_rows.append(curve_labelled)
            best_k = int(curve.loc[curve["silhouette"].idxmax(), "k"])
            k2_silhouette = curve.loc[curve["k"] == 2, "silhouette"].iloc[0]
            best_silhouette = curve.loc[curve["k"] == best_k, "silhouette"].iloc[0]
            print(f"\n--- {measure}, {condition} (n=8 networks) ---")
            print(curve.round(4).to_string(index=False))
            print(f"silhouette-best k: {best_k} (silhouette={best_silhouette:.4f}); k=2 silhouette={k2_silhouette:.4f}")

            features = StandardScaler().fit_transform(points.to_numpy())
            gap_table = gap_statistic(features, curve, K_MAX, N_REFERENCE, SEED)
            gap_table_output = RESULTS / f"gap_statistic_{measure}_{condition}.csv"
            gap_table.to_csv(gap_table_output, index=False)
            gap_k = gap_best_k(gap_table)
            print(gap_table.round(4).to_string(index=False))
            print(f"gap-statistic-best k: {gap_k} (saved {gap_table_output.name})")

            per_dataset_curve = per_dataset_sweep(dataset, condition, measure, K_MAX, SEED)
            per_dataset[(measure, condition)] = per_dataset_curve
            n_datasets = per_dataset_curve.loc[per_dataset_curve["k"] == 2, "k"].size
            summary = per_dataset_curve.groupby("k")["silhouette"].agg(["mean", "std"])
            print(f"per-dataset silhouette (n={n_datasets} datasets):")
            print(summary.round(4).to_string())

    table = pd.concat(all_rows, ignore_index=True)
    output = RESULTS / "sweep.csv"
    table.to_csv(output, index=False)
    print(f"\nSaved {output}")

    per_dataset_table = pd.concat(
        [
            frame.assign(measure=measure, condition=condition)
            for (measure, condition), frame in per_dataset.items()
        ],
        ignore_index=True,
    )
    per_dataset_output = RESULTS / "per_dataset_sweep.csv"
    per_dataset_table.to_csv(per_dataset_output, index=False)
    print(f"Saved {per_dataset_output}")

    tex_table = build_table(curves, per_dataset)
    (RESULTS / "second_order_cluster_count_table.tex").write_text(tex_table)


if __name__ == "__main__":
    main()
