"""Two-group k-means clustering of the 8 networks by their coupling with the two second-order modes.

For each coupling measure (radius correlation, phase-locking) and condition (rest, movie),
each network's mean coupling with mode 1 and with mode 2 is averaged over participants and
runs, and the 8 (mode 1, mode 2) points are split into two clusters (k-means, k=2, on
standardised coordinates). Cluster 0 is always the one with the lower mean mode 2 value.

figure_second_order_networks.py and the other vMLE figure scripts import this module for the
network means and clustering, the network numbering, the two cluster colour maps
(CLUSTER_CMAPS), the cluster hulls and the inset-table helpers.

Reads results/second_order_coupling/mode_network_dataset.csv, written by
compute_second_order_coupling.py. Prints each panel's cluster labels and silhouette scores,
and writes the values as a LaTeX table to
results/second_order_clusters/second_order_clusters_table.tex (Appendix D, Second-Order
Analysis).

Usage
-----
    python analyse_second_order_clusters.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler

from analysis.networks import NETWORK_FULL_NAME, NETWORK_NUMBER, NETWORKS_NUMBERED

HERE = Path(__file__).parent

SOURCE = HERE / "results" / "second_order_coupling" / "mode_network_dataset.csv"
RESULTS = HERE / "results" / "second_order_clusters"
CONDITIONS = ["rest", "movie"]
MEASURES = ["radius_correlation_mean", "phase_locking_mean"]
BLOCK_MEASURE_LABELS = {"radius_correlation_mean": "Radius correlation", "phase_locking_mean": "Phase-locking (PLV)"}
CLUSTER_CMAPS = (
    mcolors.LinearSegmentedColormap.from_list("cluster0", ["#FBF3D0", "#D9A441"]),  # soft yellow
    mcolors.LinearSegmentedColormap.from_list("cluster1", ["#DCEAF5", "#4A7FB5"]),  # soft blue
)


def network_means(dataset: pd.DataFrame, condition: str, mode: int, measure: str) -> pd.Series:
    subset = dataset[(dataset.condition == condition) & (dataset["mode"] == mode)]
    return subset.groupby("network")[measure].mean()


def network_stds(dataset: pd.DataFrame, condition: str, mode: int, measure: str) -> pd.Series:
    """Standard deviation, across datasets (participants and eligible runs),
    of the same per-network mean that network_means() averages -- the spread
    each mean point is summarising, not the within-dataset temporal spread."""
    subset = dataset[(dataset.condition == condition) & (dataset["mode"] == mode)]
    return subset.groupby("network")[measure].std()


def cluster_networks(mode1: pd.Series, mode2: pd.Series, seed: int) -> tuple[pd.Series, pd.Series]:
    """k=2 k-means on standardised (mode 1, mode 2) network coordinates.

    Returns each network's cluster label (0 or 1, reassigned so cluster 0 is
    always the one with the lower mean mode 1 coupling, as in the first-order
    clustering, so a colour means the same group in every figure) and its
    silhouette score (how clearly it belongs to that cluster: near 1 is
    unambiguous, near or below 0 means it sits on the boundary between the two
    clusters).
    """
    networks = mode1.index.tolist()
    points = np.column_stack([mode1.to_numpy(), mode2.loc[networks].to_numpy()])
    features = StandardScaler().fit_transform(points)
    raw_labels = KMeans(n_clusters=2, n_init=50, random_state=seed).fit_predict(features)
    silhouette = silhouette_samples(features, raw_labels)

    mode1_by_raw_label = {label: mode1.to_numpy()[raw_labels == label].mean() for label in (0, 1)}
    lower_label = min(mode1_by_raw_label, key=mode1_by_raw_label.get)
    labels = np.where(raw_labels == lower_label, 0, 1)
    return pd.Series(labels, index=networks, name="cluster"), pd.Series(silhouette, index=networks, name="silhouette")


def rounded_hull(vertices: np.ndarray, radius: float, arc_points: int = 16) -> np.ndarray:
    """Return a rounded-corner outline around a convex polygon: each edge offset outward by
    radius and each corner replaced by a circular arc (a round-join buffer)."""
    vertices = np.asarray(vertices, dtype=float)
    signed_area = np.sum(
        vertices[:, 0] * np.roll(vertices[:, 1], -1) - np.roll(vertices[:, 0], -1) * vertices[:, 1]
    )
    if signed_area < 0:
        vertices = vertices[::-1]
    n = len(vertices)

    normals = []
    for i in range(n):
        edge = vertices[(i + 1) % n] - vertices[i]
        edge = edge / np.linalg.norm(edge)
        normals.append(np.array([edge[1], -edge[0]]))

    outline = []
    for i in range(n):
        start = vertices[i] + radius * normals[i]
        end = vertices[(i + 1) % n] + radius * normals[i]
        outline.append(start)
        outline.append(end)
        angle_from = np.arctan2(*normals[i][::-1])
        angle_to = np.arctan2(*normals[(i + 1) % n][::-1])
        while angle_to < angle_from:
            angle_to += 2 * np.pi
        angles = np.linspace(angle_from, angle_to, arc_points)
        arc = vertices[(i + 1) % n] + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        outline.extend(arc)
    return np.array(outline)


def draw_cluster_hull(axis, mode1: pd.Series, mode2: pd.Series, members: list[str], colour: str, round_radius: float) -> None:
    """Shade a smoothed, rounded-corner hull around a cluster's members."""
    points = np.column_stack([mode1.loc[members].to_numpy(), mode2.loc[members].to_numpy()])
    if len(members) >= 3:
        hull_vertices = points[ConvexHull(points).vertices]
        outline = rounded_hull(hull_vertices, round_radius)
    else:
        centroid = points.mean(axis=0)
        outline = rounded_hull(centroid + (points - centroid) * 1.001, round_radius) if len(members) == 2 else points
    axis.add_patch(Polygon(outline, closed=True, facecolor=colour, alpha=0.12, edgecolor="none", zorder=0))


def fmt_compact(value: float) -> str:
    return f"{value:.2f}"


HEADER_HEIGHT_SCALE = 1.3  # header row height relative to a body row, so its text clears both rules
TABLE_FONTSIZE = 5


def style_table(table, n_body_rows: int) -> None:
    """Style an inset table like the paper's booktabs tables: white background, bold
    header, and rules above and below the header and below the last row."""
    table.auto_set_font_size(False)
    table.set_fontsize(TABLE_FONTSIZE)
    for (row, _), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0.7)
        if row == 0:
            cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height() * HEADER_HEIGHT_SCALE)
            cell.visible_edges = "BT"
        elif row == n_body_rows:
            cell.visible_edges = "B"
        else:
            cell.visible_edges = ""


def build_cell_text(mode1, mode2, std1, std2, silhouette) -> list[list[str]]:
    return [
        [
            str(NETWORK_NUMBER[n]),
            f"{fmt_compact(mode1[n])}±{fmt_compact(std1[n])}",
            f"{fmt_compact(mode2[n])}±{fmt_compact(std2[n])}",
            fmt_compact(silhouette[n]),
        ]
        for n in NETWORKS_NUMBERED
    ]


def shared_limits(pairs: list[tuple[pd.Series, pd.Series]], margin: float = 0.12) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits spanning every (mode1, mode2) pair's data with a common margin,
    so the rest and movie panels for a given measure sit on identical axes."""
    all_mode1 = pd.concat([pair[0] for pair in pairs])
    all_mode2 = pd.concat([pair[1] for pair in pairs])

    def padded(values: pd.Series) -> tuple[float, float]:
        low, high = values.min(), values.max()
        pad = margin * (high - low if high > low else 1.0)
        return low - pad, high + pad

    return padded(all_mode1), padded(all_mode2)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def build_table(rows: list[dict]) -> str:
    """LaTeX table of the exact values behind the second-order networks figure, in four
    blocks (measure x condition) of 8 networks, so full network names fit."""
    blocks = []
    for measure in MEASURES:
        measure_rows = [row for row in rows if row["measure"] == measure]
        by_network = {row["network"]: row for row in measure_rows}
        for condition in CONDITIONS:
            body = "\n".join(
                f"{NETWORK_NUMBER[network]} & {NETWORK_FULL_NAME[network]} & "
                f"{fmt(by_network[network][f'{condition}_mode1_mean'])}$\\pm${fmt(by_network[network][f'{condition}_mode1_sd'])} & "
                f"{fmt(by_network[network][f'{condition}_mode2_mean'])}$\\pm${fmt(by_network[network][f'{condition}_mode2_sd'])} & "
                f"{fmt(by_network[network][f'{condition}_sil'])} \\\\"
                for network in NETWORKS_NUMBERED
            )
            block_title = f"{BLOCK_MEASURE_LABELS[measure]}, {condition.title()}"
            blocks.append(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\textit{{{block_title}}}}} \\\\\n\\midrule\n{body}")
    body_all = "\n".join(blocks)
    return (
        "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{llrrr}\n\\toprule\n"
        "\\# & Network & Mode 1 & Mode 2 & sil \\\\\n"
        f"{body_all}\n"
        "\\bottomrule\n\\end{tabular}\n"
        "\\caption{"
        "Exact values underlying Figure~\\ref{fig:vmle-second-order-networks}'s radius correlation and "
        "phase-locking (PLV) panels: each network's mean $\\pm$ s.d., pooled across all (participant, run) "
        "pairs within the condition, for mode 1 and mode 2, and its $k$-means silhouette score (sil), at rest "
        "and during movie-watching. \\# gives each network's number in that figure's legend."
        "} \\label{tab:vmle-second_order-mode-dissociation}\n\\end{table}"
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(SOURCE)
    table_rows = []

    for measure in MEASURES:
        for condition in CONDITIONS:
            m1 = network_means(dataset, condition, 1, measure)
            m2 = network_means(dataset, condition, 2, measure)
            s1 = network_stds(dataset, condition, 1, measure)
            s2 = network_stds(dataset, condition, 2, measure)
            labels, silhouette = cluster_networks(m1, m2, seed=0)
            print(f"--- {measure}, {condition} ---")
            print(f"cluster labels:\n{labels.to_string()}")
            print(f"silhouette scores:\n{silhouette.round(3).to_string()}")
            for network in NETWORKS_NUMBERED:
                row_dict = next((r for r in table_rows if r["measure"] == measure and r["network"] == network), None)
                if row_dict is None:
                    row_dict = {"measure": measure, "network": network}
                    table_rows.append(row_dict)
                row_dict[f"{condition}_mode1_mean"] = m1[network]
                row_dict[f"{condition}_mode1_sd"] = s1[network]
                row_dict[f"{condition}_mode2_mean"] = m2[network]
                row_dict[f"{condition}_mode2_sd"] = s2[network]
                row_dict[f"{condition}_sil"] = silhouette[network]

    output = RESULTS / "second_order_clusters_table.tex"
    output.write_text(build_table(table_rows))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
