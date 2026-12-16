"""Per-dataset clustering agreement of the networks, first-order representation.

Paper figure: vmle_first_order_cluster_agreement.pdf (Appendix D, first-order analysis).

Instead of averaging over participants and runs before clustering the 8 networks once,
this clusters each dataset's (one participant, one run) 8 networks separately by their
coupling with the first-order mode (k-means, k=2), then measures how often datasets agree.
Since k-means labels are arbitrary per dataset, agreement is pairwise: for every pair of
networks, the fraction of datasets in which the two share a cluster. Repeated for the three
coupling measures (the combined coupling, radius correlation, phase-locking) and both conditions.

Reads results/first_order_coupling/dataset_network_coupling.csv. Prints each co-clustering
matrix with the mean within- and between-group rates (sensory/attention C1, transmodal C2,
subcortex) and writes to results/first_order_cluster_agreement/: the co-clustering
matrices and their summary (CSV), the heatmap figure, and
first_order_cluster_membership_table.tex, the per-network fractions of
Table "vmle-first-order-cluster-membership" in Appendix D.

Usage
-----
    python figure_first_order_cluster_agreement.py
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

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

SOURCE = HERE / "results" / "first_order_coupling" / "dataset_network_coupling.csv"
RESULTS = HERE / "results" / "first_order_cluster_agreement"
# Row order of the membership table: C1 (sensory/attention), then subcortex, then C2
# (transmodal).
ID_ORDERED_NETWORKS = ["SomMot", "SalVentAttn", "DorsAttn", "Vis", "Subcortex", "Default", "Limbic", "Cont"]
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
    """Cluster each (subject, run) dataset's own 8 networks into k=2 groups
    by their single coupling value with the first-order mode.

    Returns an (n_datasets, 8) array of cluster labels, columns ordered as
    NETWORKS. Labels are arbitrary per row (0/1 is not comparable across
    rows); only same/different-cluster comparisons within a row are
    meaningful.
    """
    subset = dataset[dataset.condition == condition]
    all_labels = []
    for _, group in subset.groupby(["subject", "run"]):
        values = group.set_index("network")[measure].reindex(NETWORKS)
        if values.isna().any():
            continue
        features = values.to_numpy().reshape(-1, 1)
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


def build_membership_table(matrices: dict[tuple[str, str], pd.DataFrame], n_datasets: int) -> str:
    """LaTeX table of, for each network, the fraction of individual datasets in which
    it shared a cluster with each reference group (C1 = sensory/attention, C2 =
    transmodal; a network is omitted from its own group), and the absolute difference
    between the two fractions as its group-preference strength."""
    combos = [(measure, condition) for measure in MEASURES for condition in CONDITIONS]
    rows = []
    for network in ID_ORDERED_NETWORKS:
        cells = []
        for measure, condition in combos:
            co_cluster = matrices[(measure, condition)]
            c1_members = [n for n in SENSORY if n != network]
            c2_members = [n for n in TRANSMODAL if n != network]
            c1 = co_cluster.loc[network, c1_members].mean()
            c2 = co_cluster.loc[network, c2_members].mean()
            cells.append(f"\\({c1:.2f}\\) & \\({c2:.2f}\\) & \\({abs(c1 - c2):.2f}\\)")
        rows.append(f"{d.NETWORK_NUMBER[network]} & {NETWORK_FULL_NAME[network]} & " + " & ".join(cells) + " \\\\")

    measure_header = " & ".join(f"\\multicolumn{{6}}{{c}}{{{MEASURE_LABELS[measure]}}}" for measure in MEASURES)
    condition_header = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{condition.title()}}}" for _, condition in combos
    )
    n_cols = 2 + 3 * len(combos)
    measure_cmidrules = "".join(f"\\cmidrule(lr){{{3 + 6 * i}-{8 + 6 * i}}}" for i in range(len(MEASURES)))
    condition_cmidrules = "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(combos)))
    header = (
        f"\\textbf{{Recurrence of the group-level network organisation across the {n_datasets} qualifying "
        "datasets, for the first-order representation.}"
    )
    body = (
        " C1 contains the dorsal-attention, salience/ventral-attention, somatomotor, and visual networks, "
        "while C2 contains the control, default-mode, and limbic networks. "
        "For each network, values give the fraction of individual datasets within each condition in which "
        "it shared a $k$-means cluster with each reference group. "
        "A network is omitted from its own reference group where applicable. "
        "\\(|\\Delta|\\) is the absolute difference between the C1 and C2 fractions and measures the "
        "strength of its group preference. "
        "The two fractions need not sum to one because C1 and C2 are separate reference groups rather "
        "than a single binary assignment."
    )
    return (
        "\\begin{table}[!htb]\n\\centering\n"
        f"\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{ll{'r' * (n_cols - 2)}}}\n\\toprule\n"
        f" & & {measure_header} \\\\\n{measure_cmidrules}\n"
        f" & & {condition_header} \\\\\n{condition_cmidrules}\n"
        "ID & Network & " + " & ".join("C1 & C2 & \\(|\\Delta|\\)" for _ in combos) + " \\\\\n\\midrule\n"
        f"{chr(10).join(rows)}\n"
        "\\bottomrule\n\\end{tabular}%\n}\n"
        f"\\caption{{{header}{body}}} \\label{{tab:vmle-first_order-cluster-membership}}\n\\end{{table}}"
    )


def plot_agreement_heatmaps(matrices: dict[tuple[str, str], pd.DataFrame]) -> Path:
    """Heatmaps (plotted measure x condition) of the co-clustering matrix, with networks
    ordered sensory/attention, subcortex, transmodal so the two-block structure is
    visible. Networks are identified by their number, with the network key as a
    one-line footnote at the bottom. Same layout as figure_second_order_cluster_agreement.py."""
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

        output = RESULTS / "first_order_cluster_agreement.pdf"
        footnote(figure, [f"{d.NETWORK_NUMBER[n]}: {NETWORK_FULL_NAME[n]}" for n in d.NETWORKS_NUMBERED])
        save_figure(figure, output)
        plt.close(figure)
    print(f"Saved {output}")
    return output


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = cc.read_network_coupling(SOURCE, 1)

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
    publish_figure(figure_path, "vmle_first_order_cluster_agreement.pdf")

    n_datasets = {row["n_datasets"] for row in rows}
    if len(n_datasets) != 1:
        raise RuntimeError(f"Expected the same dataset count across all measure/condition combos, got {n_datasets}.")
    tex_table = build_membership_table(matrices, n_datasets.pop())
    (RESULTS / "first_order_cluster_membership_table.tex").write_text(tex_table)


if __name__ == "__main__":
    main()
