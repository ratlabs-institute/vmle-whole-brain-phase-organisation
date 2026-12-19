"""Coupling between the two second-order modes, rest versus movie, and its relation to
the modes' frequency ratio.

Paper figure: vmle_second_order_mode_coupling.pdf (Results, second-order analysis).

Reads results/second_order_coupling/mode_pair_dataset.csv (radius correlation and
phase-locking between mode 1 and mode 2 in 60-TR sliding windows, one row per qualifying
dataset) and results/second_order_cohort/dataset_metrics.csv (each mode's mean frequency),
and computes each dataset's mode-2-to-mode-1 mean-frequency ratio.

Top row: each coupling measure against the mode-2-to-mode-1 frequency ratio, one point
per dataset coloured by condition, with the regime boundary (the ratio where the binned
mean radius correlation crosses zero) drawn and the two regimes named either side of it.

Bottom row: rest and movie boxes for each coupling measure and the frequency ratio, each
participant's qualifying runs averaged within condition, each beside a box of the
participants' rest-minus-movie differences giving d and an asterisk where q < 0.05
(analysis.paired_comparison; Wilcoxon signed-rank p values Benjamini-Hochberg corrected
over the three measures). Dashed lines mark chance levels (mode 1 of one run with mode 2 of
another, analyse_chance_levels.py), or no difference.

Prints the comparison table (means, s.d., medians, and the mean absolute log frequency
ratio by condition) and saves it as results/second_order_mode_coupling/mode_pair_comparison.csv.

Usage
-----
    python figure_second_order_mode_coupling.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from statsmodels.stats.multitest import multipletests

from analysis.paired_comparison import paired_comparison
from analysis.paths import publish_figure
from analysis.viz.style import (
    box_legend_handles,
    stat_box,
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    STYLE,
    figure_size,
    format_number,
    label_panels,
    save_figure,
)

HERE = Path(__file__).parent

PAIR_DATA = HERE / "results" / "second_order_coupling" / "mode_pair_dataset.csv"
FREQUENCY_DATA = HERE / "results" / "second_order_cohort" / "dataset_metrics.csv"
RESULTS = HERE / "results" / "second_order_mode_coupling"

CONDITIONS = ["rest", "movie"]
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}

MEASURES = [
    ("radius_correlation_mean", "Radius correlation"),
    ("phase_locking_mean", "Phase-locking"),
]
ALL_MEASURES = MEASURES + [("frequency_ratio", "Frequency ratio")]
# Chance level of each coupling measure for unrelated trajectories, as stated
# in the paper (Results, von Mises Laplacian Eigenmaps), drawn as a dashed line.
# Chance level of each measure between the two modes: mode 1 of one run coupled with mode 2 of
# another run of the same participant (analyse_chance_levels.py).
CHANCE_LEVEL = (
    pd.read_csv(HERE / "results" / "chance_levels" / "mode_pair_summary.csv")
    .set_index("order").loc[2, ["radius_correlation_mean_mean", "phase_locking_mean_mean"]]
    .rename(lambda name: name.removesuffix("_mean")).to_dict()
)
CHANCE_LINE = {"color": "0.5", "linestyle": "--", "linewidth": 0.6, "zorder": 0}
DIFFERENCE_COLOUR = "0.78"
HEIGHT_MM = 104  # short enough to share a page with text


def load_dataset() -> pd.DataFrame:
    """One row per qualifying dataset: radius correlation, phase-locking, and
    the mode-2-to-mode-1 mean-frequency ratio."""
    pair = pd.read_csv(PAIR_DATA)
    metrics = pd.read_csv(FREQUENCY_DATA)
    frequency = metrics.pivot_table(
        index=["subject", "run", "condition"], columns="mode", values="mode_mean_frequency_hz"
    )
    frequency.columns = [f"freq_mode{mode}" for mode in frequency.columns]
    frequency = frequency.reset_index()
    frequency["frequency_ratio"] = frequency["freq_mode2"] / frequency["freq_mode1"]
    return pair.merge(frequency[["subject", "run", "condition", "frequency_ratio"]], on=["subject", "run", "condition"])


def regime_crossing(dataset: pd.DataFrame, step: float = 0.1) -> float:
    """The frequency ratio where the mean radius correlation, binned in steps of 0.1,
    first crosses zero (linear interpolation between bin centres), separating the
    alternating and harmonic regimes (Methods, Second-Order Analysis)."""
    bins = np.floor(dataset["frequency_ratio"] / step)
    means = dataset.groupby(bins)["radius_correlation_mean"].mean()
    centres = (means.index.to_numpy() + 0.5) * step
    values = means.to_numpy()
    for k in range(len(values) - 1):
        if values[k] < 0 <= values[k + 1]:
            return float(centres[k] + (0 - values[k]) * step / (values[k + 1] - values[k]))
    raise ValueError("radius correlation never crosses zero")


def per_subject_condition_means(data: pd.DataFrame) -> pd.DataFrame:
    """Average each participant's qualifying runs within condition, for the
    two coupling measures and the frequency ratio alike."""
    columns = [metric for metric, _ in ALL_MEASURES]
    return data.groupby(["subject", "condition"])[columns].mean().reset_index()


def compare_conditions(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Paired rest-versus-movie comparison for each measure, including the
    frequency ratio, all at the same per-participant level (qualifying runs
    averaged within condition first, as throughout this work), Benjamini--
    Hochberg corrected together as one family of 3. Each row also carries the
    mean, s.d., and median by condition and, for the frequency ratio, the
    mean absolute log-ratio."""
    rows = []
    for metric, label in ALL_MEASURES:
        wide = per_subject.pivot(index="subject", columns="condition", values=metric).dropna()
        result = paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy())
        row = {
            "measure": label, "metric": metric, "n": len(wide),
            "fraction_rest_greater": float((wide["rest"] > wide["movie"]).mean()),
            "diff_sd": float((wide["rest"] - wide["movie"]).std()),
            **result,
        }
        for condition in CONDITIONS:
            values = per_subject.loc[per_subject.condition == condition, metric].to_numpy()
            row[f"{condition}_mean"] = values.mean()
            row[f"{condition}_sd"] = values.std()
            row[f"{condition}_median"] = np.median(values)
            if metric == "frequency_ratio":
                row[f"{condition}_mean_abs_log"] = np.abs(np.log(values)).mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    table["q"] = multipletests(table["p"], method="fdr_bh")[1]
    return table


def _box(axis, position: float, values: np.ndarray, colour: str) -> float:
    """One box in the shared style (analysis.viz.style.stat_box); returns its top."""
    return stat_box(axis, position, values, colour)


def _difference(axis, wide: pd.DataFrame, result: pd.Series) -> None:
    """A box of each participant's rest-minus-movie difference, with d above it and an
    asterisk where the corrected paired test is significant."""
    values = (wide["rest"] - wide["movie"]).to_numpy()
    axis.axhline(0, **CHANCE_LINE)
    top = _box(axis, 0, values, DIFFERENCE_COLOUR)
    reach = max(abs(np.percentile(values, 5)), abs(np.percentile(values, 95)), abs(values.mean()) + values.std())
    axis.set_ylim(-1.15 * reach, 1.25 * reach)
    if result["q"] < 0.05:
        axis.text(0, top + 0.04 * reach, "*", ha="center", va="bottom", fontsize=7)
    effect = result["cohens_d"]
    axis.set_title(f"$d_z={'+' if effect > 0 else ''}{format_number(effect)}$", fontsize=5.5, pad=3)
    axis.set_xticks([0])
    axis.set_xticklabels(["R − M"])
    axis.set_xlim(-0.7, 0.7)


def _scatter(axis, dataset: pd.DataFrame, x: str, y: str) -> None:
    for condition in CONDITIONS:
        subset = dataset[dataset.condition == condition]
        axis.scatter(
            subset[x], subset[y], s=3, alpha=0.35, linewidths=0,
            color=CONDITION_COLORS[condition], label=CONDITION_LABELS[condition],
        )


def plot_summary(per_subject: pd.DataFrame, comparison: pd.DataFrame, dataset: pd.DataFrame) -> Path:
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, HEIGHT_MM), constrained_layout=True)
        # An empty row between the scatters and the boxes separates the two.
        grid = figure.add_gridspec(4, 1, height_ratios=[0.08, 1.15, 0.04, 1.0], hspace=0.04)
        legend_axis = figure.add_subplot(grid[0, 0])
        legend_axis.axis("off")

        # Top row: each coupling measure against the frequency ratio.
        middle = grid[1, 0].subgridspec(1, 2, wspace=0.1)
        scatter_axes = [figure.add_subplot(middle[0, 0]), figure.add_subplot(middle[0, 1])]
        for axis, (metric, label) in zip(scatter_axes, MEASURES):
            _scatter(axis, dataset, "frequency_ratio", metric)
            for ratio in (1, 2):
                axis.axvline(ratio, color="0.6", linestyle=":", linewidth=0.8, zorder=0)
            axis.axhline(CHANCE_LEVEL[metric], **CHANCE_LINE)
            axis.set_xlim(0.55, 2.2)
            axis.set_xlabel("Frequency ratio (mode 2 / mode 1)")
            axis.set_ylabel(label)
        # The regime boundary, where radius correlation crosses zero, named on either side.
        crossing = regime_crossing(dataset)
        print(f"regime crossing at ratio {crossing:.2f}")
        for axis in scatter_axes:
            axis.axvline(crossing, color="0.35", linestyle="--", linewidth=0.7, zorder=0)
            for text, side, align in (("← Alternating", -1, "right"), ("Harmonic →", 1, "left")):
                axis.text(crossing + side * 0.03, 1.0, text, transform=axis.get_xaxis_transform(), ha=align, va="bottom",
                          fontsize=6, fontweight="bold", color="0.35")

        # Bottom row: rest, movie and their difference for each measure.
        # Each measure's boxes sit beside their own difference box, the pairs spaced apart.
        bottom = grid[3, 0].subgridspec(1, 3, wspace=0.12)
        bottom_axes = []
        for index, (metric, label) in enumerate(ALL_MEASURES):
            pair = bottom[0, index].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.08)
            axis, difference_axis = figure.add_subplot(pair[0, 0]), figure.add_subplot(pair[0, 1])
            if metric in CHANCE_LEVEL:
                axis.axhline(CHANCE_LEVEL[metric], **CHANCE_LINE)
            for position, condition in zip((0, 1), CONDITIONS):
                _box(axis, position, per_subject.loc[per_subject.condition == condition, metric].to_numpy(), CONDITION_COLORS[condition])
            axis.set_xticks([0, 1])
            axis.set_xticklabels([CONDITION_LABELS[c][0] for c in CONDITIONS])  # R and M, as in the legend
            axis.set_xlim(-0.6, 1.6)
            axis.set_ylabel(label if metric != "frequency_ratio" else "Frequency ratio")
            wide = per_subject.pivot(index="subject", columns="condition", values=metric).dropna()
            _difference(difference_axis, wide, comparison.loc[comparison["metric"] == metric].iloc[0])
            bottom_axes.append(axis)

        mean_median_handles = box_legend_handles()
        condition_handles = [Patch(facecolor=CONDITION_COLORS[c], label=f"{CONDITION_LABELS[c]} (R)" if c == "rest" else f"{CONDITION_LABELS[c]} (M)") for c in CONDITIONS]
        legend_axis.legend(handles=condition_handles + mean_median_handles, loc="center", ncol=4,
                           handlelength=1.2, frameon=False, columnspacing=1.4)

        for axis in figure.axes:
            if axis is not legend_axis:
                axis.yaxis.set_major_locator(MaxNLocator(5))

        label_panels(scatter_axes + bottom_axes)

        output = RESULTS / "mode_pair_coupling.pdf"
        save_figure(figure, output)
        plt.close(figure)
        return output


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset()
    per_subject = per_subject_condition_means(dataset)
    comparison = compare_conditions(per_subject)
    comparison.to_csv(RESULTS / "mode_pair_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    figure_path = plot_summary(per_subject, comparison, dataset)
    publish_figure(figure_path, "vmle_second_order_mode_coupling.pdf")


if __name__ == "__main__":
    main()
