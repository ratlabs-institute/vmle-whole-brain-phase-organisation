"""Coupling between the two second-order modes, rest versus movie, and its relation to
the modes' frequency ratio.

Paper figure: vmle_second_order_mode_coupling.pdf (Results, second-order analysis).

Reads results/second_order_coupling/mode_pair_dataset.csv (radius correlation and
phase-locking between mode 1 and mode 2 in 60-TR sliding windows, one row per qualifying
dataset) and results/second_order_cohort/dataset_metrics.csv (each mode's mean frequency),
and computes each dataset's mode-2-to-mode-1 mean-frequency ratio.

Top row: rest and movie boxes for each coupling measure, each participant's qualifying runs
averaged within condition, with a bracket giving the paired effect size d and its 95%
confidence interval (analysis.paired_comparison; Wilcoxon signed-rank p values
Benjamini-Hochberg corrected over the three measures). Bottom row: each measure against
the frequency ratio, one point per dataset coloured by condition, and the frequency ratio
itself, rest versus movie, with the same paired comparison. Dashed lines mark chance
levels.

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
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from statsmodels.stats.multitest import multipletests

from analysis.paired_comparison import paired_comparison
from analysis.paths import publish_figure
from analysis.viz.style import (
    CONDITION_COLORS,
    DOUBLE_COLUMN_MM,
    MEAN_COLOR,
    STYLE,
    figure_size,
    format_number,
    label_panels,
    save_figure,
    style_box,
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
CHANCE_LEVEL = {"radius_correlation_mean": 0.0, "phase_locking_mean": 0.5}
CHANCE_LINE = {"color": "0.5", "linestyle": "--", "linewidth": 0.6, "zorder": 0}
MEDIAN_COLOUR = "black"
MEAN_COLOUR = MEAN_COLOR
BRACKET_COLOUR = "0.2"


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
    artists = axis.boxplot(
        [values],
        positions=[position],
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": MEDIAN_COLOUR, "linewidth": 1.1},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
    )
    style_box(artists, colour, alpha=0.78)
    axis.errorbar(
        [position], [values.mean()], yerr=[values.std()],
        fmt="D", markersize=2.5, markerfacecolor=MEAN_COLOUR, markeredgecolor=MEAN_COLOUR,
        ecolor=MEAN_COLOUR, elinewidth=0.7, capsize=1.5, linewidth=0, zorder=5,
    )
    whisker_top = float(artists["caps"][1].get_ydata()[0])
    return max(whisker_top, values.mean() + values.std())


def _comparison_bracket(axis, top: float, result: pd.Series) -> None:
    """A bracket over both boxes giving d and its 95% CI, the usual way a
    paired comparison is marked directly above the groups it compares."""
    span = axis.get_ylim()[1] - axis.get_ylim()[0]
    bracket_y = top + 0.08 * span
    drop = 0.03 * span
    axis.plot(
        [0, 0, 1, 1], [bracket_y - drop, bracket_y, bracket_y, bracket_y - drop],
        color=BRACKET_COLOUR, linewidth=0.8, clip_on=False,
    )
    axis.text(
        0.5, bracket_y + 0.02 * span,
        f"$d_{{RM}}={format_number(result['cohens_d'])}$\n"
        f"95% CI\n[{format_number(result['d_ci_low'])}, {format_number(result['d_ci_high'])}]",
        ha="center", va="bottom", fontsize=5.5, linespacing=1.15,
    )
    axis.set_ylim(axis.get_ylim()[0], bracket_y + 0.36 * span)


def _scatter(axis, dataset: pd.DataFrame, x: str, y: str) -> None:
    for condition in CONDITIONS:
        subset = dataset[dataset.condition == condition]
        axis.scatter(
            subset[x], subset[y], s=3, alpha=0.35, linewidths=0,
            color=CONDITION_COLORS[condition], label=CONDITION_LABELS[condition],
        )


def plot_summary(per_subject: pd.DataFrame, comparison: pd.DataFrame, dataset: pd.DataFrame) -> Path:
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(DOUBLE_COLUMN_MM, 115), constrained_layout=True)
        grid = GridSpec(2, 10, figure=figure, height_ratios=[0.8, 1.6])
        top_axes = [figure.add_subplot(grid[0, 0:5]), figure.add_subplot(grid[0, 5:10])]
        bottom_axes = [
            figure.add_subplot(grid[1, 0:4]), figure.add_subplot(grid[1, 4:8]), figure.add_subplot(grid[1, 8:10]),
        ]

        for axis, (metric, label) in zip(top_axes, MEASURES):
            axis.axhline(CHANCE_LEVEL[metric], **CHANCE_LINE)
            tops = [
                _box(axis, position, per_subject.loc[per_subject.condition == condition, metric].to_numpy(), CONDITION_COLORS[condition])
                for position, condition in zip((0, 1), CONDITIONS)
            ]
            axis.set_xticks([0, 1])
            axis.set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS])
            axis.set_xlim(-0.6, 1.6)
            axis.set_ylabel(label)
            result = comparison.loc[comparison["measure"] == label].iloc[0]
            _comparison_bracket(axis, max(tops), result)

        mean_median_handles = [
            Line2D([0], [0], color=MEDIAN_COLOUR, linewidth=1.1, label="Median"),
            Line2D(
                [0], [0], marker="D", color=MEAN_COLOUR, markersize=2.5,
                linewidth=0, label="Mean $\\pm$ s.d.",
            ),
        ]
        condition_handles = [Patch(facecolor=CONDITION_COLORS[c], label=CONDITION_LABELS[c]) for c in CONDITIONS]
        figure.legend(
            handles=condition_handles + mean_median_handles, loc="upper center", ncol=4,
            bbox_to_anchor=(0.5, 1.065), handlelength=1.2, frameon=False,
        )

        _scatter(bottom_axes[0], dataset, "frequency_ratio", "radius_correlation_mean")
        bottom_axes[0].set_xlabel("Frequency ratio (mode 2 / mode 1)")
        bottom_axes[0].set_ylabel("Radius correlation")

        _scatter(bottom_axes[1], dataset, "frequency_ratio", "phase_locking_mean")
        bottom_axes[1].set_xlabel("Frequency ratio (mode 2 / mode 1)")
        bottom_axes[1].set_ylabel("Phase-locking")

        for axis in (bottom_axes[0], bottom_axes[1]):
            for ratio in (1, 2):
                axis.axvline(ratio, color="0.6", linestyle=":", linewidth=0.8, zorder=0)
        bottom_axes[0].axhline(CHANCE_LEVEL["radius_correlation_mean"], **CHANCE_LINE)
        bottom_axes[1].axhline(CHANCE_LEVEL["phase_locking_mean"], **CHANCE_LINE)

        ratio_tops = [
            _box(bottom_axes[2], position, per_subject.loc[per_subject.condition == condition, "frequency_ratio"].to_numpy(), CONDITION_COLORS[condition])
            for position, condition in zip((0, 1), CONDITIONS)
        ]
        bottom_axes[2].set_xticks([0, 1])
        bottom_axes[2].set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS])
        bottom_axes[2].set_xlim(-0.6, 1.6)
        bottom_axes[2].set_ylabel("Frequency ratio (mode 2 / mode 1)")
        result = comparison.loc[comparison["measure"] == "Frequency ratio"].iloc[0]
        _comparison_bracket(bottom_axes[2], max(ratio_tops), result)

        label_panels(top_axes + bottom_axes)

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
