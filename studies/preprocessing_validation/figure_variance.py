"""
Variance decomposition of the preprocessing validation metrics.

Paper figure: preprocessing_validation_variance.pdf (Appendix A).

Splits the variance of each metric (gamma, V1, V2, V3) across runs into the fractions
between participants, between conditions within a participant, and between runs within a
condition. Each bar segment is labelled with its fraction and with that fraction times the
metric's total s.d.; the total s.d. is given above each bar.

Reads results/validation_table.csv, written by compute_validation.py. Writes
results/variance_decomposition.csv and variance_decomposition.pdf, and prints the
decomposition.

Usage
-----
    python figure_variance.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.paths import publish_figure
from analysis.variance import variance_decomposition
from analysis.viz.style import (
    white_text,
    DOUBLE_COLUMN_MM,
    STYLE,
    VARIANCE_COLORS,
    bar_number,
    figure_size,
    format_number,
    save_figure,
)

CONDITIONS = {"rest": ["R1", "R2", "R3", "R4"], "movie": ["M1", "M2", "M3", "M4"]}
METRICS = ["gamma", "V1", "V2", "V3"]
LEVELS = ["subject", "condition", "run"]
LEVEL_NAMES = {"subject": "participant", "condition": "condition", "run": "run"}
COLORS = VARIANCE_COLORS  # participant, condition, run, bottom to top
RESULTS_DIR = Path(__file__).with_name("results")
OUTPUT = RESULTS_DIR / "variance_decomposition.pdf"

# This figure is only 4 bars across the full document width, so its labels
# and legend can run larger than the shared default STYLE without crowding
# the plot, matching the other preprocessing-validation figures.
LARGE_LABEL_STYLE = {
    **STYLE,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}


def plot(decomposition: pd.DataFrame) -> None:
    """Save a stacked bar chart of variance fractions, one bar per metric."""
    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, ax = plt.subplots(figsize=figure_size(DOUBLE_COLUMN_MM, 72), constrained_layout=True)
        bottom = np.zeros(len(decomposition))
        total_sd = decomposition["total_sd"].to_numpy()
        for level, color in zip(LEVELS, COLORS, strict=True):
            heights = decomposition[level].values
            ax.bar(
                decomposition["metric"].replace({"gamma": r"$\gamma$", "V1": r"$V_1$", "V2": r"$V_2$", "V3": r"$V_3$"}), heights,
                bottom=bottom, color=color, width=0.9, label=LEVEL_NAMES[level],
            )
            for x, (bottom_value, height) in enumerate(zip(bottom, heights, strict=True)):
                weighted = np.sqrt(height) * total_sd[x]
                ax.text(
                    x, bottom_value + height / 2, f"{bar_number(height, decimals=2)} | {bar_number(weighted)}",
                    ha="center", va="center", gid="segment", **white_text(), fontsize=6,
                )
            bottom += heights
        for x, sd in enumerate(total_sd):
            ax.text(
                x, 1.04, format_number(sd),
                ha="center", va="bottom", fontsize=8, color="0.2",
            )
        ax.set_ylabel("fraction of variance")
        ax.set_ylim(0, 1.17)
        fig.legend(loc="outside upper center", ncol=3, handlelength=1.2, frameon=False)
        save_figure(fig, OUTPUT)
        print(f"Saved {OUTPUT}")


def main() -> None:
    table = pd.read_csv(RESULTS_DIR / "validation_table.csv")
    run_to_condition = {
        run: condition for condition, runs in CONDITIONS.items() for run in runs
    }
    table["condition"] = table["run"].map(run_to_condition)

    rows = []
    for metric in METRICS:
        fractions = variance_decomposition(table, metric)
        rows.append({"metric": metric, **fractions})

    decomposition = pd.DataFrame(rows)
    decomposition.to_csv(RESULTS_DIR / "variance_decomposition.csv", index=False)
    print(decomposition.to_string(index=False))
    plot(decomposition)
    publish_figure(OUTPUT, "preprocessing_validation_variance.pdf")


if __name__ == "__main__":
    main()
