"""
Variance decomposition of the fraction of connectivity above the null threshold.

Paper figure: connectivity_variance.pdf (Appendix B).

For each domain (region, timepoint) and measure (Pearson, Fisher-Lee), splits the variance
of fraction_above_threshold across datasets into the fractions between participants,
between conditions within a participant, and between runs within a condition, as
preprocessing_validation/figure_variance.py does for the validation metrics.

Reads results/region_dataset_summary.csv and timepoint_dataset_summary.csv, written by
compute_connectivity.py. Writes results/variance_decomposition.csv and
variance_decomposition.pdf, and prints the decomposition.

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
    DOUBLE_COLUMN_MM,
    STYLE,
    VARIANCE_COLORS,
    bar_number,
    figure_size,
    format_number,
    save_figure,
)

LEVELS = ["subject", "condition", "run"]
LEVEL_NAMES = {"subject": "participant", "condition": "condition", "run": "run"}
COLORS = VARIANCE_COLORS  # participant, condition, run, bottom to top
METHOD_NAMES = {"correlation": "Pearson", "fisher": "Fisher–Lee"}
DOMAIN_NAMES = {"region": "Regional", "timepoint": "Brain-state"}
RESULTS_DIR = Path(__file__).with_name("results")
OUTPUT = RESULTS_DIR / "variance_decomposition.pdf"

# This figure is only 4 bars across the full document width, so its labels
# and legend can run larger than the shared default STYLE without crowding
# the plot, matching preprocessing_validation/figure_variance.py.
LARGE_LABEL_STYLE = {
    **STYLE,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
}


def plot(decomposition: pd.DataFrame) -> None:
    """Save a stacked bar chart of variance fractions, one bar per domain/method."""
    labels = [
        f"{DOMAIN_NAMES[row.domain]}\n{METHOD_NAMES[row.method]}"
        for row in decomposition.itertuples()
    ]
    with plt.rc_context(LARGE_LABEL_STYLE):
        fig, ax = plt.subplots(figsize=figure_size(DOUBLE_COLUMN_MM, 57), constrained_layout=True)
        bottom = np.zeros(len(decomposition))
        total_sd = decomposition["total_sd"].to_numpy()
        for level, color in zip(LEVELS, COLORS, strict=True):
            heights = decomposition[level].values
            ax.bar(labels, heights, bottom=bottom, color=color, width=0.9, label=LEVEL_NAMES[level])
            for x, (bottom_value, height) in enumerate(zip(bottom, heights, strict=True)):
                weighted = height * total_sd[x]
                ax.text(
                    x, bottom_value + height / 2, f"{bar_number(height, decimals=2)} | {bar_number(weighted)}",
                    ha="center", va="center", color="#202020", fontsize=6,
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
    tables = {
        "region": pd.read_csv(RESULTS_DIR / "region_dataset_summary.csv"),
        "timepoint": pd.read_csv(RESULTS_DIR / "timepoint_dataset_summary.csv"),
    }

    rows = []
    for domain, table in tables.items():
        for method in METHOD_NAMES:
            subset = table[table.method == method]
            fractions = variance_decomposition(subset, "fraction_above_threshold")
            total_sd = subset["fraction_above_threshold"].std()
            rows.append({"domain": domain, "method": method, **fractions, "total_sd": total_sd})

    decomposition = pd.DataFrame(rows)
    decomposition.to_csv(RESULTS_DIR / "variance_decomposition.csv", index=False)
    print(decomposition.to_string(index=False))
    plot(decomposition)
    publish_figure(OUTPUT, "connectivity_variance.pdf")


if __name__ == "__main__":
    main()
