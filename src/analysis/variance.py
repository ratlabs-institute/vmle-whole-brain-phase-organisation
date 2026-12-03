"""
Nested variance decomposition for a balanced subject x condition x run design.
"""

import pandas as pd


def variance_decomposition(table: pd.DataFrame, metric: str) -> dict[str, float]:
    """
    Split one metric's total variance into subject, condition, and run fractions.

    Every subject must have the same number of runs per condition, so each level's sum of squares is weighted consistently.
    This is a balanced nested design: subject (between-subject), condition (between-condition, within subject), and run (the residual: between-run, within condition, within subject).
    The three fractions sum to 1.

    Parameters
    ----------
    table : pd.DataFrame
        One row per subject/condition/run, with ``subject``, ``condition``, and ``metric`` columns.
    metric : str
        Column to decompose.

    Returns
    -------
    dict[str, float]
        Fractions of the total sum of squares, keyed "subject", "condition", "run".
    """
    grand_mean = table[metric].mean()
    ss_total = ((table[metric] - grand_mean) ** 2).sum()

    subject_means = table.groupby("subject")[metric].mean()
    n_per_subject = table.groupby("subject")[metric].size()
    ss_subject = (n_per_subject * (subject_means - grand_mean) ** 2).sum()

    cell_means = table.groupby(["subject", "condition"])[metric].mean()
    n_per_cell = table.groupby(["subject", "condition"])[metric].size()
    cell_subject_means = subject_means.reindex(cell_means.index.get_level_values("subject")).values
    ss_condition = (n_per_cell.values * (cell_means.values - cell_subject_means) ** 2).sum()

    merged = table.merge(
        cell_means.rename("cell_mean"), on=["subject", "condition"]
    )
    ss_residual = ((merged[metric] - merged["cell_mean"]) ** 2).sum()

    return {
        "subject": ss_subject / ss_total,
        "condition": ss_condition / ss_total,
        "run": ss_residual / ss_total,
    }
