"""Nested variance decomposition for a subject x condition x run design."""

import numpy as np
import pandas as pd


def variance_decomposition(table: pd.DataFrame, metric: str) -> dict[str, float]:
    """Split one metric's variance into subject, condition and run components.

    `table` has one row per run, with `subject`, `condition` and metric columns. Condition is
    nested in subject and run, the residual, in condition. The components are the
    method-of-moments (nested ANOVA) estimates, equating each level's mean square to its
    expectation for a balanced or unbalanced design, with negative estimates set to 0.
    Returns each component's fraction of their sum and "total_sd", the root of that sum.
    """
    values = table[metric]
    n_total = len(table)
    grand_mean = values.mean()

    subject_means = table.groupby("subject")[metric].mean()
    n_subject = table.groupby("subject")[metric].size()
    cell_means = table.groupby(["subject", "condition"])[metric].mean()
    n_cell = table.groupby(["subject", "condition"])[metric].size()
    cell_subject_means = subject_means.reindex(cell_means.index.get_level_values("subject")).to_numpy()
    merged = table.merge(cell_means.rename("cell_mean"), on=["subject", "condition"])

    ss_subject = float((n_subject * (subject_means - grand_mean) ** 2).sum())
    ss_condition = float((n_cell.to_numpy() * (cell_means.to_numpy() - cell_subject_means) ** 2).sum())
    ss_run = float(((merged[metric] - merged["cell_mean"]) ** 2).sum())

    df_subject = len(subject_means) - 1
    df_condition = len(cell_means) - len(subject_means)
    df_run = n_total - len(cell_means)
    ms_subject, ms_condition, ms_run = ss_subject / df_subject, ss_condition / df_condition, ss_run / df_run

    # Coefficients of the expected mean squares (Searle, Casella and McCulloch, 1992).
    n_cell_subject = n_subject.reindex(cell_means.index.get_level_values("subject")).to_numpy()
    within = float((n_cell.to_numpy() ** 2 / n_cell_subject).sum())
    k1 = (n_total - within) / df_condition
    k2 = (within - float((n_cell ** 2).sum()) / n_total) / df_subject
    k3 = (n_total - float((n_subject ** 2).sum()) / n_total) / df_subject

    run = ms_run
    condition = max((ms_condition - ms_run) / k1, 0.0)
    subject = max((ms_subject - ms_run - k2 * condition) / k3, 0.0)
    total = subject + condition + run
    return {
        "subject": subject / total,
        "condition": condition / total,
        "run": run / total,
        "total_sd": float(np.sqrt(total)),
    }
