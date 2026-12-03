"""
Paired comparison statistics: mean difference, confidence interval, effect size, and significance.
"""

import numpy as np
from scipy import stats


def paired_comparison(a: np.ndarray, b: np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    """
    Compare two paired samples: mean difference, its confidence interval, effect size, and significance.

    The confidence interval and effect size (Cohen's d) treat the paired differences as approximately normal, a standard and well-established combination even alongside a non-parametric significance test, and reliable here given the sample sizes involved.
    Significance is from the two-sided Wilcoxon signed-rank test, matching its use throughout this project.

    Parameters
    ----------
    a, b : np.ndarray
        Paired, equal-length, one-dimensional arrays with no missing values.
    confidence : float
        Confidence level for the interval on the mean difference, in (0, 1).

    Returns
    -------
    dict[str, float]
        ``mean_a``, ``mean_b``, ``mean_difference`` (a minus b), ``ci_low``, ``ci_high``, ``cohens_d``, its own ``d_ci_low``/``d_ci_high`` (the same interval rescaled to Cohen's d, since d is mean_difference divided by a fixed spread), and ``p`` (from the Wilcoxon signed-rank test).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be paired one-dimensional arrays of equal length.")
    if not 0 < confidence < 1:
        raise ValueError(f"Confidence must lie in (0, 1), got {confidence}")

    difference = a - b
    n = difference.size
    mean_difference = float(difference.mean())
    spread = difference.std(ddof=1)
    standard_error = spread / np.sqrt(n)
    critical_value = stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)

    if np.allclose(difference, 0):
        p_value = 1.0
    else:
        p_value = float(stats.wilcoxon(difference).pvalue)

    cohens_d = float(mean_difference / spread)
    d_half_width = float(critical_value / np.sqrt(n))

    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_difference": mean_difference,
        "ci_low": float(mean_difference - critical_value * standard_error),
        "ci_high": float(mean_difference + critical_value * standard_error),
        "cohens_d": cohens_d,
        "d_ci_low": cohens_d - d_half_width,
        "d_ci_high": cohens_d + d_half_width,
        "p": p_value,
    }
