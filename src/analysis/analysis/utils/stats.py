from typing import TypedDict

import numpy as np
from scipy import stats


class PairedSignificanceReport(TypedDict):
    mean_diff: float
    ci_95: tuple[float, float]
    cohens_d: float
    p_value: float
    n_queries: int


def cohens_d(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute Cohen's d for paired samples.

    Uses the standard deviation of paired differences as the denominator,
    which is the standard formulation for paired designs.

    Args:
        scores_a: Per-query metric scores for system A.
        scores_b: Per-query metric scores for system B (same query set).

    Returns:
        Cohen's d effect size. Positive means A > B.
    """
    diff = scores_a - scores_b
    std = float(np.std(diff, ddof=1))
    if std == 0.0:
        return 0.0
    return float(np.mean(diff) / std)


def paired_significance_report(
    scores_experiment: np.ndarray,
    scores_baseline: np.ndarray,
) -> PairedSignificanceReport:
    """Compute paired t-test with effect size for two IR systems.

    Compares per-query metric scores from an experiment against a baseline
    using a two-sided paired t-test.

    Args:
        scores_experiment: Per-query scores for the experimental system.
        scores_baseline: Per-query scores for the baseline system.

    Returns:
        Dict with mean_diff, 95% CI bounds, Cohen's d, p-value, and
        number of queries.

    References:
        Urbano, Lima, Hanjalic (2019). "Statistical Significance Testing
        in Information Retrieval." SIGIR 2019.
    """
    if len(scores_experiment) != len(scores_baseline):
        raise ValueError(
            f"Score arrays must have the same length: "
            f"{len(scores_experiment)} != {len(scores_baseline)}"
        )

    diff = scores_experiment - scores_baseline
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))

    # 95% CI using t-distribution (exact for paired t-test)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    margin = t_crit * std_diff / np.sqrt(n)

    if std_diff == 0.0:
        # All per-query differences are identical — no variance to test.
        # If mean_diff == 0 the scores are equal; otherwise the difference
        # is perfectly consistent (p effectively 0).
        p_value = 1.0 if mean_diff == 0.0 else 0.0
    else:
        _, p_value = stats.ttest_rel(scores_experiment, scores_baseline)

    return PairedSignificanceReport(
        mean_diff=mean_diff,
        ci_95=(mean_diff - margin, mean_diff + margin),
        cohens_d=cohens_d(scores_experiment, scores_baseline),
        p_value=float(p_value),
        n_queries=n,
    )


# F-test for nested models
def f_test_nested(
    rss_restricted: float,
    rss_full: float,
    df_restricted: int,
    df_full: int,
    n_obs: int,
) -> tuple[float, float]:
    """F-test for nested models."""
    df_num = df_full - df_restricted
    df_denom = n_obs - df_full
    f_stat = ((rss_restricted - rss_full) / df_num) / (rss_full / df_denom)
    p_value = 1 - stats.f.cdf(f_stat, df_num, df_denom)
    return f_stat, p_value


# AIC/BIC computation
def compute_aic_bic(rss: float, n_obs: int, k: int) -> tuple[float, float]:
    """Compute AIC and BIC. k = number of parameters including intercept."""
    sigma2 = rss / n_obs
    log_lik = -n_obs / 2 * (np.log(2 * np.pi * sigma2) + 1)
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n_obs) - 2 * log_lik
    return aic, bic


# Runs test computation
def compute_runs_test(
    residuals: np.ndarray, x_arr: np.ndarray
) -> dict[str, int | float] | None:
    """Compute runs test for randomness of residual signs."""
    sorted_idx = np.argsort(x_arr)
    sorted_resid = residuals[sorted_idx]
    signs = (sorted_resid > 0).astype(int)
    runs = 1 + np.sum(signs[1:] != signs[:-1])
    n_pos = np.sum(signs)
    n_neg = len(signs) - n_pos

    if n_pos > 0 and n_neg > 0:
        expected_runs = 1 + (2 * n_pos * n_neg) / (n_pos + n_neg)
        var_runs = (2 * n_pos * n_neg * (2 * n_pos * n_neg - n_pos - n_neg)) / (
            (n_pos + n_neg) ** 2 * (n_pos + n_neg - 1)
        )
        z_runs = (runs - expected_runs) / np.sqrt(var_runs)
        p_runs = 2 * (1 - stats.norm.cdf(abs(z_runs)))
        return {
            "observed": int(runs),
            "expected": expected_runs,
            "z": z_runs,
            "p": p_runs,
        }
    return None


def sig_test(
    pq_a: dict[str, dict[str, float]],
    pq_b: dict[str, dict[str, float]],
    metric: str,
) -> tuple[float | None, float | None, float | None]:
    """Quick paired significance test between two per-query dicts.

    Convenience wrapper around :func:`paired_significance_report` for scripts
    that only need ``(p_value, cohens_d, mean_diff)``.

    Args:
        pq_a: Per-query scores for system A.
        pq_b: Per-query scores for system B.
        metric: Metric key, e.g. ``"NDCG@10"``.

    Returns:
        Tuple of ``(p_value, cohens_d, mean_diff)``, or
        ``(None, None, None)`` if arrays are incompatible.
    """
    from .scoring import scores_array_from_dict

    arr_a = scores_array_from_dict(pq_a, metric)
    arr_b = scores_array_from_dict(pq_b, metric)
    if len(arr_a) != len(arr_b) or len(arr_a) == 0:
        return None, None, None
    report = paired_significance_report(arr_a, arr_b)
    return report["p_value"], report["cohens_d"], report["mean_diff"]


def significance_stars(p: float) -> str:
    """Return significance stars for p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""
