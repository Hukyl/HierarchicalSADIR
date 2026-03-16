"""Pairwise significance testing: single experiment vs baseline."""

from typing import Any, Literal

import numpy as np
import pandas as pd

from ..utils.baseline_selection import select_per_query_baseline
from ..utils.loaders import Baselines, PerQueryEntry
from ..utils.stats import (
    PairedSignificanceReport,
    paired_significance_report,
    significance_stars,
)


def find_experiment(
    experiments: list[PerQueryEntry],
    *,
    decorrelation: str,
    clustering: str,
    p: float,
) -> PerQueryEntry:
    """Find a single experiment by its configuration.

    Args:
        experiments: All experiment entries from the JSONL file.
        decorrelation: Exact decorrelation function name.
        clustering: Exact clustering algorithm name.
        p: Mixing parameter value.

    Returns:
        The matching experiment entry.

    Raises:
        ValueError: If zero or more than one experiment matches.
    """
    matches = [
        e
        for e in experiments
        if e.decorrelation == decorrelation and e.clustering == clustering and e.p == p
    ]
    if len(matches) == 0:
        raise ValueError(
            f"No experiment found with decorrelation={decorrelation!r}, "
            f"clustering={clustering!r}, p={p}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple experiments ({len(matches)}) match "
            f"decorrelation={decorrelation!r}, clustering={clustering!r}, p={p}"
        )
    return matches[0]


def compare_experiment_to_baseline(
    experiment: PerQueryEntry,
    baseline: PerQueryEntry,
    metric: str = "NDCG@10",
) -> dict[str, Any]:
    """Compare a single experiment against the baseline.

    Computes a paired t-test, Cohen's d, 95% CI, and win/loss counts
    on the per-query metric scores.

    Args:
        experiment: The experiment entry.
        baseline: The baseline entry.
        metric: Metric key (e.g. ``"NDCG@10"``).

    Returns:
        Dict with ``"significance"`` (PairedSignificanceReport),
        ``"wins"``, ``"losses"``, ``"ties"``, ``"baseline_mean"``,
        ``"experiment_mean"``, and ``"metric"``.
    """
    exp_scores = experiment.scores_array(metric)
    base_scores = baseline.scores_array(metric)

    report = paired_significance_report(exp_scores, base_scores)

    diff = exp_scores - base_scores
    wins = int(np.sum(diff > 0))
    losses = int(np.sum(diff < 0))
    ties = int(np.sum(diff == 0))

    return {
        "significance": report,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "baseline_mean": float(np.mean(base_scores)),
        "experiment_mean": float(np.mean(exp_scores)),
        "metric": metric,
    }


def format_comparison_report(
    comparison: dict[str, Any],
    *,
    decorrelation: str,
    clustering: str,
    p: float,
) -> str:
    """Format a comparison result as a human-readable report.

    Args:
        comparison: Output of :func:`compare_experiment_to_baseline`.
        decorrelation: Decorrelation function name (for the header).
        clustering: Clustering algorithm name (for the header).
        p: Mixing parameter value (for the header).

    Returns:
        Multi-line formatted string.
    """
    sig: PairedSignificanceReport = comparison["significance"]
    metric = comparison["metric"]
    ci_lo, ci_hi = sig["ci_95"]
    stars = significance_stars(sig["p_value"])

    lines = [
        "=" * 72,
        f"SIGNIFICANCE TEST: {metric}",
        "=" * 72,
        "",
        "Experiment configuration:",
        f"  Decorrelation : {decorrelation}",
        f"  Clustering    : {clustering}",
        f"  p             : {p}",
        "",
        "-" * 72,
        f"  Baseline mean     : {comparison['baseline_mean']:.6f}",
        f"  Experiment mean   : {comparison['experiment_mean']:.6f}",
        f"  Mean difference   : {sig['mean_diff']:+.6f}",
        f"  95% CI            : [{ci_lo:+.6f}, {ci_hi:+.6f}]",
        "",
        f"  Cohen's d         : {sig['cohens_d']:+.4f}",
        _interpret_cohens_d(sig["cohens_d"]),
        "",
        f"  p-value           : {sig['p_value']:.6g} {stars}",
        f"  N (queries)       : {sig['n_queries']}",
        "",
        f"  Wins / Losses / Ties : "
        f"{comparison['wins']} / {comparison['losses']} / {comparison['ties']}",
        "=" * 72,
    ]
    return "\n".join(lines)


def find_significant_experiments(
    experiments: list[PerQueryEntry],
    baselines: Baselines,
    metric: str = "NDCG@10",
    significance_level: float = 0.05,
    direction: Literal["any", "improvement", "degradation"] = "any",
) -> list[dict[str, Any]]:
    """Find all experiments with a statistically significant difference.

    Runs :func:`compare_experiment_to_baseline` for every experiment and
    keeps only those whose p-value is below ``significance_level``.

    The appropriate baseline is selected per experiment using the config
    layer mapping:

    * Whitening-family decorrelations → global whitening baseline.
    * K-means clustering (non-whitening) → cluster isotropy baseline.
    * Everything else → flat sequential baseline.

    Args:
        experiments: All experiment entries from the JSONL file.
        baselines: All available baselines.
        metric: Metric key (e.g. ``"NDCG@10"``).
        significance_level: Maximum p-value to consider significant.
        direction: Filter by direction of change.
            ``"improvement"`` keeps only positive mean differences,
            ``"degradation"`` keeps only negative, ``"any"`` keeps both.

    Returns:
        List of dicts, each containing the comparison result plus the
        experiment's configuration fields (``decorrelation``, ``clustering``,
        ``p``).  Sorted by Cohen's d descending (best improvement first).
    """
    significant: list[dict[str, Any]] = []

    for exp in experiments:
        effective_baseline = select_per_query_baseline(
            exp.decorrelation or "",
            exp.clustering or "",
            baselines,
        )
        comparison = compare_experiment_to_baseline(
            exp, effective_baseline, metric=metric
        )
        sig = comparison["significance"]

        if sig["p_value"] >= significance_level:
            continue

        if direction == "improvement" and sig["mean_diff"] <= 0:
            continue
        if direction == "degradation" and sig["mean_diff"] >= 0:
            continue

        significant.append(
            {
                "decorrelation": exp.decorrelation,
                "clustering": exp.clustering,
                "p": exp.p,
                **comparison,
            }
        )

    significant.sort(key=lambda r: r["significance"]["cohens_d"], reverse=True)
    return significant


def significant_results_to_dataframe(
    results: list[dict[str, Any]],
) -> pd.DataFrame:
    """Convert find_significant results to a DataFrame.

    Args:
        results: Output of :func:`find_significant_experiments`.

    Returns:
        DataFrame with one row per significant experiment.
    """
    rows = []
    for r in results:
        sig = r["significance"]
        rows.append(
            {
                "Decorrelation": r["decorrelation"],
                "Clustering": r["clustering"],
                "p": r["p"],
                "Mean diff": sig["mean_diff"],
                "Cohen's d": sig["cohens_d"],
                "p-value": sig["p_value"],
                "Sig": significance_stars(sig["p_value"]),
                "W/L/T": f"{r['wins']}/{r['losses']}/{r['ties']}",
            }
        )
    return pd.DataFrame(rows)


def format_significant_table(
    results: list[dict[str, Any]],
    *,
    metric: str,
    significance_level: float,
    total_experiments: int,
) -> str:
    """Format find_significant results as a human-readable table.

    Args:
        results: Output of :func:`find_significant_experiments`.
        metric: Metric name (for the header).
        significance_level: The significance threshold used.
        total_experiments: Total number of experiments tested.

    Returns:
        Multi-line formatted string.
    """
    lines = [
        "=" * 110,
        f"SIGNIFICANT EXPERIMENTS: {metric}  (alpha = {significance_level})",
        "=" * 110,
        f"  {len(results)} / {total_experiments} experiments significant",
        "",
    ]

    if not results:
        lines.append("  No experiments reached significance.")
        lines.append("=" * 110)
        return "\n".join(lines)

    df = significant_results_to_dataframe(results)
    lines.append(df.to_string(index=False))
    lines.append("=" * 110)
    return "\n".join(lines)


def _interpret_cohens_d(d: float) -> str:
    """Return a parenthetical interpretation of |d|."""
    abs_d = abs(d)
    if abs_d < 0.2:
        label = "negligible"
    elif abs_d < 0.5:
        label = "small"
    elif abs_d < 0.8:
        label = "medium"
    else:
        label = "large"
    return f"                      ({label} effect)"
