"""Significance testing for IR metric comparisons."""

from .pairwise import (
    compare_experiment_to_baseline,
    find_experiment,
    find_significant_experiments,
    format_comparison_report,
    format_significant_table,
    significant_results_to_dataframe,
)

__all__ = [
    "compare_experiment_to_baseline",
    "find_experiment",
    "find_significant_experiments",
    "format_comparison_report",
    "format_significant_table",
    "significant_results_to_dataframe",
]
