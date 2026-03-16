"""Shared utilities for analysis modules."""

from src.evaluate.config_layer.formatting import (
    _CLUSTERING_SHORT_NAMES,
    _SKIP_PARAMS,
    extract_hyperparameters,
    format_clustering_params,
    format_decorrelation_params,
    get_algorithm_type,
    get_decorrelation_type,
)
from .baseline_selection import select_aggregate_baseline, select_per_query_baseline
from .loaders import Baselines, PerQueryEntry, load_baseline, load_per_query, load_results, load_whitening_baselines, parse_labeled_files
from .stats import PairedSignificanceReport, cohens_d, paired_significance_report, sig_test, significance_stars
from .log_parser import enrich_results_with_log, parse_baseline_metrics, parse_experiment_metrics
from .plot_helpers import _apply_plot_style
from .scoring import compute_composite_score, filter_reasonable_configs, get_reasonable_cluster_bounds, mean_metric, scores_array_from_dict
