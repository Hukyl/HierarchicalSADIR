"""
Analysis module for clustering and correlation analysis.

Provides utilities for analyzing clustering hyperparameter search results,
correlation between clustering quality metrics and IR metrics, non-linearity
tests, and visualization.
"""

from src.analysis.clustering.results import analyze_results
from src.analysis.ir_dependence.metrics import (
    analyze_correlations,
    partial_correlation,
    print_report,
)
from src.analysis.ir_dependence.nonlinearity import analyze_nonlinearity, print_nonlinearity_analysis
from src.analysis.clustering.search_space import (
    analyze_hyperparameter_ranges,
    analyze_parameter_performance_curves,
    analyze_trends_near_boundaries,
    print_search_space_analysis,
)
from src.analysis.utils import (
    compute_composite_score,
    enrich_results_with_log,
    extract_hyperparameters,
    filter_reasonable_configs,
    format_clustering_params,
    format_decorrelation_params,
    get_algorithm_type,
    get_decorrelation_type,
    get_reasonable_cluster_bounds,
    load_results,
    parse_baseline_metrics,
    parse_experiment_metrics,
)
from src.analysis.clustering.visualization import (
    create_clustering_visualizations,
    create_hyperparameter_visualizations,
    prepare_clustering_dataframe,
)
from src.analysis.ir_dependence.visualization import (
    create_visualizations,
    prepare_visualization_data,
)
from src.analysis.ir_significance.pairwise import (
    compare_experiment_to_baseline,
    find_experiment,
    find_significant_experiments,
    format_comparison_report,
    format_significant_table,
)

__all__ = [
    # Utils
    "load_results",
    "extract_hyperparameters",
    "format_clustering_params",
    "format_decorrelation_params",
    "get_algorithm_type",
    "get_decorrelation_type",
    "get_reasonable_cluster_bounds",
    "filter_reasonable_configs",
    "compute_composite_score",
    # Log parser
    "parse_baseline_metrics",
    "parse_experiment_metrics",
    "enrich_results_with_log",
    # Clustering results
    "analyze_results",
    # Search space
    "analyze_hyperparameter_ranges",
    "analyze_trends_near_boundaries",
    "analyze_parameter_performance_curves",
    "print_search_space_analysis",
    # Correlation
    "partial_correlation",
    "analyze_correlations",
    "print_report",
    # Nonlinearity
    "analyze_nonlinearity",
    "print_nonlinearity_analysis",
    # Visualization
    "prepare_visualization_data",
    "prepare_clustering_dataframe",
    "create_visualizations",
    "create_clustering_visualizations",
    "create_hyperparameter_visualizations",
    # Significance testing
    "compare_experiment_to_baseline",
    "find_experiment",
    "find_significant_experiments",
    "format_comparison_report",
    "format_significant_table",
]
