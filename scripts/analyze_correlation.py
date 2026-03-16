#!/usr/bin/env python3
"""
CLI for correlation analysis between clustering quality metrics and IR metrics.

Analyzes whether optimizing clustering quality (Silhouette, Calinski-Harabasz,
Davies-Bouldin, composite score) is predictive of information retrieval quality
(NDCG@10).

Statistical methods used:
- Pearson's r: Linear correlation (assumes normality, detects linear relationships)
- Spearman's rho: Rank correlation (non-parametric, detects monotonic relationships)
- Kendall's tau: Rank correlation (more robust to outliers, better for small samples)
- Partial correlation: Controls for confounding variables (p parameter, n_clusters)
- Nonlinearity tests: F-tests, RESET test, Runs test for n_clusters -> NDCG

Usage:
    python scripts/analyze_correlation.py --results-json <results.json>
    python scripts/analyze_correlation.py --results-json <results.json> --nonlinearity
"""

import argparse
import sys
from pathlib import Path
from typing import Any

# Add code/ directory to Python path for src imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.analysis import (
    analyze_correlations,
    analyze_nonlinearity,
    create_visualizations,
    load_results,
    print_nonlinearity_analysis,
    print_report,
)


def extract_nonlinearity_data(
    results: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract n_clusters and NDCG arrays for nonlinearity analysis."""
    config_best: dict[tuple[str, int], float] = {}
    for r in results:
        cs = r.get("clustering_scores", {})
        if not cs or cs.get("silhouette") is None:
            continue

        key = (r.get("clustering", ""), r.get("n_clusters", 0))
        ndcg = r.get("ir_metrics", {}).get("ndcg@10", 0)

        if key not in config_best or ndcg > config_best[key]:
            config_best[key] = ndcg

    n_clusters_arr = np.array([k[1] for k in config_best.keys()])
    ndcg_arr = np.array(list(config_best.values()))

    # Filter out zero clusters
    mask = n_clusters_arr > 0
    return n_clusters_arr[mask], ndcg_arr[mask]


def main() -> None:
    """Main entry point for correlation analysis CLI."""
    parser = argparse.ArgumentParser(
        description="Correlation analysis between clustering quality and IR metrics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --results-json path/to/hyperparameter_search.json
  %(prog)s --results-json results.json --nonlinearity
  %(prog)s --results-json results.json --visualize --output-dir ./plots/
        """,
    )
    parser.add_argument(
        "--results-json",
        help="Path to results JSON file",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--nonlinearity",
        action="store_true",
        default=False,
        help="Run nonlinearity analysis (n_clusters -> NDCG relationship)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Generate visualization plots",
    )
    parser.add_argument(
        "--output-dir",
        default="./plots/",
        help="Directory to save plots (default: ./plots/)",
    )
    args = parser.parse_args()

    results = load_results(str(args.results_json))
    print(f"Loaded {len(results)} results from {args.results_json}")

    # Correlation analysis
    analysis = analyze_correlations(results)
    print_report(analysis)

    # Nonlinearity analysis
    if args.nonlinearity:
        print("\n" + "=" * 80)
        print("=" * 80)
        print()

        n_clusters_arr, ndcg_arr = extract_nonlinearity_data(results)
        log_ncl = np.log(n_clusters_arr)

        print(f"Extracted {len(ndcg_arr)} unique configs for non-linearity analysis")
        print(f"n_clusters range: [{n_clusters_arr.min()}, {n_clusters_arr.max()}]")
        print()

        nl_results = analyze_nonlinearity(log_ncl, ndcg_arr, "log(n_clusters)", "NDCG@10")
        print_nonlinearity_analysis(nl_results)

    # Visualizations
    if args.visualize:
        print("\nGenerating visualizations...")
        create_visualizations(results, analysis, args.output_dir)
        print("Done.")


if __name__ == "__main__":
    main()
