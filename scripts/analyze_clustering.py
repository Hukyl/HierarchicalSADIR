#!/usr/bin/env python3
"""
CLI for clustering analysis (results + search space + visualization).

This script provides:
1. Results analysis: Identifies best clustering configurations and provides recommendations
2. Search space analysis: Analyzes hyperparameter boundaries and suggests extensions
3. Visualization: Generates plots for clustering metrics and configurations

Usage:
    python scripts/analyze_clustering.py <results_file.json> [options]

Examples:
    python scripts/analyze_clustering.py results.json
    python scripts/analyze_clustering.py results.json --analysis-type results
    python scripts/analyze_clustering.py results.json --analysis-type search-space
    python scripts/analyze_clustering.py results.json -v -o plots/
    python scripts/analyze_clustering.py results.json --visualize --output clustering_plots
"""

import argparse
import json
import sys
from pathlib import Path

# Add code/ directory to Python path for src imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis import (
    analyze_hyperparameter_ranges,
    analyze_parameter_performance_curves,
    analyze_results,
    analyze_trends_near_boundaries,
    create_clustering_visualizations,
    create_hyperparameter_visualizations,
    load_results,
    print_search_space_analysis,
)


def main() -> None:
    """Main entry point for clustering analysis CLI."""
    parser = argparse.ArgumentParser(
        description="Analyze clustering hyperparameter search results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s evaluation_results/2026-01-06/clustering_search_163430.json
  %(prog)s results.json --analysis-type results
  %(prog)s results.json --analysis-type search-space
  %(prog)s results.json -v -o plots/
  %(prog)s results.json --visualize --output clustering_plots
        """,
    )

    parser.add_argument(
        "filepath",
        help="Path to clustering results JSON file",
    )

    parser.add_argument(
        "--analysis-type",
        choices=["results", "search-space", "both"],
        default="both",
        help="Type of analysis to perform (default: both).",
    )

    parser.add_argument(
        "-v",
        "--visualize",
        action="store_true",
        help="Generate visualization plots.",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="clustering_plots",
        help="Output directory for plots (default: clustering_plots). Implies --visualize.",
    )

    args = parser.parse_args()

    # If --output is explicitly provided, enable visualization
    visualize = args.visualize or (
        args.output != "clustering_plots" or "-o" in sys.argv or "--output" in sys.argv
    )

    # Load data
    try:
        data = load_results(args.filepath)
    except FileNotFoundError:
        print(f"Error: File not found: {args.filepath}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON file: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Analyzing {len(data)} configurations from: {args.filepath}")
    print()

    # Run requested analysis
    if args.analysis_type in ["results", "both"]:
        analyze_results(data)
        if args.analysis_type == "both":
            print("\n" + "=" * 80)
            print("=" * 80)
            print()

    if args.analysis_type in ["search-space", "both"]:
        # Analyze hyperparameter ranges
        hyperparam_ranges = analyze_hyperparameter_ranges(data)

        # Analyze trends near boundaries
        recommendations = analyze_trends_near_boundaries(data, hyperparam_ranges)

        # Analyze performance curves
        performance_curves = analyze_parameter_performance_curves(data)

        # Print comprehensive analysis
        print_search_space_analysis(
            data, hyperparam_ranges, recommendations, performance_curves
        )

    # Generate visualizations if requested
    if visualize:
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)
        print(f"\nOutput directory: {args.output}/")
        print("\nGenerating clustering metric visualizations...")
        create_clustering_visualizations(data, args.output)
        print("\nGenerating hyperparameter analysis visualizations...")
        create_hyperparameter_visualizations(data, args.output)
        print(f"\nDone! Generated all plots in {args.output}/")


if __name__ == "__main__":
    main()
