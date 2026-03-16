#!/usr/bin/env python3
"""
CLI for pairwise significance testing of IR metrics.

Subcommands:
  list               List all experiment configurations in a JSONL file
  evaluate_singular  Compare a single experiment against the baseline
  find_significant   Find all experiments with statistically significant differences

Usage:
    python scripts/analyze_significance.py --results <per_query.jsonl> list

    python scripts/analyze_significance.py --results <per_query.jsonl> evaluate_singular \\
        --decorrelation orthogonal_decomposition \\
        --clustering "kmeans_n_clusters=14_n_init=50_random_state=42" \\
        --p 0.4

    python scripts/analyze_significance.py --results <per_query.jsonl> find_significant \\
        --level 0.01
"""

import argparse
import sys
from pathlib import Path

# Add code/ directory to Python path for src imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.ir_significance import (
    compare_experiment_to_baseline,
    find_experiment,
    find_significant_experiments,
    format_comparison_report,
    format_significant_table,
)
from src.analysis.utils.baseline_selection import select_per_query_baseline
from src.analysis.utils.loaders import load_per_query


def cmd_list(args: argparse.Namespace) -> None:
    """List all experiment configurations found in the JSONL file."""
    _, experiments = load_per_query(args.results)

    configs: set[tuple[str | None, str | None, float | None]] = set()
    for exp in experiments:
        configs.add((exp.decorrelation, exp.clustering, exp.p))

    decorrelations = sorted({c[0] for c in configs if c[0] is not None})
    clusterings = sorted({c[1] for c in configs if c[1] is not None})
    p_values = sorted({c[2] for c in configs if c[2] is not None})

    print(
        f"Found {len(experiments)} experiment entries "
        f"({len(configs)} unique configurations)"
    )
    print(f"\nDecorrelation functions ({len(decorrelations)}):")
    for d in decorrelations:
        print(f"  {d}")
    print(f"\nClustering algorithms ({len(clusterings)}):")
    for c in clusterings:
        print(f"  {c}")
    print(f"\np values ({len(p_values)}):")
    for p in p_values:
        print(f"  {p}")


def cmd_evaluate_singular(args: argparse.Namespace) -> None:
    """Compare a single experiment against the appropriate baseline."""
    baselines, experiments = load_per_query(args.results)
    print(f"Loaded {len(experiments)} experiments from {args.results}")

    experiment = find_experiment(
        experiments,
        decorrelation=args.decorrelation,
        clustering=args.clustering,
        p=args.p,
    )

    effective_baseline = select_per_query_baseline(
        args.decorrelation, args.clustering, baselines
    )
    comparison = compare_experiment_to_baseline(
        experiment, effective_baseline, metric=args.metric
    )
    print(
        format_comparison_report(
            comparison,
            decorrelation=args.decorrelation,
            clustering=args.clustering,
            p=args.p,
        )
    )


def cmd_find_significant(args: argparse.Namespace) -> None:
    """Find all experiments with statistically significant differences."""
    baselines, experiments = load_per_query(args.results)
    print(f"Loaded {len(experiments)} experiments from {args.results}")
    if baselines.whitening:
        k_ratios = [wb.k_ratio for wb in baselines.whitening]
        print(f"Whitening baselines available: k_ratios={k_ratios}")
    if baselines.cluster_isotropy:
        ci_configs = [
            f"n_clusters={ci.n_clusters}, n_pc={ci.n_pc}"
            for ci in baselines.cluster_isotropy
        ]
        print(f"Cluster isotropy baselines available: {ci_configs}")
    print(f"Testing all against baseline at alpha = {args.level} ...\n")

    results = find_significant_experiments(
        experiments,
        baselines,
        metric=args.metric,
        significance_level=args.level,
        direction=args.filter,
    )

    print(
        format_significant_table(
            results,
            metric=args.metric,
            significance_level=args.level,
            total_experiments=len(experiments),
        )
    )


def main() -> None:
    """Main entry point for significance testing CLI."""
    parser = argparse.ArgumentParser(
        description="Pairwise significance testing of IR metrics (experiment vs baseline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --results results.jsonl list
  %(prog)s --results results.jsonl evaluate_singular --decorrelation ortho --clustering kmeans --p 0.5
  %(prog)s --results results.jsonl find_significant --level 0.01
        """,
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to per-query JSONL file produced by hyperparameter_search",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- list ---
    subparsers.add_parser(
        "list",
        help="List all experiment configurations in the file",
    )

    # --- evaluate_singular ---
    eval_parser = subparsers.add_parser(
        "evaluate_singular",
        help="Compare a single experiment against the baseline",
    )
    eval_parser.add_argument(
        "--decorrelation",
        required=True,
        help="Decorrelation function name (exact match)",
    )
    eval_parser.add_argument(
        "--clustering",
        required=True,
        help="Clustering algorithm name (exact match)",
    )
    eval_parser.add_argument(
        "--p",
        type=float,
        required=True,
        help="Mixing parameter value",
    )
    eval_parser.add_argument(
        "--metric",
        default="NDCG@10",
        help="Metric to test (default: NDCG@10)",
    )

    # --- find_significant ---
    find_parser = subparsers.add_parser(
        "find_significant",
        help="Find all experiments with statistically significant differences",
    )
    find_parser.add_argument(
        "--level",
        type=float,
        default=0.05,
        help="Significance level (default: 0.05)",
    )
    find_parser.add_argument(
        "--metric",
        default="NDCG@10",
        help="Metric to test (default: NDCG@10)",
    )
    find_parser.add_argument(
        "--filter",
        choices=["any", "improvement", "degradation"],
        default="any",
        help="Filter by direction of change (default: any)",
    )

    args = parser.parse_args()

    commands = {
        "list": cmd_list,
        "evaluate_singular": cmd_evaluate_singular,
        "find_significant": cmd_find_significant,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
