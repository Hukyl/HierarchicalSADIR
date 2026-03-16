"""Clustering results analysis - best configurations identification."""

from collections import defaultdict
from typing import Any

from ..utils import (
    compute_composite_score,
    filter_reasonable_configs,
    get_reasonable_cluster_bounds,
)


def analyze_results(data: list[dict[str, Any]]) -> None:
    """Analyze clustering results and identify best configurations."""
    n_samples = data[0]["n_samples"]
    print(f"Dataset size: {n_samples} documents")
    print(f"Total configurations tested: {len(data)}\n")

    min_clusters, max_clusters = get_reasonable_cluster_bounds(n_samples)

    print(f"Reasonable cluster count range: {min_clusters} - {max_clusters}")
    print(
        f"(Configurations with clusters > {max_clusters} likely have noise point issues)\n"
    )

    reasonable_configs = filter_reasonable_configs(data)

    print(f"Configurations with reasonable cluster counts: {len(reasonable_configs)}")
    print(
        f"Configurations with too many clusters (> {max_clusters}): "
        f"{len(data) - len(reasonable_configs)}\n"
    )

    if len(reasonable_configs) == 0:
        print("WARNING: No configurations with reasonable cluster counts found!")
        print("This suggests all clustering algorithms are creating too many clusters.")
        print(
            "This is likely due to noise points being assigned to separate clusters.\n"
        )

        # Show best configurations regardless
        print("Top 10 configurations by silhouette score (all configurations):")
        sorted_all = sorted(data, key=lambda x: x["scores"]["silhouette"], reverse=True)
        for i, d in enumerate(sorted_all[:10], 1):
            print(f"{i:2d}. {d['algorithm']}")
            print(
                f"    Clusters: {d['n_clusters']}, Silhouette: {d['scores']['silhouette']:.4f}, "
                f"CH: {d['scores']['calinski_harabasz']:.2f}, "
                f"DB: {d['scores']['davies_bouldin']:.4f}"
            )
        return

    # Group by algorithm type
    algo_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in reasonable_configs:
        # Extract base algorithm name (first part before underscore)
        algo_name = d["algorithm"].split("_")[0]
        algo_groups[algo_name].append(d)

    print("Algorithm types with reasonable clusters:")
    for algo, configs in sorted(
        algo_groups.items(), key=lambda x: len(x[1]), reverse=True
    ):
        print(f"  {algo}: {len(configs)} configurations")
    print()

    # Analyze each algorithm type
    print("=" * 80)
    print("ANALYSIS BY ALGORITHM TYPE")
    print("=" * 80)

    for algo_name in sorted(algo_groups.keys()):
        configs = algo_groups[algo_name]
        print(f"\n{algo_name.upper()}")
        print("-" * 80)

        # Sort by composite score
        # For each metric: normalize and combine
        # Silhouette: higher is better (0-1 range)
        # Calinski-Harabasz: higher is better (normalize by max)
        # Davies-Bouldin: lower is better (invert: 1/(1+DB))

        # Filter out None values
        ch_values = [
            d["scores"]["calinski_harabasz"]
            for d in configs
            if d["scores"]["calinski_harabasz"] is not None
        ]
        db_values = [
            d["scores"]["davies_bouldin"]
            for d in configs
            if d["scores"]["davies_bouldin"] is not None
        ]

        max_ch = max(ch_values) if ch_values else 1.0
        max_db = max(db_values) if db_values else 1.0  # noqa: F841

        sorted_configs = sorted(
            configs,
            key=lambda d: compute_composite_score(d["scores"], max_ch),
            reverse=True,
        )

        print("Best 5 configurations (by composite score):")
        for i, d in enumerate(sorted_configs[:5], 1):
            score = compute_composite_score(d["scores"], max_ch)
            print(f"\n{i}. {d['algorithm']}")
            print(f"   Composite Score: {score:.4f}")
            print(f"   Clusters: {d['n_clusters']}")
            print(f"   Silhouette: {d['scores']['silhouette']:.4f} (higher better)")
            print(
                f"   Calinski-Harabasz: {d['scores']['calinski_harabasz']:.2f} "
                f"(higher better)"
            )
            print(
                f"   Davies-Bouldin: {d['scores']['davies_bouldin']:.4f} (lower better)"
            )
            print(f"   Hyperparameters: {d['hyperparameters']}")

    # Overall best configurations across all algorithms
    print("\n" + "=" * 80)
    print("OVERALL BEST CONFIGURATIONS")
    print("=" * 80)

    # Calculate composite scores for all reasonable configs
    ch_values_all = [
        d["scores"]["calinski_harabasz"]
        for d in reasonable_configs
        if d["scores"]["calinski_harabasz"] is not None
    ]
    db_values_all = [
        d["scores"]["davies_bouldin"]
        for d in reasonable_configs
        if d["scores"]["davies_bouldin"] is not None
    ]

    max_ch_all = max(ch_values_all) if ch_values_all else 1.0

    sorted_all = sorted(
        reasonable_configs,
        key=lambda d: compute_composite_score(d["scores"], max_ch_all),
        reverse=True,
    )

    print("\nTop 10 configurations overall:")
    for i, d in enumerate(sorted_all[:10], 1):
        score = compute_composite_score(d["scores"], max_ch_all)
        print(f"\n{i}. {d['algorithm']}")
        print(f"   Composite Score: {score:.4f}")
        print(f"   Clusters: {d['n_clusters']}")
        print(f"   Silhouette: {d['scores']['silhouette']:.4f}")
        print(f"   Calinski-Harabasz: {d['scores']['calinski_harabasz']:.2f}")
        print(f"   Davies-Bouldin: {d['scores']['davies_bouldin']:.4f}")
        print(f"   Hyperparameters: {d['hyperparameters']}")

    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)

    best = sorted_all[0]
    print("\n1. BEST OVERALL CONFIGURATION:")
    print(f"   Algorithm: {best['algorithm']}")
    print(f"   Hyperparameters: {best['hyperparameters']}")
    print(f"   Cluster count: {best['n_clusters']}")
    print("   Metrics:")
    print(f"     - Silhouette: {best['scores']['silhouette']:.4f}")
    print(f"     - Calinski-Harabasz: {best['scores']['calinski_harabasz']:.2f}")
    print(f"     - Davies-Bouldin: {best['scores']['davies_bouldin']:.4f}")

    # Find best by individual metrics (filtering None values)
    best_sil = max(
        reasonable_configs,
        key=lambda x: x["scores"]["silhouette"]
        if x["scores"]["silhouette"] is not None
        else -1,
    )
    best_ch = max(
        reasonable_configs,
        key=lambda x: x["scores"]["calinski_harabasz"]
        if x["scores"]["calinski_harabasz"] is not None
        else -1,
    )
    best_db = min(
        reasonable_configs,
        key=lambda x: x["scores"]["davies_bouldin"]
        if x["scores"]["davies_bouldin"] is not None
        else float("inf"),
    )

    print("\n2. BEST BY INDIVIDUAL METRICS:")
    print(
        f"   Best Silhouette: {best_sil['algorithm']} "
        f"(score: {best_sil['scores']['silhouette']:.4f})"
    )
    print(
        f"   Best Calinski-Harabasz: {best_ch['algorithm']} "
        f"(score: {best_ch['scores']['calinski_harabasz']:.2f})"
    )
    print(
        f"   Best Davies-Bouldin: {best_db['algorithm']} "
        f"(score: {best_db['scores']['davies_bouldin']:.4f})"
    )

    # Cluster count analysis
    cluster_counts = [d["n_clusters"] for d in reasonable_configs]
    avg_clusters = sum(cluster_counts) / len(cluster_counts)
    print("\n3. CLUSTER COUNT ANALYSIS:")
    print(f"   Average cluster count: {avg_clusters:.1f}")
    print(f"   Min cluster count: {min(cluster_counts)}")
    print(f"   Max cluster count: {max(cluster_counts)}")
    print(f"   Recommended range: {min_clusters} - {max_clusters}")
