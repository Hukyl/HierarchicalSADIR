"""Search space analysis - hyperparameter boundary analysis and extension recommendations."""

from collections import defaultdict
from typing import Any, Mapping

from src.evaluate.config_layer.formatting import extract_hyperparameters

from ..utils import filter_reasonable_configs


def analyze_hyperparameter_ranges(
    data: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Analyze the ranges of each hyperparameter and identify boundaries.

    Returns:
        Dictionary mapping hyperparameter names to their ranges and statistics.
    """
    # Group by algorithm type
    algo_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in data:
        algo_name = d["algorithm"].split("_")[0]
        algo_groups[algo_name].append(d)

    hyperparam_ranges: dict[str, dict[str, Any]] = {}

    for algo_name, configs in algo_groups.items():
        # Extract all hyperparameters for this algorithm type
        all_params: dict[str, list[tuple[float | int, dict]]] = defaultdict(list)

        for config in configs:
            params = extract_hyperparameters(config["algorithm"])
            for key, value in params.items():
                if isinstance(value, (int, float)):
                    all_params[key].append((value, config["scores"]))

        # Analyze each hyperparameter
        algo_ranges: dict[str, Any] = {}
        for param_name, values_scores in all_params.items():
            values = [v[0] for v in values_scores]
            scores = [v[1] for v in values_scores]

            if not values:
                continue

            min_val = min(values)
            max_val = max(values)
            unique_vals = sorted(set(values))

            # Find best score at each boundary
            min_val_configs = [(v, s) for v, s in zip(values, scores) if v == min_val]
            max_val_configs = [(v, s) for v, s in zip(values, scores) if v == max_val]

            # Get best scores at boundaries
            def get_best_silhouette(
                configs: list[tuple[float | int, dict]],
            ) -> float | None:
                if not configs:
                    return None
                # Filter out None scores
                valid_configs = [
                    (v, s) for v, s in configs if s and s.get("silhouette") is not None
                ]
                if not valid_configs:
                    return None
                best = max(valid_configs, key=lambda x: x[1].get("silhouette", 0))
                return best[1].get("silhouette")

            best_sil_at_min = get_best_silhouette(min_val_configs)
            best_sil_at_max = get_best_silhouette(max_val_configs)

            algo_ranges[param_name] = {
                "min": min_val,
                "max": max_val,
                "unique_values": unique_vals,
                "n_unique": len(unique_vals),
                "best_silhouette_at_min": best_sil_at_min,
                "best_silhouette_at_max": best_sil_at_max,
            }

        hyperparam_ranges[algo_name] = algo_ranges

    return hyperparam_ranges


def analyze_trends_near_boundaries(
    data: list[dict[str, Any]], hyperparam_ranges: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """
    Analyze trends near hyperparameter boundaries to identify extension opportunities.

    Returns:
        Dictionary mapping algorithm types to lists of extension recommendations.
    """
    recommendations: dict[str, list[dict[str, Any]]] = defaultdict(list)

    reasonable_configs = filter_reasonable_configs(data)

    # Group by algorithm type
    algo_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in reasonable_configs:
        algo_name = d["algorithm"].split("_")[0]
        algo_groups[algo_name].append(d)

    for algo_name, configs in algo_groups.items():
        if algo_name not in hyperparam_ranges:
            continue

        algo_params = hyperparam_ranges[algo_name]

        for param_name, param_info in algo_params.items():
            min_val = param_info["min"]
            max_val = param_info["max"]
            unique_vals = param_info["unique_values"]

            # Get configurations at min and max boundaries
            min_configs = [
                d
                for d in configs
                if extract_hyperparameters(d["algorithm"]).get(param_name) == min_val
            ]
            max_configs = [
                d
                for d in configs
                if extract_hyperparameters(d["algorithm"]).get(param_name) == max_val
            ]

            # Analyze trends: compare performance at boundaries vs. middle values
            # For each boundary, check if extending might help

            # Check minimum boundary
            if len(unique_vals) >= 3:
                # Get second-smallest value
                second_min = unique_vals[1] if len(unique_vals) > 1 else min_val
                second_min_configs = [
                    d
                    for d in configs
                    if extract_hyperparameters(d["algorithm"]).get(param_name)
                    == second_min
                ]

                if min_configs and second_min_configs:
                    min_sil = max(
                        (
                            d["scores"]["silhouette"]
                            for d in min_configs
                            if d["scores"].get("silhouette") is not None
                        ),
                        default=0,
                    )
                    second_min_sil = max(
                        (
                            d["scores"]["silhouette"]
                            for d in second_min_configs
                            if d["scores"].get("silhouette") is not None
                        ),
                        default=0,
                    )

                    # If second_min performs better, extending downward might help
                    if second_min_sil > min_sil and min_val > 0:
                        improvement = second_min_sil - min_sil
                        recommendations[algo_name].append(
                            {
                                "parameter": param_name,
                                "boundary": "min",
                                "current_value": min_val,
                                "trend": "improving_downward",
                                "improvement_potential": improvement,
                                "recommendation": f"Extend {param_name} below {min_val}",
                            }
                        )

            # Check maximum boundary
            if len(unique_vals) >= 3:
                # Get second-largest value
                second_max = unique_vals[-2] if len(unique_vals) > 1 else max_val
                second_max_configs = [
                    d
                    for d in configs
                    if extract_hyperparameters(d["algorithm"]).get(param_name)
                    == second_max
                ]

                if max_configs and second_max_configs:
                    max_sil = max(
                        (
                            d["scores"]["silhouette"]
                            for d in max_configs
                            if d["scores"].get("silhouette") is not None
                        ),
                        default=0,
                    )
                    second_max_sil = max(
                        (
                            d["scores"]["silhouette"]
                            for d in second_max_configs
                            if d["scores"].get("silhouette") is not None
                        ),
                        default=0,
                    )

                    # If second_max performs better, extending upward might help
                    if second_max_sil > max_sil:
                        improvement = second_max_sil - max_sil
                        recommendations[algo_name].append(
                            {
                                "parameter": param_name,
                                "boundary": "max",
                                "current_value": max_val,
                                "trend": "improving_upward",
                                "improvement_potential": improvement,
                                "recommendation": f"Extend {param_name} above {max_val}",
                            }
                        )

            # Check if best performance is at boundary
            all_configs_with_param = [
                d
                for d in configs
                if param_name in extract_hyperparameters(d["algorithm"])
            ]

            if all_configs_with_param:
                # Find best configuration
                best_config = max(
                    all_configs_with_param,
                    key=lambda x: x["scores"].get("silhouette", 0)
                    if x["scores"].get("silhouette") is not None
                    else 0,
                )
                best_param_val = extract_hyperparameters(best_config["algorithm"])[
                    param_name
                ]
                best_sil = best_config["scores"].get("silhouette")
                if best_sil is None:
                    best_sil = 0

                # If best is at max boundary, consider extending
                if best_param_val == max_val and best_sil > 0:
                    recommendations[algo_name].append(
                        {
                            "parameter": param_name,
                            "boundary": "max",
                            "current_value": max_val,
                            "trend": "best_at_boundary",
                            "best_score": best_sil,
                            "recommendation": (
                                f"Best performance at max {param_name}={max_val}, "
                                f"consider extending"
                            ),
                        }
                    )

                # If best is at min boundary, consider extending downward
                if best_param_val == min_val and best_sil > 0 and min_val > 0:
                    recommendations[algo_name].append(
                        {
                            "parameter": param_name,
                            "boundary": "min",
                            "current_value": min_val,
                            "trend": "best_at_boundary",
                            "best_score": best_sil,
                            "recommendation": (
                                f"Best performance at min {param_name}={min_val}, "
                                f"consider extending downward"
                            ),
                        }
                    )

    return recommendations


def analyze_parameter_performance_curves(
    data: list[dict[str, Any]],
) -> Mapping[str, Mapping[str, list[tuple[float, float]]]]:
    """
    Create performance curves for each hyperparameter.

    Returns:
        Dictionary mapping (algorithm, parameter) to list of (value, score) tuples.
    """
    reasonable_configs = filter_reasonable_configs(data)

    curves: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for config in reasonable_configs:
        algo_name = config["algorithm"].split("_")[0]
        params = extract_hyperparameters(config["algorithm"])
        silhouette = config["scores"].get("silhouette")

        if silhouette is None:
            continue

        for param_name, param_value in params.items():
            if isinstance(param_value, (int, float)):
                curves[algo_name][param_name].append((param_value, silhouette))

    # Sort by parameter value for each curve
    for algo_name in curves:
        for param_name in curves[algo_name]:
            curves[algo_name][param_name].sort(key=lambda x: x[0])

    return curves


def print_search_space_analysis(
    data: list[dict[str, Any]],
    hyperparam_ranges: dict[str, dict[str, Any]],
    recommendations: dict[str, list[dict[str, Any]]],
    performance_curves: Mapping[str, Mapping[str, list[tuple[float, float]]]],
) -> None:
    """Print comprehensive analysis of search space."""
    print("=" * 80)
    print("HYPERPARAMETER SEARCH SPACE ANALYSIS")
    print("=" * 80)
    print()

    # Print current search space boundaries
    print("CURRENT SEARCH SPACE BOUNDARIES")
    print("-" * 80)
    for algo_name in sorted(hyperparam_ranges.keys()):
        print(f"\n{algo_name.upper()}")
        algo_params = hyperparam_ranges[algo_name]
        for param_name in sorted(algo_params.keys()):
            param_info = algo_params[param_name]
            print(f"  {param_name}:")
            print(f"    Range: [{param_info['min']}, {param_info['max']}]")
            print(f"    Unique values: {param_info['n_unique']}")
            if param_info["best_silhouette_at_min"] is not None:
                print(
                    f"    Best silhouette at min: "
                    f"{param_info['best_silhouette_at_min']:.4f}"
                )
            if param_info["best_silhouette_at_max"] is not None:
                print(
                    f"    Best silhouette at max: "
                    f"{param_info['best_silhouette_at_max']:.4f}"
                )

    # Print recommendations
    print("\n" + "=" * 80)
    print("EXTENSION RECOMMENDATIONS")
    print("=" * 80)

    if not recommendations:
        print("\nNo clear extension opportunities identified.")
        print("Current search space boundaries appear adequate.")
    else:
        for algo_name in sorted(recommendations.keys()):
            algo_recs = recommendations[algo_name]
            if not algo_recs:
                continue

            print(f"\n{algo_name.upper()}")
            print("-" * 80)

            # Group by parameter
            by_param: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in algo_recs:
                by_param[rec["parameter"]].append(rec)

            for param_name in sorted(by_param.keys()):
                param_recs = by_param[param_name]
                print(f"\n  Parameter: {param_name}")

                for rec in param_recs:
                    print(f"    - {rec['recommendation']}")
                    if "improvement_potential" in rec:
                        print(
                            f"      Potential improvement: "
                            f"{rec['improvement_potential']:.4f} silhouette"
                        )
                    if "best_score" in rec:
                        print(f"      Best score at boundary: {rec['best_score']:.4f}")

    # Print performance curve analysis
    print("\n" + "=" * 80)
    print("PERFORMANCE CURVE ANALYSIS")
    print("=" * 80)

    for algo_name in sorted(performance_curves.keys()):
        algo_curves = performance_curves[algo_name]
        if not algo_curves:
            continue

        print(f"\n{algo_name.upper()}")
        print("-" * 80)

        for param_name in sorted(algo_curves.keys()):
            curve = algo_curves[param_name]
            if len(curve) < 3:
                continue

            # Analyze trend at boundaries
            first_val, first_score = curve[0]
            last_val, last_score = curve[-1]  # noqa: F841

            # Check if there's a clear trend
            # Get average of first 20% and last 20%
            n_points = len(curve)
            n_boundary = max(1, n_points // 5)

            first_avg = sum(s for _, s in curve[:n_boundary]) / n_boundary
            last_avg = sum(s for _, s in curve[-n_boundary:]) / n_boundary

            print(f"\n  {param_name}:")
            print(f"    Range: [{first_val}, {curve[-1][0]}]")
            print(f"    First 20% avg silhouette: {first_avg:.4f}")
            print(f"    Last 20% avg silhouette: {last_avg:.4f}")

            if last_avg > first_avg + 0.01:
                print(
                    f"    -> TREND: Improving toward max boundary "
                    f"(diff: {last_avg - first_avg:.4f})"
                )
                print(
                    f"    -> RECOMMENDATION: Consider extending {param_name} "
                    f"above {curve[-1][0]}"
                )
            elif first_avg > last_avg + 0.01:
                print(
                    f"    -> TREND: Improving toward min boundary "
                    f"(diff: {first_avg - last_avg:.4f})"
                )
                if first_val > 0:
                    print(
                        f"    -> RECOMMENDATION: Consider extending {param_name} "
                        f"below {first_val}"
                    )
            else:
                print("    -> TREND: No clear boundary trend")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    total_recommendations = sum(len(recs) for recs in recommendations.values())

    if total_recommendations == 0:
        print("\n[OK] No extension opportunities identified.")
        print("  Current search space appears comprehensive.")
        print("  All hyperparameter boundaries show no clear improvement trends.")
    else:
        print(f"\n[!] Found {total_recommendations} potential extension opportunities:")
        for algo_name, recs in recommendations.items():
            if recs:
                print(f"  - {algo_name}: {len(recs)} recommendations")

        print("\nPriority recommendations (best at boundary):")
        for algo_name, recs in recommendations.items():
            best_at_boundary = [r for r in recs if r.get("trend") == "best_at_boundary"]
            for rec in best_at_boundary[:3]:  # Top 3 per algorithm
                print(f"  - {algo_name}.{rec['parameter']}: {rec['recommendation']}")
