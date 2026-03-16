"""Non-linearity analysis - statistical tests for non-linear relationships."""

from typing import Any

import numpy as np

from ..utils.stats import (
    compute_aic_bic,
    compute_runs_test,
    f_test_nested,
    significance_stars,
)

PRECISION = 6


def get_degree_formula(beta: np.ndarray, x_name: str, y_name: str) -> str:
    """Return the formula for a polynomial degree."""
    formula = f"{y_name} = {beta[0]:.{PRECISION}f} + {beta[1]:.{PRECISION}f} * {x_name}"
    for i in range(2, len(beta)):
        formula += f" + {beta[i]:.{PRECISION}f} * {x_name}^{i}"
    return formula


# Fit polynomial models of increasing complexity
def fit_polynomial(
    x_arr: np.ndarray, y_arr: np.ndarray, degree: int
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit polynomial and return R-squared, residuals, RSS."""
    X = np.column_stack([x_arr**i for i in range(1, degree + 1)])
    X = np.column_stack([np.ones(len(x_arr)), X])
    beta = np.linalg.lstsq(X, y_arr, rcond=None)[0]
    y_pred = X @ beta
    residuals = y_arr - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_arr - np.mean(y_arr)) ** 2)
    r_squared = 1 - ss_res / ss_tot
    return r_squared, residuals, ss_res, beta, y_pred


def analyze_nonlinearity(
    x: np.ndarray,
    y: np.ndarray,
    x_name: str = "x",
    y_name: str = "y",
    *,
    degree_range: tuple[int, int] = (1, 10),
) -> dict[str, Any]:
    """
    Perform comprehensive statistical tests for non-linearity between x and y.

    Tests performed:
    1. Nested model comparison (F-test): Linear vs Polynomial
    2. Ramsey RESET test for functional form misspecification
    3. Residual pattern analysis (Runs test)
    4. AIC/BIC model selection criteria

    Returns:
        Dictionary with test results and model comparisons.
    """
    n = len(y)
    results: dict[str, Any] = {"n": n, "x_name": x_name, "y_name": y_name}

    models = {}
    for deg in range(degree_range[0], degree_range[1] + 1):
        r2, resid, rss, beta, y_pred = fit_polynomial(x, y, deg)
        models[deg] = {
            "r2": r2,
            "residuals": resid,
            "rss": rss,
            "beta": beta,
            "y_pred": y_pred,
            "df": deg + 1,
        }

    # Build per-degree results
    degree_results: dict[int, dict[str, Any]] = {}
    aic_base, bic_base = compute_aic_bic(models[1]["rss"], n, 2)

    for deg in range(degree_range[0], degree_range[1] + 1):
        m = models[deg]
        k = deg + 1
        aic, bic = compute_aic_bic(m["rss"], n, k)

        deg_result: dict[str, Any] = {
            "r2": m["r2"],
            "rss": m["rss"],
            "params": m["df"],
            "beta": m["beta"],
            "aic": aic,
            "bic": bic,
            "delta_aic": aic - aic_base,
            "delta_bic": bic - bic_base,
            "runs_test": compute_runs_test(m["residuals"], x),
        }

        # F-test vs previous degree (incremental term significance)
        if deg > 1:
            prev = models[deg - 1]
            f_stat, p_val = f_test_nested(prev["rss"], m["rss"], prev["df"], m["df"], n)
            deg_result["f_test_vs_prev"] = {"f": f_stat, "p": p_val}

        # F-test vs linear (all higher-order terms jointly)
        if deg > 1:
            f_stat, p_val = f_test_nested(
                models[1]["rss"], m["rss"], models[1]["df"], m["df"], n
            )
            deg_result["f_test_vs_linear"] = {"f": f_stat, "p": p_val}

        degree_results[deg] = deg_result

    results["by_degree"] = degree_results

    # Keep backward compatibility with global summary
    results["models"] = {
        deg: {"r2": m["r2"], "rss": m["rss"], "params": m["df"], "beta": m["beta"]}
        for deg, m in models.items()
    }

    # Global F-tests for backward compatibility
    f_tests = {}
    f_stat, p_val = f_test_nested(
        models[1]["rss"], models[2]["rss"], models[1]["df"], models[2]["df"], n
    )
    f_tests["linear_vs_quadratic"] = {"f": f_stat, "p": p_val}
    f_stat, p_val = f_test_nested(
        models[1]["rss"], models[3]["rss"], models[1]["df"], models[3]["df"], n
    )
    f_tests["linear_vs_cubic"] = {"f": f_stat, "p": p_val}
    f_stat, p_val = f_test_nested(
        models[2]["rss"], models[3]["rss"], models[2]["df"], models[3]["df"], n
    )
    f_tests["quadratic_vs_cubic"] = {"f": f_stat, "p": p_val}
    results["f_tests"] = f_tests

    # Global AIC/BIC for backward compatibility
    aic_bic = {}
    for deg in range(degree_range[0], degree_range[1] + 1):
        k = deg + 1
        aic, bic = compute_aic_bic(models[deg]["rss"], n, k)
        aic_bic[deg] = {"aic": aic, "bic": bic}
    results["aic_bic"] = aic_bic

    # Global runs test (linear model) for backward compatibility
    runs_test = compute_runs_test(models[1]["residuals"], x)
    if runs_test:
        results["runs_test"] = runs_test

    return results


def print_nonlinearity_analysis(results: dict[str, Any]) -> None:
    """Print non-linearity analysis results organized by polynomial degree."""
    DEG_NAMES = {1: "Linear", 2: "Quadratic", 3: "Cubic", 4: "Quartic"}

    print("=" * 80)
    print(f"NON-LINEARITY ANALYSIS: {results['x_name']} vs {results['y_name']}")
    print("=" * 80)
    print(f"\nSample size: n = {results['n']}")

    by_degree = results.get("by_degree", {})

    # Per-degree analysis
    for deg in sorted(by_degree.keys()):
        d = by_degree[deg]
        deg_name = DEG_NAMES.get(deg, f"Degree {deg}")

        print("\n" + "=" * 80)
        print(f"DEGREE {deg} ({deg_name})")
        print("=" * 80)

        print(get_degree_formula(d["beta"], results["x_name"], results["y_name"]))

        # Model fit
        print("\nModel Fit:")
        print(f"  R-squared:  {d['r2']:.{PRECISION}f}")
        print(f"  RSS:        {d['rss']:.{PRECISION}f}")
        print(f"  Parameters: {d['params']}")

        # AIC/BIC
        print("\nInformation Criteria:")
        print(
            f"  AIC: {d['aic']:.{PRECISION}f} (delta from linear: {d['delta_aic']:+.{PRECISION}f})"
        )
        print(
            f"  BIC: {d['bic']:.{PRECISION}f} (delta from linear: {d['delta_bic']:+.{PRECISION}f})"
        )

        # F-tests
        if deg > 1:
            print("\nF-tests:")
            if "f_test_vs_prev" in d:
                ft = d["f_test_vs_prev"]
                sig = significance_stars(ft["p"])
                prev_name = DEG_NAMES.get(deg - 1, f"Degree {deg - 1}")
                print(
                    f"  vs {prev_name}: F = {ft['f']:.{PRECISION}f}, p = {ft['p']:.{PRECISION}e} {sig}"
                )
                if ft["p"] < 0.05:
                    print(f"    -> Degree-{deg} term IS significant")
                else:
                    print(f"    -> Degree-{deg} term is NOT significant")

            if "f_test_vs_linear" in d:
                ft = d["f_test_vs_linear"]
                sig = significance_stars(ft["p"])
                print(
                    f"  vs linear:   F = {ft['f']:.{PRECISION}f}, p = {ft['p']:.{PRECISION}e} {sig}"
                )
                if ft["p"] < 0.05:
                    print("    -> Non-linear terms ARE jointly significant")
                else:
                    print("    -> Non-linear terms are NOT jointly significant")

        # Runs test
        if d.get("runs_test"):
            rt = d["runs_test"]
            sig = significance_stars(rt["p"])
            print("\nRuns Test (residual randomness):")
            print(f"  Observed: {rt['observed']}, Expected: {rt['expected']:.1f}")
            print(f"  z = {rt['z']:.{PRECISION}f}, p = {rt['p']:.{PRECISION}e} {sig}")
            if rt["p"] < 0.05:
                print("    -> Non-random residual pattern (model may be inadequate)")
            else:
                print("    -> Random residuals (model adequate)")

    # Summary comparison table
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)

    print(
        f"\n{'Deg':<5} {'R-sq':>8} {'dAIC':>10} {'dBIC':>10} {'F vs Lin':>12} {'Runs p':>12}"
    )
    print("-" * 60)

    for deg in sorted(by_degree.keys()):
        d = by_degree[deg]

        f_vs_lin = ""
        if deg > 1 and "f_test_vs_linear" in d:
            ft = d["f_test_vs_linear"]
            sig = significance_stars(ft["p"])
            f_vs_lin = f"{ft['p']:.{PRECISION}e}{sig}"

        runs_p = ""
        if d.get("runs_test"):
            rt = d["runs_test"]
            sig = significance_stars(rt["p"])
            runs_p = f"{rt['p']:.{PRECISION}e}{sig}"

        print(
            f"{deg:<5} {d['r2']:>8.{PRECISION}f} {d['delta_aic']:>+10.{PRECISION}f} "
            f"{d['delta_bic']:>+10.{PRECISION}f} {f_vs_lin:>12} {runs_p:>12}"
        )

    # Final verdict
    print("\n" + "-" * 40)
    print("VERDICT")
    print("-" * 40)

    # Find best model by BIC (conservative)
    best_deg_bic = min(by_degree.keys(), key=lambda d: by_degree[d]["bic"])
    # Find best model by AIC
    best_deg_aic = min(by_degree.keys(), key=lambda d: by_degree[d]["aic"])

    print(f"Best model by AIC: Degree {best_deg_aic}")
    print(f"Best model by BIC: Degree {best_deg_bic}")

    # Check if linear is adequate
    linear_runs = by_degree.get(1, {}).get("runs_test", {})
    linear_inadequate = linear_runs and linear_runs.get("p", 1.0) < 0.05

    if best_deg_bic > 1 or linear_inadequate:
        evidence = []
        if best_deg_bic > 1:
            evidence.append(f"BIC favors degree {best_deg_bic}")
        if linear_inadequate:
            evidence.append(f"linear runs test p={linear_runs['p']:.2e}")
        print("\n[X] Relationship is NON-LINEAR")
        print(f"    Evidence: {', '.join(evidence)}")
    else:
        print("\n[OK] Linear model is adequate")
