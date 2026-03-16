"""Visualization functions for IR dependence / correlation analysis."""

from pathlib import Path
from typing import Any

import matplotlib.cm as cm
import numpy as np
from scipy import stats

from ..utils import compute_composite_score, _apply_plot_style
from .nonlinearity import analyze_nonlinearity


def prepare_visualization_data(results: list[dict]) -> dict[str, Any]:
    """Aggregate results: per unique clustering config, find best NDCG@10 across p."""
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    for r in results:
        cs = r.get("clustering_scores", {})
        ir = r.get("ir_metrics", {})
        if not cs or cs.get("silhouette") is None:
            continue

        clustering_name = r.get("clustering", "")
        config_key = (clustering_name, r.get("n_clusters", 0))

        ndcg_val = ir.get("ndcg@10", 0)

        if config_key not in configs or ndcg_val > configs[config_key]["ndcg"]:
            name = clustering_name
            if "pca_hdbscan" in name:
                algo = "pca_hdbscan"
                family = "hdbscan"
            elif "pca_kmeans" in name:
                algo = "pca_kmeans"
                family = "kmeans"
            elif "hdbscan" in name:
                algo = "hdbscan"
                family = "hdbscan"
            elif "kmeans" in name:
                algo = "kmeans"
                family = "kmeans"
            else:
                algo = "other"
                family = "other"

            configs[config_key] = {
                "ndcg": ndcg_val,
                "silhouette": cs["silhouette"],
                "calinski_harabasz": cs.get("calinski_harabasz") or 0,
                "davies_bouldin": cs.get("davies_bouldin") or 0,
                "composite": compute_composite_score(cs),
                "n_clusters": r.get("n_clusters", 0),
                "algo": algo,
                "family": family,
            }

    return {"configs": list(configs.values())}


def create_visualizations(
    results: list[dict], analysis: dict[str, Any], output_dir: str
) -> None:
    """Generate all three visualization figures."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        }
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    viz_data = prepare_visualization_data(results)
    configs = viz_data["configs"]

    _plot_simpsons_paradox(configs, output_path, plt)
    _plot_ndcg_by_nclusters(configs, output_path, plt)
    _plot_variance_explained(analysis, output_path, plt)


def _plot_simpsons_paradox(configs: list[dict], output_path: Path, plt: Any) -> None:
    """Figure 1: Simpson's Paradox scatter plot."""
    fig, ax = plt.subplots(figsize=(6, 4))
    _apply_plot_style(ax)

    markers = {
        "hdbscan": "o",
        "pca_hdbscan": "^",
        "kmeans": "s",
        "pca_kmeans": "D",
    }
    family_colors = {"kmeans": "tab:blue", "hdbscan": "tab:red"}
    family_labels = {"kmeans": "K-Means family", "hdbscan": "HDBSCAN family"}

    # Plot points by algo
    for algo, marker in markers.items():
        subset = [c for c in configs if c["algo"] == algo]
        if not subset:
            continue
        family = subset[0]["family"]
        ax.scatter(
            [c["silhouette"] for c in subset],
            [c["ndcg"] for c in subset],
            c=family_colors.get(family, "gray"),
            marker=marker,
            s=30,
            alpha=0.6,
            label=algo.replace("_", "+").upper(),
            zorder=3,
        )

    # Per-family regression lines
    all_sil = np.array([c["silhouette"] for c in configs])
    all_ndcg = np.array([c["ndcg"] for c in configs])

    for family, color in family_colors.items():
        subset = [c for c in configs if c["family"] == family]
        if len(subset) < 3:
            continue
        x = np.array([c["silhouette"] for c in subset])
        y = np.array([c["ndcg"] for c in subset])
        slope, intercept, r_val, _, _ = stats.linregress(x, y)

        x_range = np.linspace(x.min(), x.max(), 50)
        y_pred = slope * x_range + intercept

        # 95% confidence band
        n = len(x)
        x_mean = x.mean()
        se = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / (n - 2)) * np.sqrt(
            1 / n + (x_range - x_mean) ** 2 / np.sum((x - x_mean) ** 2)
        )
        t_crit = stats.t.ppf(0.975, n - 2)

        ax.plot(
            x_range,
            y_pred,
            color=color,
            linewidth=1.5,
            label=f"{family_labels[family]} (r={r_val:.3f})",
            zorder=4,
        )
        ax.fill_between(
            x_range,
            y_pred - t_crit * se,
            y_pred + t_crit * se,
            color=color,
            alpha=0.1,
            zorder=2,
        )

    # Overall regression (dashed gray)
    if len(all_sil) > 2:
        slope, intercept, r_val, _, _ = stats.linregress(all_sil, all_ndcg)
        x_range = np.linspace(all_sil.min(), all_sil.max(), 50)
        ax.plot(
            x_range,
            slope * x_range + intercept,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"Overall (r={r_val:.3f})",
            zorder=4,
        )

    ax.set_xlabel("Silhouette Score")
    ax.set_ylabel("Best NDCG@10")
    ax.set_title("Simpson's Paradox: Silhouette Score vs NDCG@10")
    ax.legend(loc="best", framealpha=0.9)

    fig.tight_layout(pad=1.0)
    for ext in ("pdf", "png"):
        path = output_path / f"simpsons_paradox_scatter.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close(fig)


def _plot_ndcg_by_nclusters(configs: list[dict], output_path: Path, plt: Any) -> None:
    """Figure 2: NDCG@10 scatter plot vs n_clusters with polynomial fit."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig, ax = plt.subplots(figsize=(6, 4))
    _apply_plot_style(ax)

    n_clusters = np.array([c["n_clusters"] for c in configs])
    ndcg_vals = np.array([c["ndcg"] for c in configs])
    sil_vals = np.array([c["silhouette"] for c in configs])

    # Prepare colormap based on silhouette
    norm = Normalize(vmin=sil_vals.min(), vmax=sil_vals.max())
    cmap = plt.cm.viridis

    # Scatter plot with log-scale x-axis
    ax.scatter(
        n_clusters,
        ndcg_vals,
        c=[cmap(norm(s)) for s in sil_vals],
        s=15,
        alpha=0.7,
        zorder=3,
    )
    ax.set_xscale("log")

    # Polynomial fit in log-space (degree 2 and 3), pick best by AIC
    log_nc = np.log(n_clusters)
    nl_results = analyze_nonlinearity(
        log_nc, ndcg_vals, "log(n_clusters)", "NDCG@10", degree_range=(1, 4)
    )

    # Provide a distinct color for each degree using a colormap

    colormap = cm.get_cmap("tab10", len(nl_results["by_degree"]))

    for idx, (deg, value) in enumerate(nl_results["by_degree"].items()):
        x_smooth = np.linspace(log_nc.min(), log_nc.max(), 200)
        y_smooth = [
            np.polyval(
                np.array(
                    list(value["beta"])[::-1]
                ),  # coefficients are in reverse order
                x,
            )
            for x in x_smooth
        ]
        ax.plot(
            np.exp(x_smooth),
            y_smooth,
            color=colormap(idx),
            linewidth=1.5,
            zorder=4,
            label=f"Poly (deg {deg}), AIC={value['aic']:.3f}",
        )

    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("NDCG@10")
    ax.set_title("NDCG@10 vs. Number of Clusters")
    ax.legend(fontsize=8)

    # Colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Silhouette Score")

    # limit the y-axis to the range of the data
    min_y, max_y = ndcg_vals.min(), ndcg_vals.max()
    range_y = max_y - min_y
    ax.set_ylim(
        min_y - range_y * 0.05,  # min - 5% of range
        max_y + range_y * 0.05,  # max + 5% of range
    )

    fig.tight_layout(pad=1.0)
    for ext in ("pdf", "png"):
        path = output_path / f"ndcg_by_nclusters.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close(fig)


def _plot_variance_explained(
    analysis: dict[str, Any], output_path: Path, plt: Any
) -> None:
    """Figure 3: Incremental R-squared decomposition bar chart."""
    fig, ax = plt.subplots(figsize=(6, 4))
    _apply_plot_style(ax)

    vd = analysis["variance_decomposition"]
    # Show the incremental contribution of each component
    items = [
        ("p parameter", vd["p_only"], "lightsteelblue"),
        ("log(n_clusters)", vd["p_plus_log_ncl"] - vd["p_only"], "tab:blue"),
        (
            "Nonlinear n_clusters\n(poly deg 2-3)",
            vd["p_plus_poly3_ncl"] - vd["p_plus_log_ncl"],
            "steelblue",
        ),
        ("Silhouette\n(after controls)", vd["incremental_sil"], "0.6"),
        ("Davies-Bouldin\n(after controls)", vd["incremental_db"], "0.6"),
    ]
    names = [name for name, _, _ in items]
    values = [val for _, val, _ in items]
    colors = [c for _, _, c in items]

    y_pos = range(len(names))
    bars = ax.barh(list(y_pos), values, color=colors, edgecolor="none", zorder=3)

    # Value labels
    for bar, val in zip(bars, values):
        label_x = max(bar.get_width() + 0.002, 0.005)
        ax.text(
            label_x,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({val * 100:.1f}%)",
            va="center",
            fontsize=8,
        )

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names)
    ax.set_xlabel("Incremental R-squared")
    ax.set_title("Incremental Variance in NDCG@10 Explained by Each Factor")
    ax.invert_yaxis()

    fig.tight_layout(pad=1.0)
    for ext in ("pdf", "png"):
        path = output_path / f"variance_explained.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close(fig)
