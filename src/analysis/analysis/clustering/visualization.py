"""Clustering results and hyperparameter visualization functions."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.evaluate.config_layer.formatting import get_algorithm_type

from ..utils import (
    _apply_plot_style,
    compute_composite_score,
    filter_reasonable_configs,
)


def prepare_clustering_dataframe(
    data: list[dict[str, Any]],
) -> "pd.DataFrame":
    """Convert clustering results to pandas DataFrame for visualization.

    Args:
        data: List of clustering result dictionaries from clustering_search.

    Returns:
        DataFrame with algorithm, metrics, and hyperparameters (filtered to
        configurations with reasonable cluster counts).
    """

    records = []
    for d in data:
        algo = get_algorithm_type(d["algorithm"])
        hp = d.get("hyperparameters", {})

        records.append(
            {
                "algorithm": algo,
                "n_clusters": d["n_clusters"],
                "n_samples": d["n_samples"],
                "silhouette": d["scores"].get("silhouette"),
                "calinski_harabasz": d["scores"].get("calinski_harabasz"),
                "davies_bouldin": d["scores"].get("davies_bouldin"),
                "n_components": hp.get("components") or hp.get("n_components"),
                "min_cluster_size": hp.get("size") or hp.get("min_cluster_size"),
                "min_samples": hp.get("samples") or hp.get("min_samples"),
                "cluster_selection_epsilon": hp.get("epsilon")
                or hp.get("cluster_selection_epsilon"),
                "n_init": hp.get("init") or hp.get("n_init"),
                "n_neighbors": hp.get("neighbors") or hp.get("n_neighbors"),
                "eps": hp.get("eps"),
                "min_dist": hp.get("dist") or hp.get("min_dist"),
            }
        )

    df = pd.DataFrame(records)

    # Filter using shared utility
    valid_indices = [
        i for i, d in enumerate(data) if d in filter_reasonable_configs(data)
    ]
    df = df.iloc[valid_indices].copy()

    # Compute composite score using shared utility
    ch_max = df["calinski_harabasz"].max() or 1.0
    df["composite"] = df.apply(
        lambda r: compute_composite_score(
            {
                "silhouette": r["silhouette"],
                "calinski_harabasz": r["calinski_harabasz"],
                "davies_bouldin": r["davies_bouldin"],
            },
            ch_max,
        ),
        axis=1,
    )

    return df


def create_clustering_visualizations(
    data: list[dict[str, Any]], output_dir: str
) -> None:
    """Generate all clustering visualization plots.

    Args:
        data: List of clustering result dictionaries.
        output_dir: Directory to save plot files.
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        }
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = prepare_clustering_dataframe(data)
    print(f"  Prepared {len(df)} valid configurations")

    _plot_algorithm_boxplots(df, output_path, plt)
    _plot_silhouette_vs_nclusters(df, output_path, plt)
    _plot_metric_pairplot(df, output_path, plt)
    _plot_metric_correlations(df, output_path, plt)
    _plot_pca_heatmap(df, output_path, plt)
    _plot_composite_violin(df, output_path, plt)
    _plot_pareto_frontier(df, output_path, plt)
    _plot_nclusters_histogram(df, output_path, plt)
    _plot_best_configs_bar(df, output_path, plt)


def _plot_algorithm_boxplots(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Box plots comparing metrics across algorithms."""

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics = [
        ("silhouette", "Silhouette Score", "Higher = Better"),
        ("calinski_harabasz", "Calinski-Harabasz Index", "Higher = Better"),
        ("davies_bouldin", "Davies-Bouldin Index", "Lower = Better"),
    ]

    algo_order = (
        df.groupby("algorithm")["silhouette"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    for ax, (metric, title, direction) in zip(axes, metrics):
        metric_df = df[df[metric].notna()].copy()
        if metric == "davies_bouldin":
            metric_df = metric_df[metric_df[metric] < 10]

        sns.boxplot(
            data=metric_df,
            x="algorithm",
            y=metric,
            hue="algorithm",
            order=algo_order,
            ax=ax,
            palette="husl",
            legend=False,
        )
        ax.set_xlabel("")
        ax.set_ylabel(title)
        ax.set_title(f"{title}\n({direction})")
        ax.tick_params(axis="x", rotation=45)
        _apply_plot_style(ax)

    fig.suptitle("Clustering Metrics by Algorithm", fontsize=14, y=1.02)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"1_algorithm_boxplots.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 1_algorithm_boxplots")


def _plot_silhouette_vs_nclusters(
    df: "pd.DataFrame", output_path: Path, plt: Any
) -> None:
    """Scatter plot of silhouette score vs number of clusters."""
    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_plot_style(ax)

    plot_df = df[df["silhouette"].notna() & (df["silhouette"] > -0.5)].copy()
    algorithms = sorted(plot_df["algorithm"].unique())
    markers = ["o", "s", "^", "D", "v", "p", "h", "*"]

    for algo, marker in zip(algorithms, markers):
        subset = plot_df[plot_df["algorithm"] == algo]
        ax.scatter(
            subset["n_clusters"],
            subset["silhouette"],
            label=algo,
            marker=marker,
            alpha=0.6,
            s=40,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Clusters (log scale)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score vs Number of Clusters")
    ax.legend(loc="best", framealpha=0.9)
    ax.axhline(y=0.25, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(y=0.5, color="gray", linestyle="-.", alpha=0.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"2_silhouette_vs_nclusters.{ext}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    print("  Saved: 2_silhouette_vs_nclusters")


def _plot_metric_pairplot(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Pairwise relationships between metrics."""
    import seaborn as sns

    plot_df = df[
        df["silhouette"].notna()
        & df["calinski_harabasz"].notna()
        & df["davies_bouldin"].notna()
        & (df["davies_bouldin"] < 10)
        & (df["silhouette"] > -0.5)
    ].copy()

    top_algos = plot_df["algorithm"].value_counts().head(6).index.tolist()
    plot_df = plot_df[plot_df["algorithm"].isin(top_algos)]

    g = sns.pairplot(
        plot_df,
        vars=["silhouette", "calinski_harabasz", "davies_bouldin"],
        hue="algorithm",
        diag_kind="kde",
        plot_kws={"alpha": 0.5, "s": 20},
        height=2.5,
    )
    g.fig.suptitle("Pairwise Metric Relationships by Algorithm", y=1.02)

    for ext in ("pdf", "png"):
        g.savefig(
            output_path / f"3_metric_pairplot.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(g.fig)
    print("  Saved: 3_metric_pairplot")


def _plot_metric_correlations(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Metric correlation scatter plots with regression lines."""
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    plot_df = df[
        df["silhouette"].notna()
        & df["calinski_harabasz"].notna()
        & df["davies_bouldin"].notna()
        & (df["davies_bouldin"] < 10)
        & (df["silhouette"] > -0.5)
    ].copy()

    pairs = [
        ("silhouette", "calinski_harabasz", "Silhouette", "Calinski-Harabasz"),
        ("silhouette", "davies_bouldin", "Silhouette", "Davies-Bouldin"),
        ("calinski_harabasz", "davies_bouldin", "Calinski-Harabasz", "Davies-Bouldin"),
    ]

    for ax, (x_col, y_col, x_label, y_label) in zip(axes, pairs):
        colors = [
            "tab:red" if "HDBSCAN" in a else "tab:blue" if "K-Means" in a else "gray"
            for a in plot_df["algorithm"]
        ]

        ax.scatter(plot_df[x_col], plot_df[y_col], c=colors, alpha=0.4, s=15)

        x = plot_df[x_col].values
        y = plot_df[y_col].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() > 2:
            slope, intercept, r_val, p_val, _ = stats.linregress(x[mask], y[mask])
            x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
            ax.plot(x_line, slope * x_line + intercept, "k--", alpha=0.7, linewidth=1.5)
            ax.annotate(
                f"r = {r_val:.3f}\np = {p_val:.2e}",
                xy=(0.05, 0.95),
                xycoords="axes fraction",
                fontsize=9,
                verticalalignment="top",
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
            )

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        _apply_plot_style(ax)

    legend_elements = [
        Patch(facecolor="tab:blue", label="K-Means family"),
        Patch(facecolor="tab:red", label="HDBSCAN family"),
        Patch(facecolor="gray", label="Other"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(0.99, 0.99))
    fig.suptitle("Clustering Metric Correlations", fontsize=14)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"4_metric_correlations.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 4_metric_correlations")


def _plot_pca_heatmap(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Heatmap of silhouette by n_components and n_clusters for PCA methods."""
    import seaborn as sns

    pca_df = df[
        df["algorithm"].str.contains("PCA")
        & df["n_components"].notna()
        & df["silhouette"].notna()
    ].copy()

    if pca_df.empty:
        print("  Skipped: 5_pca_heatmap (no PCA data)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, algo_filter, title in [
        (axes[0], "K-Means", "PCA + K-Means"),
        (axes[1], "HDBSCAN", "PCA + HDBSCAN"),
    ]:
        subset = pca_df[pca_df["algorithm"].str.contains(algo_filter)]
        if subset.empty:
            ax.set_title(f"{title}\n(No data)")
            continue

        pivot = subset.pivot_table(
            values="silhouette",
            index="n_components",
            columns="n_clusters",
            aggfunc="max",
        )

        if pivot.empty:
            ax.set_title(f"{title}\n(No data)")
            continue

        sns.heatmap(
            pivot,
            ax=ax,
            cmap="RdYlGn",
            annot=True,
            fmt=".3f",
            cbar_kws={"label": "Silhouette"},
            annot_kws={"fontsize": 7},
        )
        ax.set_title(title)
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("PCA Components")

    fig.suptitle(
        "Silhouette Score by PCA Components and Cluster Count", fontsize=14, y=1.02
    )
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(output_path / f"5_pca_heatmap.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: 5_pca_heatmap")


def _plot_composite_violin(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Violin plot of composite score distribution by algorithm."""
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_plot_style(ax)

    algo_order = (
        df.groupby("algorithm")["composite"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    sns.violinplot(
        data=df,
        x="algorithm",
        y="composite",
        hue="algorithm",
        order=algo_order,
        ax=ax,
        palette="husl",
        inner="box",
        legend=False,
    )

    ax.set_xlabel("")
    ax.set_ylabel("Composite Score")
    ax.set_title("Composite Score Distribution by Algorithm")
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"6_composite_violin.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 6_composite_violin")


def _plot_pareto_frontier(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Pareto frontier for silhouette vs Calinski-Harabasz."""
    fig, ax = plt.subplots(figsize=(10, 7))
    _apply_plot_style(ax)

    plot_df = df[
        df["silhouette"].notna()
        & df["calinski_harabasz"].notna()
        & (df["silhouette"] > -0.3)
    ].copy()

    sil = plot_df["silhouette"].values
    ch = plot_df["calinski_harabasz"].values

    # Find Pareto-optimal points
    pareto_mask = np.zeros(len(sil), dtype=bool)
    for i in range(len(sil)):
        dominated = False
        for j in range(len(sil)):
            if (
                i != j
                and sil[j] >= sil[i]
                and ch[j] >= ch[i]
                and (sil[j] > sil[i] or ch[j] > ch[i])
            ):
                dominated = True
                break
        pareto_mask[i] = not dominated

    algorithms = sorted(plot_df["algorithm"].unique())
    markers = ["o", "s", "^", "D", "v", "p", "h", "*"]

    for algo, marker in zip(algorithms, markers):
        mask = plot_df["algorithm"] == algo
        ax.scatter(
            plot_df.loc[mask, "silhouette"],
            plot_df.loc[mask, "calinski_harabasz"],
            label=algo,
            marker=marker,
            alpha=0.5,
            s=30,
        )

    pareto_points = plot_df[pareto_mask].sort_values("silhouette")
    ax.plot(
        pareto_points["silhouette"],
        pareto_points["calinski_harabasz"],
        "r-",
        linewidth=2,
        alpha=0.7,
        label="Pareto Frontier",
        zorder=10,
    )
    ax.scatter(
        pareto_points["silhouette"],
        pareto_points["calinski_harabasz"],
        c="red",
        s=100,
        marker="*",
        zorder=11,
        edgecolors="black",
    )

    ax.set_xlabel("Silhouette Score (Higher = Better)")
    ax.set_ylabel("Calinski-Harabasz Index (Higher = Better)")
    ax.set_title("Pareto Frontier: Silhouette vs Calinski-Harabasz")
    ax.legend(loc="best", framealpha=0.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"7_pareto_frontier.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 7_pareto_frontier")


def _plot_nclusters_histogram(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Histogram of cluster counts by algorithm."""
    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_plot_style(ax)

    for algo in sorted(df["algorithm"].unique()):
        subset = df[df["algorithm"] == algo]
        ax.hist(subset["n_clusters"], bins=30, alpha=0.5, label=algo)

    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Cluster Counts by Algorithm")
    ax.legend(loc="best")
    ax.set_xscale("log")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"8_nclusters_histogram.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 8_nclusters_histogram")


def _plot_best_configs_bar(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Bar chart of best metric values per algorithm."""
    import pandas as pd

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics = [
        ("silhouette", "Best Silhouette", True),
        ("calinski_harabasz", "Best Calinski-Harabasz", True),
        ("davies_bouldin", "Best Davies-Bouldin", False),
    ]

    algo_order = (
        df.groupby("algorithm")["composite"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    for ax, (metric, title, higher_better) in zip(axes, metrics):
        if higher_better:
            best = df.groupby("algorithm")[metric].max()
        else:
            best = df.groupby("algorithm")[metric].min()

        best = best.reindex(algo_order)

        bars = ax.barh(range(len(best)), best.values, color="steelblue")

        # Highlight best value
        if higher_better:
            best_idx = int(np.nanargmax(best.values))
        else:
            best_idx = int(np.nanargmin(best.values))
        bars[best_idx].set_color("tab:green")

        ax.set_yticks(range(len(best)))
        ax.set_yticklabels(best.index)
        ax.set_xlabel(title)
        ax.invert_yaxis()
        _apply_plot_style(ax)

        for i, v in enumerate(best.values):
            if pd.notna(v):
                ax.annotate(
                    f"{v:.3f}",
                    xy=(v, i),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )

    fig.suptitle("Best Metric Values by Algorithm", fontsize=14)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"9_best_configs_bar.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("  Saved: 9_best_configs_bar")


# =============================================================================
# Hyperparameter Analysis Visualizations
# =============================================================================


def _get_hyperparameter_config() -> dict[str, dict[str, Any]]:
    """Get hyperparameter configuration for each algorithm family.

    Returns mapping of algorithm pattern to dict with:
    - params: list of (param_name, display_name) tuples
    - key_interactions: list of (param1, param2) tuples for heatmaps
    """
    return {
        "K-Means": {
            "params": [
                ("n_clusters", "Number of Clusters"),
                ("n_init", "N Initializations"),
            ],
            "key_interactions": [("n_clusters", "n_init")],
        },
        "PCA+K-Means": {
            "params": [
                ("n_components", "PCA Components"),
                ("n_clusters", "Number of Clusters"),
                ("n_init", "N Initializations"),
            ],
            "key_interactions": [
                ("n_components", "n_clusters"),
                ("n_clusters", "n_init"),
            ],
        },
        "HDBSCAN": {
            "params": [
                ("min_cluster_size", "Min Cluster Size"),
                ("min_samples", "Min Samples"),
                ("cluster_selection_epsilon", "Selection Epsilon"),
            ],
            "key_interactions": [
                ("min_cluster_size", "min_samples"),
                ("min_cluster_size", "cluster_selection_epsilon"),
            ],
        },
        "PCA+HDBSCAN": {
            "params": [
                ("n_components", "PCA Components"),
                ("min_cluster_size", "Min Cluster Size"),
                ("min_samples", "Min Samples"),
                ("cluster_selection_epsilon", "Selection Epsilon"),
            ],
            "key_interactions": [
                ("n_components", "min_cluster_size"),
                ("min_cluster_size", "min_samples"),
                ("min_samples", "cluster_selection_epsilon"),
            ],
        },
        "DBSCAN": {
            "params": [
                ("eps", "Epsilon"),
                ("min_samples", "Min Samples"),
            ],
            "key_interactions": [("eps", "min_samples")],
        },
        "PCA+DBSCAN": {
            "params": [
                ("n_components", "PCA Components"),
                ("eps", "Epsilon"),
                ("min_samples", "Min Samples"),
            ],
            "key_interactions": [
                ("n_components", "eps"),
                ("eps", "min_samples"),
            ],
        },
        "UMAP+HDBSCAN": {
            "params": [
                ("n_components", "UMAP Components"),
                ("n_neighbors", "UMAP Neighbors"),
                ("min_dist", "UMAP Min Dist"),
                ("min_cluster_size", "Min Cluster Size"),
                ("min_samples", "Min Samples"),
                ("cluster_selection_epsilon", "Selection Epsilon"),
            ],
            "key_interactions": [
                ("n_neighbors", "min_dist"),
                ("n_components", "min_cluster_size"),
                ("min_cluster_size", "cluster_selection_epsilon"),
            ],
        },
        "UMAP+DBSCAN": {
            "params": [
                ("n_components", "UMAP Components"),
                ("n_neighbors", "UMAP Neighbors"),
                ("min_dist", "UMAP Min Dist"),
                ("eps", "Epsilon"),
                ("min_samples", "Min Samples"),
            ],
            "key_interactions": [
                ("n_neighbors", "min_dist"),
                ("eps", "min_samples"),
            ],
        },
    }


def _plot_parameter_sensitivity(
    df: "pd.DataFrame", output_path: Path, plt: Any
) -> None:
    """Plot parameter sensitivity curves for each algorithm family.

    Shows how metrics change as each hyperparameter varies, with error bands.
    """
    config = _get_hyperparameter_config()
    algorithms = df["algorithm"].unique()

    # Filter to algorithms with enough data and matching config
    valid_algos = [
        a for a in algorithms if a in config and len(config[a]["params"]) > 0
    ]

    if not valid_algos:
        print("  Skipped: 10_parameter_sensitivity (no matching algorithms)")
        return

    # Create subplot grid - one row per algorithm, one col per metric
    metrics = [("silhouette", "Silhouette"), ("composite", "Composite Score")]
    n_algos = len(valid_algos)

    fig, axes = plt.subplots(
        n_algos, len(metrics), figsize=(12, 3 * n_algos), squeeze=False
    )

    for row_idx, algo in enumerate(sorted(valid_algos)):
        algo_df = df[df["algorithm"] == algo].copy()
        algo_config = config[algo]

        for col_idx, (metric, metric_label) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            _apply_plot_style(ax)

            # Plot sensitivity for each parameter
            colors = plt.cm.tab10(np.linspace(0, 1, len(algo_config["params"])))

            for param_idx, (param_name, param_display) in enumerate(
                algo_config["params"]
            ):
                param_df = algo_df[algo_df[param_name].notna()].copy()
                if param_df.empty or param_df[param_name].nunique() < 2:
                    continue

                # Group by parameter value, compute mean and std of metric
                grouped = param_df.groupby(param_name)[metric].agg(["mean", "std"])
                grouped = grouped.sort_index()

                x = grouped.index.values
                y_mean = grouped["mean"].values
                y_std = grouped["std"].fillna(0).values

                ax.plot(
                    x,
                    y_mean,
                    "-o",
                    color=colors[param_idx],
                    label=param_display,
                    linewidth=1.5,
                    markersize=4,
                )
                ax.fill_between(
                    x,
                    y_mean - y_std,
                    y_mean + y_std,
                    color=colors[param_idx],
                    alpha=0.2,
                )

            ax.set_xlabel("Parameter Value")
            ax.set_ylabel(metric_label)
            if row_idx == 0:
                ax.set_title(metric_label)
            if col_idx == 0:
                ax.annotate(
                    algo,
                    xy=(-0.15, 0.5),
                    xycoords="axes fraction",
                    fontsize=10,
                    fontweight="bold",
                    rotation=90,
                    va="center",
                    ha="right",
                )
            ax.legend(loc="best", fontsize=7)

    fig.suptitle("Parameter Sensitivity Analysis", fontsize=14, y=1.02)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"10_parameter_sensitivity.{ext}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    print("  Saved: 10_parameter_sensitivity")


def _plot_interaction_heatmaps(df: "pd.DataFrame", output_path: Path, plt: Any) -> None:
    """Plot hyperparameter interaction heatmaps.

    Shows how pairs of hyperparameters jointly affect silhouette score.
    """
    import seaborn as sns

    config = _get_hyperparameter_config()
    algorithms = df["algorithm"].unique()

    # Collect all valid interactions
    interactions: list[tuple[str, str, str]] = []  # (algo, param1, param2)
    for algo in algorithms:
        if algo not in config:
            continue
        for p1, p2 in config[algo].get("key_interactions", []):
            algo_df = df[df["algorithm"] == algo]
            if (
                p1 in algo_df.columns
                and p2 in algo_df.columns
                and algo_df[p1].notna().sum() > 5
                and algo_df[p2].notna().sum() > 5
            ):
                interactions.append((algo, p1, p2))

    if not interactions:
        print("  Skipped: 11_interaction_heatmaps (no valid interactions)")
        return

    # Create grid of heatmaps
    n_plots = len(interactions)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_plots == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    for idx, (algo, p1, p2) in enumerate(interactions):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]

        algo_df = df[(df["algorithm"] == algo) & df[p1].notna() & df[p2].notna()].copy()

        # Create pivot table
        pivot = algo_df.pivot_table(
            values="silhouette", index=p1, columns=p2, aggfunc="mean"
        )

        if pivot.empty or pivot.shape[0] < 2 or pivot.shape[1] < 2:
            ax.set_title(f"{algo}\n(insufficient data)")
            ax.axis("off")
            continue

        sns.heatmap(
            pivot,
            ax=ax,
            cmap="RdYlGn",
            annot=True,
            fmt=".3f",
            annot_kws={"fontsize": 7},
            cbar_kws={"label": "Silhouette", "shrink": 0.8},
        )
        ax.set_title(f"{algo}")
        ax.set_xlabel(p2.replace("_", " ").title())
        ax.set_ylabel(p1.replace("_", " ").title())

    # Hide unused subplots
    for idx in range(n_plots, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].axis("off")

    fig.suptitle(
        "Hyperparameter Interaction Effects on Silhouette", fontsize=14, y=1.02
    )
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(
            output_path / f"11_interaction_heatmaps.{ext}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    print("  Saved: 11_interaction_heatmaps")


def _plot_parallel_coordinates(
    df: "pd.DataFrame", output_path: Path, plt: Any
) -> None:
    """Plot parallel coordinates for top configurations.

    Each line represents a configuration, axes are hyperparameters and metrics.
    Color indicates composite score quality.
    """
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    # Select top algorithms with enough variation
    top_algos = df["algorithm"].value_counts().head(4).index.tolist()

    for algo in top_algos:
        algo_df = df[df["algorithm"] == algo].copy()

        if len(algo_df) < 10:
            continue

        # Get relevant hyperparameter columns (non-null, with variation)
        hp_cols = [
            "n_components", "n_clusters", "n_init", "min_cluster_size",
            "min_samples", "cluster_selection_epsilon", "n_neighbors",
            "eps", "min_dist",
        ]
        valid_cols = [
            c
            for c in hp_cols
            if c in algo_df.columns
            and algo_df[c].notna().sum() > 5
            and algo_df[c].nunique() > 1
        ]

        if len(valid_cols) < 1:
            continue

        # Add metrics
        plot_cols = valid_cols + ["silhouette", "composite"]
        plot_df = algo_df[plot_cols].dropna()

        if len(plot_df) < 5:
            continue

        # Normalize each column to [0, 1] for parallel coordinates
        norm_df = plot_df.copy()
        for col in plot_cols:
            col_min, col_max = norm_df[col].min(), norm_df[col].max()
            if col_max > col_min:
                norm_df[col] = (norm_df[col] - col_min) / (col_max - col_min)
            else:
                norm_df[col] = 0.5

        fig, ax = plt.subplots(figsize=(10, 6))

        # Color by composite score
        composite_vals = plot_df["composite"].values
        norm = Normalize(vmin=composite_vals.min(), vmax=composite_vals.max())
        cmap = plt.cm.RdYlGn

        # Plot each configuration as a line
        x_positions = range(len(plot_cols))
        for idx in range(len(norm_df)):
            y_vals = norm_df.iloc[idx][plot_cols].values
            color = cmap(norm(composite_vals[idx]))
            is_top_quartile = composite_vals[idx] >= np.percentile(composite_vals, 75)
            is_top_decile = composite_vals[idx] >= np.percentile(composite_vals, 90)
            alpha = 0.8 if is_top_quartile else 0.3
            linewidth = 1.5 if is_top_decile else 0.5
            ax.plot(x_positions, y_vals, color=color, alpha=alpha, linewidth=linewidth)

        # Add axis labels
        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            [c.replace("_", "\n") for c in plot_cols], fontsize=9, ha="center"
        )

        # Add value annotations at top and bottom of each axis
        for i, col in enumerate(plot_cols):
            ax.annotate(
                f"{plot_df[col].max():.2f}",
                xy=(i, 1.02),
                ha="center",
                fontsize=7,
                color="gray",
            )
            ax.annotate(
                f"{plot_df[col].min():.2f}",
                xy=(i, -0.02),
                ha="center",
                fontsize=7,
                color="gray",
            )

        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel("Normalized Value")
        ax.set_title(f"Parallel Coordinates: {algo}\n(n={len(norm_df)} configurations)")
        _apply_plot_style(ax)

        # Colorbar
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Composite Score")

        fig.tight_layout()

        # Safe filename
        safe_algo = algo.replace("+", "_").replace(" ", "_")
        for ext in ("pdf", "png"):
            fig.savefig(
                output_path / f"12_parallel_coords_{safe_algo}.{ext}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(fig)
        print(f"  Saved: 12_parallel_coords_{safe_algo}")


def create_hyperparameter_visualizations(
    data: list[dict[str, Any]], output_dir: str
) -> None:
    """Generate hyperparameter-focused visualization plots.

    Args:
        data: List of clustering result dictionaries.
        output_dir: Directory to save plot files.
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        }
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = prepare_clustering_dataframe(data)
    print(f"  Prepared {len(df)} valid configurations for hyperparameter analysis")

    _plot_parameter_sensitivity(df, output_path, plt)
    _plot_interaction_heatmaps(df, output_path, plt)
    _plot_parallel_coordinates(df, output_path, plt)
