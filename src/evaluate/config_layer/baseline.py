# ruff: noqa: F401
"""Baseline selection configuration for decorrelation experiments.

Defines which decorrelation functions should be compared against the
global whitening baseline (Su et al.) or the cluster isotropy baseline
(Rajaee & Pilehvar 2021) rather than the flat sequential baseline.

* **Whitening-family** methods (PCAWhitening, Mahalanobis variants) share
  the same mathematical core as global whitening, so per-cluster
  improvements can only be attributed to the hierarchical framework if
  measured against the global whitening baseline.

* **Cluster isotropy** (Rajaee & Pilehvar 2021) performs per-cluster
  mean subtraction and PCA direction removal with flat cosine search.
  Our hierarchical framework adds compound scoring and richer
  decorrelation transforms, so experiments using K-means clustering
  should be measured against this baseline when available.
"""

from .clustering_composites import KMeansClusteringWithNClusters, PCAKMeansClustering
from .decorrelations import (
    MahalanobisResidual,
    MahalanobisRobust,
    MahalanobisShrinkage,
    PCAWhitening,
)
from .formatting import destringify_hyperparameters

# A baseline rule is a (decorrelation_class, clustering_class) tuple.
# ``None`` acts as a wildcard matching any algorithm in that dimension.
BaselineRule = tuple[type | None, type | None]

# Whitening-family rules: match any clustering.
WHITENING_BASELINE_RULES: frozenset[BaselineRule] = frozenset(
    {
        # (None, None),
        (PCAWhitening, None),
        (MahalanobisRobust, None),
        (MahalanobisResidual, None),
        (MahalanobisShrinkage, None),
    }
)

# Cluster isotropy rules: match any decorrelation.
CLUSTER_ISOTROPY_BASELINE_RULES: frozenset[BaselineRule] = frozenset(
    {
        # (None, None),
        # (PCAWhitening, None),
        # (None, KMeansClusteringWithNClusters),
        # (None, PCAKMeansClustering),
    }
)


def _matches_rules(
    rules: frozenset[BaselineRule],
    decorrelation_name: str,
    clustering_name: str,
) -> bool:
    """Check whether an experiment matches any rule in *rules*.

    Each rule is a ``(decorrelation_class | None, clustering_class | None)``
    tuple.  ``None`` is a wildcard that matches any algorithm.  A non-None
    entry matches when the experiment's algorithm ``issubclass`` of the
    rule's class.
    """
    try:
        decor_cls, _ = destringify_hyperparameters(decorrelation_name)
    except ValueError:
        decor_cls = None

    try:
        clust_cls, _ = destringify_hyperparameters(clustering_name)
    except ValueError:
        clust_cls = None

    for rule_decor, rule_clust in rules:
        decor_ok = rule_decor is None or (
            decor_cls is not None and issubclass(decor_cls, rule_decor)
        )
        clust_ok = rule_clust is None or (
            clust_cls is not None and issubclass(clust_cls, rule_clust)
        )
        if decor_ok and clust_ok:
            return True
    return False


def uses_whitening_baseline(decorrelation_name: str, clustering_name: str) -> bool:
    """Check whether an experiment should use the whitening baseline.

    Handles parameterised names such as
    ``"pca_whitening_k_ratio=0.25"`` or
    ``"mahalanobis_residual_alpha=0.3"``.

    Returns ``False`` for names that do not match any known algorithm.
    """
    return _matches_rules(WHITENING_BASELINE_RULES, decorrelation_name, clustering_name)


def resolve_whitening_k_ratio(decorrelation_name: str) -> float:
    """Return the whitening baseline ``k_ratio`` to compare against.

    * **PCAWhitening** — extracts ``k_ratio`` from the parameterised name
      (e.g. ``"pca_whitening_k_ratio=0.25"`` → ``0.25``).
    * **MahalanobisRobust / MahalanobisResidual** — returns ``1.0``
      (full-rank whitening is the appropriate global counterpart).

    Falls back to ``1.0`` when the ``k_ratio`` parameter cannot be parsed
    or the name is not recognised.
    """
    try:
        cls, hyperparameters = destringify_hyperparameters(decorrelation_name)
    except ValueError:
        return 1.0
    if issubclass(cls, PCAWhitening):
        return float(hyperparameters.get("k_ratio", 1.0))
    return 1.0


def uses_cluster_isotropy_baseline(
    decorrelation_name: str, clustering_name: str
) -> bool:
    """Check whether an experiment should use the cluster isotropy baseline.

    Returns ``True`` for K-means-based clustering algorithms, since the
    Rajaee & Pilehvar (2021) baseline also uses K-means and is therefore
    the appropriate comparison.

    Handles parameterised names such as
    ``"kmeans_n_clusters=14_n_init=50_random_state=42"``.

    Returns ``False`` for names that do not match any known K-means
    algorithm (e.g. HDBSCAN, DBSCAN).
    """
    return _matches_rules(
        CLUSTER_ISOTROPY_BASELINE_RULES, decorrelation_name, clustering_name
    )


def resolve_cluster_isotropy_n_clusters(clustering_name: str) -> int | None:
    """Extract ``n_clusters`` from a clustering config string.

    Used to match an experiment's clustering to the appropriate cluster
    isotropy baseline (which is parameterised by ``n_clusters``).

    Returns ``None`` when ``n_clusters`` cannot be extracted.
    """
    try:
        _, hyperparameters = destringify_hyperparameters(clustering_name)
    except ValueError:
        return None
    n_clusters = hyperparameters.get("n_clusters")
    return int(n_clusters) if n_clusters is not None else None
