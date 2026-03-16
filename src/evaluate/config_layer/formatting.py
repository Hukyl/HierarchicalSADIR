from itertools import product
from typing import Any, Type, TypeVar

from .base import HyperparameterAlias, HyperparameterEntry
from .clustering import DBSCANClustering, HDBSCANClustering
from .clustering_composites import (
    KMeansClusteringWithNClusters,
    PCADBSCANClustering,
    PCAHDBSCANClustering,
    PCAKMeansClustering,
    UMAPDBSCANClustering,
    UMAPHDBSCANClustering,
)
from .decorrelations import (
    INLP,
    LEACE,
    RLACE,
    LEACEWithVarianceWeighting,
    LeastMagnitudeDIME,
    MahalanobisResidual,
    MahalanobisRobust,
    MahalanobisShrinkage,
    OrthogonalDecomposition,
    PCAWhitening,
    PowerNormalization,
    VarianceAnticorrelationSelection,
    VarianceAnticorrelationWeighting,
)

T = TypeVar("T")


ALGORITHM_NAME_MAP: dict[type, str] = {
    KMeansClusteringWithNClusters: "kmeans",
    PCAKMeansClustering: "pca_kmeans",
    PCAHDBSCANClustering: "pca_hdbscan",
    PCADBSCANClustering: "pca_dbscan",
    UMAPHDBSCANClustering: "umap_hdbscan",
    UMAPDBSCANClustering: "umap_dbscan",
    HDBSCANClustering: "hdbscan",
    DBSCANClustering: "dbscan",
    INLP: "inlp",
    LEACE: "leace",
    RLACE: "rlace",
    LEACEWithVarianceWeighting: "leace_with_variance_weighting",
    LeastMagnitudeDIME: "least_magnitude_dime",
    MahalanobisResidual: "mahalanobis_residual",
    MahalanobisRobust: "mahalanobis_robust",
    MahalanobisShrinkage: "mahalanobis_shrinkage",
    OrthogonalDecomposition: "orthogonal",
    PCAWhitening: "pca_whitening",
    PowerNormalization: "power_normalization",
    VarianceAnticorrelationSelection: "variance_anticorrelation_selection",
    VarianceAnticorrelationWeighting: "variance_anticorrelation_weighting",
}
HUMAN_READABLE_NAME_MAP: dict[str, str] = {
    "kmeans": "K-Means",
    "pca_kmeans": "PCA K-Means",
    "pca_hdbscan": "PCA HDBSCAN",
    "pca_dbscan": "PCA DBSCAN",
    "umap_hdbscan": "UMAP HDBSCAN",
    "umap_dbscan": "UMAP DBSCAN",
    "hdbscan": "HDBSCAN",
    "dbscan": "DBSCAN",
    "inlp": "INLP",
    "leace": "LEACE",
    "rlace": "RLACE",
    "leace_with_variance_weighting": "LEACE with Variance Weighting",
    "least_magnitude_dime": "Least Magnitude DIME",
    "mahalanobis_residual": "Mahalanobis Residual",
    "mahalanobis_robust": "Mahalanobis Robust",
    "mahalanobis_shrinkage": "Mahalanobis Shrinkage",
    "orthogonal": "Orthogonal",
    "pca_whitening": "PCA Whitening",
    "power_normalization": "Power Normalization",
    "variance_anticorrelation_selection": "Variance Anticorrelation Selection",
    "variance_anticorrelation_weighting": "Variance Anticorrelation Weighting",
    # ! Includes legacty names which are not in ALGORITHM_NAME_MAP
    "leace_with_dime": "LEACE with DIME",
    "dime_selection": "DIME Selection",
    "dime_weighting": "DIME Weighting",
    "mahalanobis_pca": "Mahalanobis PCA",
}


def stringify_algorithm(algorithm: Type[T]) -> str:
    return ALGORITHM_NAME_MAP[algorithm]


def stringify_hyperparameters(
    algorithm: Type[T], hyperparameters: HyperparameterAlias
) -> str:
    name = ALGORITHM_NAME_MAP[algorithm]
    if not hyperparameters:
        return name
    return f"{name}_{'_'.join(f'{k}={v}' for k, v in sorted(hyperparameters.items()))}"


def destringify_hyperparameters(name: str) -> tuple[Type, HyperparameterAlias]:
    """Parse a stringified algorithm name back into (class, hyperparameters).

    Uses longest-prefix matching against ALGORITHM_NAME_MAP to handle
    multi-word algorithm names (e.g. ``"pca_whitening"``).  Hyperparameter
    values with underscores (e.g. ``"dot_product"``) are handled by
    inspecting the class ``__init__`` signature to find valid parameter names.

    Raises:
        ValueError: If *name* does not match any known algorithm.
    """
    reverse_map = {v: k for k, v in ALGORITHM_NAME_MAP.items()}

    # Longest prefix match to handle multi-word algorithm names
    for algo_name in sorted(reverse_map, key=len, reverse=True):
        if name == algo_name:
            return reverse_map[algo_name], {}
        if name.startswith(algo_name + "_"):
            cls = reverse_map[algo_name]
            remainder = name[len(algo_name) + 1:]
            return cls, _parse_hyperparameter_string(remainder, cls)

    raise ValueError(f"Unknown algorithm name in: {name!r}")


def _collect_init_params(cls: type) -> tuple[list[str], bool]:
    """Collect all ``__init__`` parameter names from *cls* and its MRO.

    Returns a tuple of ``(param_names_longest_first, has_var_keyword)``
    where *has_var_keyword* is ``True`` when any ``__init__`` in the
    chain accepts ``**kwargs``.
    """
    import inspect

    names: set[str] = set()
    has_var_keyword = False

    for klass in cls.__mro__:
        if klass is object:
            continue
        try:
            sig = inspect.signature(klass.__init__)
        except (ValueError, TypeError):
            continue
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_keyword = True
            elif param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                names.add(name)

    sorted_names = sorted(names, key=len, reverse=True)
    return sorted_names, has_var_keyword


def _reflection_parse(
    remainder: str, param_names: list[str],
) -> HyperparameterAlias:
    """Parse *remainder* using a known set of parameter names to
    disambiguate underscores in keys and values."""
    params: HyperparameterAlias = {}
    pos = 0
    while pos < len(remainder):
        matched = False
        for param in param_names:
            prefix = f"{param}="
            if remainder[pos:].startswith(prefix):
                value_start = pos + len(prefix)
                # Value extends until the next _param= or end of string
                value_end = len(remainder)
                for other_param in param_names:
                    marker = f"_{other_param}="
                    idx = remainder.find(marker, value_start)
                    if idx != -1 and idx < value_end:
                        value_end = idx
                value_str = remainder[value_start:value_end]
                params[param] = _coerce_value(value_str)
                pos = value_end
                if pos < len(remainder) and remainder[pos] == "_":
                    pos += 1
                matched = True
                break
        if not matched:
            break
    return params


def _regex_fallback_parse(remainder: str) -> HyperparameterAlias:
    """Fallback parser for classes with ``**kwargs`` where reflection
    cannot determine parameter names.

    Assumes parameter values do **not** contain underscores (safe for all
    clustering hyperparameters which are numeric/boolean).
    """
    import re

    params: HyperparameterAlias = {}
    # Find key=value boundaries: each key starts at ^ or after _
    matches = list(re.finditer(r"(?:^|(?<=_))([a-zA-Z]\w*)=", remainder))
    for i, m in enumerate(matches):
        key = m.group(1)
        value_start = m.end()
        if i + 1 < len(matches):
            # value ends just before the _ separator preceding the next key
            value_end = matches[i + 1].start()
            if value_end > 0 and remainder[value_end - 1] == "_":
                value_end -= 1
        else:
            value_end = len(remainder)
        params[key] = _coerce_value(remainder[value_start:value_end])
    return params


def _parse_hyperparameter_string(
    remainder: str, cls: type
) -> HyperparameterAlias:
    """Parse ``"key1=val1_key2=val2"`` using the class signature to
    disambiguate underscores in keys and values.

    Walks the full MRO to collect parameter names so that inherited
    parameters (e.g. ``n_init`` from a parent class) are recognised.
    When the class accepts ``**kwargs`` and reflection finds no named
    parameters, falls back to a regex-based parser.
    """
    if not remainder or "=" not in remainder:
        return {}

    param_names, has_var_keyword = _collect_init_params(cls)

    # Try reflection-based parse first
    if param_names:
        result = _reflection_parse(remainder, param_names)
        if result:
            return result

    # Fallback: regex parse when class uses **kwargs and reflection
    # yielded no results (e.g. dynamically-created composite classes).
    if has_var_keyword:
        return _regex_fallback_parse(remainder)

    return {}


def _coerce_value(value_str: str) -> object:
    """Try to convert a string value to int, float, bool, or None."""
    if value_str == "True":
        return True
    if value_str == "False":
        return False
    if value_str == "None":
        return None
    try:
        return int(value_str) if "." not in value_str else float(value_str)
    except ValueError:
        return value_str


def human_readable_name(name: str) -> str:
    return HUMAN_READABLE_NAME_MAP[name]


# ---------------------------------------------------------------------------
# Display / analysis helpers
# ---------------------------------------------------------------------------

_CLUSTERING_SHORT_NAMES: dict[str, str] = {
    "n_components": "comp",
    "n_clusters": "k",
    "min_cluster_size": "mcs",
    "n_neighbors": "nn",
    "min_samples": "ms",
    "cluster_selection_epsilon": "cse",
    "min_dist": "md",
    "n_init": "init",
}

_SKIP_PARAMS: set[str] = {"random_state", "n_jobs", "jobs"}


def extract_hyperparameters(algorithm_name: str) -> dict[str, Any]:
    """Extract hyperparameters from an algorithm config string.

    Delegates to :func:`destringify_hyperparameters` for known algorithm
    names.  Returns an empty dict for unrecognised names.

    Examples::

        >>> extract_hyperparameters("rlace_rank=1")
        {'rank': 1}
        >>> extract_hyperparameters("pca_kmeans_n_components=64_n_clusters=14")
        {'n_components': 64, 'n_clusters': 14}
    """
    try:
        _, params = destringify_hyperparameters(algorithm_name)
        return params
    except ValueError:
        return {}


def get_algorithm_type(config_name: str) -> str:
    """Return a human-readable algorithm name from a full config string.

    Works for both clustering and decorrelation config names.

    Examples::

        >>> get_algorithm_type("pca_kmeans_n_clusters=14")
        'PCA K-Means'
        >>> get_algorithm_type("leace_concept_type=dot_product")
        'LEACE'
    """
    try:
        cls, _ = destringify_hyperparameters(config_name)
        base_name = ALGORITHM_NAME_MAP[cls]
        return HUMAN_READABLE_NAME_MAP[base_name]
    except (ValueError, KeyError):
        return config_name.split("_")[0].upper()


# Backward-compatible alias: decorrelation and algorithm types use the
# same lookup path now that all algorithms share HUMAN_READABLE_NAME_MAP.
get_decorrelation_type = get_algorithm_type


def format_clustering_params(clustering_name: str) -> str:
    """Format a clustering config string into a concise parameter display.

    Uses short names (e.g. ``n_clusters`` → ``k``) and skips
    ``random_state`` / ``n_jobs``.

    Examples::

        >>> format_clustering_params("kmeans_n_clusters=14_n_init=50_random_state=42")
        'k=14, init=50'
        >>> format_clustering_params("pca_kmeans_n_components=64_n_clusters=14")
        'comp=64, k=14'
    """
    try:
        _, params = destringify_hyperparameters(clustering_name)
    except ValueError:
        return "-"
    items = []
    for k, v in sorted(params.items()):
        if k in _SKIP_PARAMS or v is None:
            continue
        display = _CLUSTERING_SHORT_NAMES.get(k, k)
        items.append(f"{display}={v}")
    return ", ".join(items) if items else "-"


def format_decorrelation_params(decorrelation_name: str) -> str:
    """Format a decorrelation config string into a concise parameter display.

    Examples::

        >>> format_decorrelation_params("rlace_rank=1")
        'rank=1'
        >>> format_decorrelation_params("leace_concept_type=dot_product_whiten=True")
        'concept_type=dot_product, whiten=True'
    """
    try:
        _, params = destringify_hyperparameters(decorrelation_name)
    except ValueError:
        return "-"
    items = [f"{k}={v}" for k, v in sorted(params.items())]
    return ", ".join(items) if items else "-"


def expand_hyperparameters(entries: list[HyperparameterEntry[T]]) -> dict[str, T]:
    """
    Expand classes with hyperparameter variations (generic implementation).

    Takes base class types and generates all combinations with specified
    hyperparameter values. This is a generic function that works with any
    class type that can be instantiated with keyword arguments.

    Args:
        classes: Base dictionary mapping names to class types
        hyperparameters: Optional dictionary mapping class names to dictionaries
            of hyperparameter names to lists of values to test. Example:
            {
                "rbf_kernel_transform": {"gamma": [0.5, 1.0, 2.0]},
                "kmeans": {"n_init": [5, 10, 20], "random_state": [42, 123]},
            }

    Returns:
        Expanded dictionary with all hyperparameter combinations. Keys are
        formatted as "{name}_{param_name}={param_value}".

    Example:
        >>> from src.search.hierarchical_search.decorrelations import (
        ...     PCAWhitening
        ... )
        >>> entries = [{"klass": PCAWhitening, "hyperparameters": {"k_ratio": [0.5, 1.0]}}]
        >>> expanded = expand_hyperparameters(entries)
        >>> # Returns: {
        >>> #     "pca_whitening_k_ratio=0.5": PCAWhitening(k_ratio=0.5),
        >>> #     "pca_whitening_k_ratio=1.0": PCAWhitening(k_ratio=1.0),
        >>> # }
    """

    expanded: dict[str, T] = {}

    for entry in entries:
        cls = entry["klass"]
        hyperparameters = entry["hyperparameters"]

        if not hyperparameters:
            expanded[stringify_algorithm(cls)] = cls()
            continue

        # Generate all combinations of hyperparameters
        # For each hyperparameter, create instances with each value
        param_names = list(hyperparameters.keys())
        param_values = [hyperparameters[p] for p in param_names]

        # Generate cartesian product of all parameter values
        for param_combo in product(*param_values):
            # Create kwargs dict for this combination
            kwargs = dict(zip(param_names, param_combo))

            # Create instance with these hyperparameters
            instance = cls(**kwargs)
            expanded_name = stringify_hyperparameters(cls, kwargs)

            expanded[expanded_name] = instance

    return expanded
