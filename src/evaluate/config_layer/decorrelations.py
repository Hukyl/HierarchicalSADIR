"""
Dataset-specific decorrelation hyperparameter configurations.

This module provides optimized hyperparameter search spaces for decorrelation
transforms based on dataset characteristics and experimental purposes.

Usage:
    from src.evaluate.config_layer.decorrelations import (
        get_decorrelation_hyperparameters,
        ConfigPurpose,
        DatasetName,
    )

    # Get dataset-specific hyperparameters with enum types
    decorr_configs = get_decorrelation_hyperparameters(
        DatasetName.SCIDOCS, ConfigPurpose.CORRELATION_ANALYSIS
    )

    # Convenience: string arguments also accepted
    decorr_configs = get_decorrelation_hyperparameters(
        "scidocs", ConfigPurpose.HYPERPARAMETER_SEARCH
    )
"""

import logging
from collections.abc import Callable

from src.search.hierarchical_search.decorrelations import (
    INLP,
    LEACE,
    RLACE,
    IDecorrelateFromCentroid,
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

from .base import ConfigPurpose, DatasetName, HyperparameterEntry

logger = logging.getLogger(__name__)


def _get_default_decorrelation_hyperparameters(
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
) -> list[HyperparameterEntry[IDecorrelateFromCentroid]]:
    """
    Get default decorrelation configuration for unknown datasets.

    Returns a balanced configuration that works across most datasets.
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
            ]

        case ConfigPurpose.CORRELATION_ANALYSIS:
            return [
                # Classic methods
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                # Mahalanobis variants
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [None, 0.3]},
                },
                # Concept erasure methods
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3]},
                },
                {
                    "klass": INLP,
                    "hyperparameters": {"n_iterations": [10, 35]},
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [1.0],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case (
            ConfigPurpose.HYPERPARAMETER_SEARCH
            | ConfigPurpose.DECORRELATION_EXPLORATION
            | ConfigPurpose.FULL_EVALUATION
        ):
            # Comprehensive grid for full search, decorrelation exploration,
            # and full evaluation
            return [
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                {
                    "klass": PowerNormalization,
                    "hyperparameters": {"alpha": [0.2, 0.3, 0.5]},
                },
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.25, 0.5, 0.75, 1.0]},
                },
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [None, 0.1, 0.3, 0.5]},
                },
                {
                    "klass": MahalanobisRobust,
                    "hyperparameters": {
                        "contamination": [0.1, 0.2],
                        "n_iterations": [100],
                    },
                },
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine", "projection"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [0.5, 1.0, 2.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationSelection,
                    "hyperparameters": {
                        "retain_ratio": [0.3, 0.5, 0.7],
                        "selection_criterion": ["importance", "variance"],
                    },
                },
                {
                    "klass": INLP,
                    "hyperparameters": {
                        "n_iterations": [10, 20, 35],
                        "regressor_reg": [0.1, 0.5, 1.0],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3, 5]},
                },
                {
                    "klass": LEACEWithVarianceWeighting,
                    "hyperparameters": {
                        "leace_concept_type": ["dot_product", "cosine"],
                        "leace_whiten": [True, False],
                        "dime_variance_power": [0.5, 1.0],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


def _get_scidocs_decorrelation_hyperparameters(
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
) -> list[HyperparameterEntry[IDecorrelateFromCentroid]]:
    """
    Decorrelation config for SciDocs dataset (~25k scientific documents).

    Dataset characteristics:
    - Scientific paper abstracts and citations
    - Structured academic content
    - Clear topical clusters expected
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.25, 0.5, 0.75, 1.0]},
                },
            ]

        case ConfigPurpose.CORRELATION_ANALYSIS:
            # New concept erasure + Mahalanobis variants + classic methods
            return [
                # Classic methods
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                # Mahalanobis variants
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [None, 0.3]},
                },
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.25, 0.5, 0.75, 1.0]},
                },
                {
                    "klass": MahalanobisRobust,
                    "hyperparameters": {
                        "contamination": [0.1, 0.2],
                        "n_iterations": [100],
                    },
                },
                # New concept erasure methods
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3]},
                },
                {
                    "klass": INLP,
                    "hyperparameters": {"n_iterations": [10, 35]},
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [1.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationSelection,
                    "hyperparameters": {
                        "retain_ratio": [0.3, 0.5, 0.7],
                    },
                },
                {
                    "klass": LEACEWithVarianceWeighting,
                    "hyperparameters": {
                        "leace_concept_type": ["dot_product", "cosine"],
                        "leace_whiten": [True, False],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case ConfigPurpose.FULL_EVALUATION:
            # Full hyperparameter sweep for all decorrelation functions.
            # Once they were calculated in parts, but the pipeline was significantly
            # improved and implementations revised.
            return [
                {"klass": OrthogonalDecomposition, "hyperparameters": {}},
                {
                    "klass": PowerNormalization,
                    "hyperparameters": {"alpha": [0.2, 0.3, 0.5]},
                },
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.25, 0.5, 0.75, 1.0]},
                },
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [None, 0.1, 0.3, 0.5]},
                },
                {
                    "klass": MahalanobisRobust,
                    "hyperparameters": {
                        "contamination": [0.1, 0.2],
                        "n_iterations": [100],
                    },
                },
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine", "projection"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [0.5, 1.0, 2.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationSelection,
                    "hyperparameters": {
                        "retain_ratio": [0.3, 0.5, 0.7],
                        "selection_criterion": ["importance", "variance"],
                    },
                },
                {
                    "klass": INLP,
                    "hyperparameters": {
                        "n_iterations": [10, 20, 35],
                        "regressor_reg": [0.1, 0.5, 1.0],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3, 5]},
                },
                {
                    "klass": LEACEWithVarianceWeighting,
                    "hyperparameters": {
                        "leace_concept_type": ["dot_product", "cosine"],
                        "leace_whiten": [True, False],
                        "dime_variance_power": [0.5, 1.0],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case ConfigPurpose.DECORRELATION_EXPLORATION:
            # Targeted grid for all-MiniLM-L6-v2 (384d) exploration.
            # 14 configs selected to maximize information from ~140 total
            # experiments (14 decorr × 5 clustering × 2 p-values).
            #
            # Selection based on 128d full evaluation (2026-02-28):
            # - 2664 experiments, only 14.4% improved over baseline
            # - MahalanobisShrinkage best (70.1% improve, +0.013 NDCG)
            # - MahalanobisResidual second (63.9% improve)
            # - OrthogonalDecomposition neutral (58.3%, not significant)
            # - Everything else ≤25% improve or deeply negative
            #
            # Three selection categories:
            # (1) Confirm 128d winners transfer to 384d
            # (2) Dimension-sensitive methods (erasure fraction changes)
            # (3) Negative controls
            return [
                # --- Category 1: 128d winners (5 configs) ---
                #
                # OrthogonalDecomposition: paper's primary method.
                # Coin-flip at 128d; must know if 384d differs.
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                # MahalanobisShrinkage: best 128d family.
                # Shrinkage more important at 384d (384×384 covariance
                # harder to estimate in small clusters).
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [0.1, 0.3]},
                },
                # MahalanobisResidual: second best 128d family.
                # Alpha blends Mahalanobis with identity; sensitivity
                # may shift with noisier 384d covariance.
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5]},
                },
                # --- Category 2: dimension-sensitive methods (7 configs) ---
                #
                # PCAWhitening: 384d has 3× more components to rotate.
                # k=0.5 retains 192 dims, k=1.0 retains all 384.
                # At 128d, whitening baselines (k=1.0) were strong
                # competitors; test if hierarchy adds value at 384d.
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.5, 1.0]},
                },
                # LEACE: erases 1 concept direction.
                # 1/384 = 0.26% vs 1/128 = 0.78% — 3× weaker erasure.
                # If LEACE improves at 384d, the 128d erasure was
                # too aggressive. whiten contrast tests oblique vs
                # regression erasure.
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product"],
                        "whiten": [True, False],
                    },
                },
                # INLP: iteratively nulls predictive directions.
                # 35 iters removes 35/384=9% vs 35/128=27% of space.
                # Iteration sweep (10 vs 35) directly probes the
                # dimensional effect. Single reg=0.1 sufficient.
                {
                    "klass": INLP,
                    "hyperparameters": {
                        "n_iterations": [10, 35],
                        "regressor_reg": [0.1],
                    },
                },
                # RLACE: rank-1 removes exactly 1 direction.
                # Cleanest probe of 1/384 vs 1/128 erasure fraction.
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1]},
                },
                # --- Category 3: negative controls (2 configs) ---
                #
                # LeastMagnitudeDIME: 0% improve at 128d.
                # Magnitude distribution changes at 384d; single
                # config checks if dimensionality helps.
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.4]},
                },
                # VarianceAnticorrelationWeighting: 0.3% improve at
                # 128d. Single baseline config confirms negative.
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [1.0],
                        "anticorrelation_power": [1.0],
                    },
                },
            ]

        case ConfigPurpose.HYPERPARAMETER_SEARCH:
            # Full comprehensive grid (original, for future use)
            return [
                # --- Already tested (2026-02-01/hyperparameter_search_195239.log) ---
                # {"klass": OrthogonalDecomposition, "hyperparameters": {}},
                # {
                #     "klass": MahalanobisResidual,
                #     "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                # },
                # {
                #     "klass": MahalanobisShrinkage,
                #     "hyperparameters": {"shrinkage": [None, 0.3]},
                # },
                # --- Already tested (2026-02-07/hyperparameter_search_135922.log) ---
                # {
                #     "klass": PCAWhitening,
                #     "hyperparameters": {"k_ratio": [0.25, 0.5, 0.75, 1.0]},
                # },
                # --- Partially tested (contamination=0.1 crashed on HDBSCAN, ---
                # --- contamination=0.2 not reached; 2026-02-07/hyperparameter_search_135922.log) ---
                {
                    "klass": MahalanobisRobust,
                    "hyperparameters": {
                        "contamination": [0.1, 0.2],
                        "n_iterations": [100],
                    },
                },
                # --- Not yet tested ---
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3, 5]},
                },
                {
                    "klass": INLP,
                    "hyperparameters": {
                        "n_iterations": [10, 20, 35],
                        "regressor_reg": [0.1, 0.5, 1.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [0.5, 1.0, 2.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationSelection,
                    "hyperparameters": {
                        "retain_ratio": [0.3, 0.5, 0.7],
                        "selection_criterion": ["importance", "variance"],
                    },
                },
                {
                    "klass": LEACEWithVarianceWeighting,
                    "hyperparameters": {
                        "leace_concept_type": ["dot_product", "cosine"],
                        "leace_whiten": [True, False],
                        "dime_variance_power": [0.5, 1.0],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


def _get_cqadupstack_merged_hyperparameters(
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
) -> list[HyperparameterEntry[IDecorrelateFromCentroid]]:
    """
    Decorrelation config for CQADupstack_merged dataset (~457k documents).

    Dataset characteristics:
    - 12 merged StackExchange communities
    - High-dimensional Q&A content
    - Uniform density distribution (challenging for clustering)
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
            ]

        case ConfigPurpose.FULL_EVALUATION:
            return _get_default_decorrelation_hyperparameters(purpose)

        case ConfigPurpose.CORRELATION_ANALYSIS:
            return [
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3]},
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [1.0],
                    },
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case ConfigPurpose.DECORRELATION_EXPLORATION:
            # Targeted grid for cross-model exploration (128d & 384d).
            # 14 configs mirroring SciDocs DECORRELATION_EXPLORATION
            # for cross-dataset comparability.
            #
            # Model-agnostic: same decorrelation methods for both
            # HPD-MiniLM-F128 (128d) and all-MiniLM-L6-v2 (384d).
            # Clustering configs (in clustering.py) differ per model.
            #
            # Categories (from SciDocs 128d IR results, 2026-02-28):
            # (1) SciDocs 128d winners — test Q&A domain transfer
            # (2) Dimension-sensitive — test 128d↔384d behavior
            # (3) Negative controls — confirm SciDocs negatives
            return [
                # --- Category 1: SciDocs 128d winners (5 configs) ---
                #
                # OrthogonalDecomposition: paper's primary method.
                # 58.3% improve at 128d SciDocs (coin-flip).
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                # MahalanobisShrinkage: best SciDocs 128d family
                # (70.1% improve, +0.013 NDCG). Shrinkage matters
                # more at 384d (larger covariance matrix).
                {
                    "klass": MahalanobisShrinkage,
                    "hyperparameters": {"shrinkage": [0.1, 0.3]},
                },
                # MahalanobisResidual: second best SciDocs 128d
                # (63.9% improve). Alpha blends Mahalanobis/identity.
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5]},
                },
                # --- Category 2: dimension-sensitive (7 configs) ---
                #
                # PCAWhitening: 384d has 3× more components to rotate.
                # Whitening helped 128d SciDocs (+0.011), hurt 384d
                # (-0.020). Test if CQADupStack shows same pattern.
                {
                    "klass": PCAWhitening,
                    "hyperparameters": {"k_ratio": [0.5, 1.0]},
                },
                # LEACE: erases 1 concept direction.
                # 1/128 = 0.78% vs 1/384 = 0.26% erasure fraction.
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product"],
                        "whiten": [True, False],
                    },
                },
                # INLP: iterative nullspace projection.
                # 35 iters: 35/128=27% vs 35/384=9% of space.
                {
                    "klass": INLP,
                    "hyperparameters": {
                        "n_iterations": [10, 35],
                        "regressor_reg": [0.1],
                    },
                },
                # RLACE: rank-1, cleanest 1-direction probe.
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1]},
                },
                # --- Category 3: negative controls (2 configs) ---
                #
                # LeastMagnitudeDIME: 0% improve at 128d SciDocs.
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.4]},
                },
                # VarianceAnticorrelationWeighting: 0.3% improve
                # at 128d SciDocs.
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [1.0],
                        "anticorrelation_power": [1.0],
                    },
                },
            ]

        case ConfigPurpose.HYPERPARAMETER_SEARCH:
            return [
                {
                    "klass": OrthogonalDecomposition,
                    "hyperparameters": {},
                },
                {
                    "klass": LEACE,
                    "hyperparameters": {
                        "concept_type": ["dot_product", "cosine", "projection"],
                        "whiten": [True, False],
                    },
                },
                {
                    "klass": RLACE,
                    "hyperparameters": {"rank": [1, 2, 3, 5]},
                },
                {
                    "klass": INLP,
                    "hyperparameters": {"n_iterations": [10, 20, 35]},
                },
                {
                    "klass": VarianceAnticorrelationWeighting,
                    "hyperparameters": {
                        "variance_power": [0.5, 1.0, 2.0],
                        "anticorrelation_power": [0.5, 1.0, 2.0],
                    },
                },
                {
                    "klass": VarianceAnticorrelationSelection,
                    "hyperparameters": {
                        "retain_ratio": [0.3, 0.5, 0.7],
                    },
                },
                {
                    "klass": MahalanobisResidual,
                    "hyperparameters": {"alpha": [0.3, 0.5, 0.7]},
                },
                {
                    "klass": LeastMagnitudeDIME,
                    "hyperparameters": {"alpha": [0.2, 0.4, 0.6, 0.8]},
                },
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


# Registry of dataset-specific decorrelation hyperparameter functions
_DATASET_DECORRELATION_HYPERPARAMETERS: dict[
    DatasetName,
    Callable[[ConfigPurpose], list[HyperparameterEntry[IDecorrelateFromCentroid]]],
] = {
    DatasetName.SCIDOCS: _get_scidocs_decorrelation_hyperparameters,
    DatasetName.CQADUPSTACK_MERGED: _get_cqadupstack_merged_hyperparameters,
}


def get_decorrelation_hyperparameters(
    dataset_name: DatasetName | str,
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
) -> list[HyperparameterEntry[IDecorrelateFromCentroid]]:
    """
    Get dataset-specific decorrelation hyperparameters.

    Falls back to default hyperparameters if no dataset-specific config exists.

    Args:
        dataset_name: Dataset name as DatasetName enum or string
        purpose: Configuration purpose (determines search space size)

    Returns:
        List of HyperparameterEntry configs for decorrelation functions
    """
    # Accept string for convenience, convert to enum
    logger.info(
        f"Loading decorrelation hyperparameters for dataset: {dataset_name}"
        f" with purpose: {purpose}"
    )

    if isinstance(dataset_name, str):
        try:
            dataset_name = DatasetName(dataset_name)
        except ValueError:
            logger.warning(f"Unknown dataset: {dataset_name}, using default config")
            # Unknown dataset, use default config
            return _get_default_decorrelation_hyperparameters(purpose)

    if dataset_name in _DATASET_DECORRELATION_HYPERPARAMETERS:
        return _DATASET_DECORRELATION_HYPERPARAMETERS[dataset_name](purpose)
    return _get_default_decorrelation_hyperparameters(purpose)
