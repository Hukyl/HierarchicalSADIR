"""Tests for config_layer formatting: serialization, deserialization, display names."""

import pytest

from .base import HyperparameterEntry
from .clustering import HDBSCANClustering
from .clustering_composites import (
    KMeansClusteringWithNClusters,
    PCAHDBSCANClustering,
    PCAKMeansClustering,
    UMAPHDBSCANClustering,
)
from .decorrelations import (
    INLP,
    LEACE,
    RLACE,
    LEACEWithVarianceWeighting,
    LeastMagnitudeDIME,
    OrthogonalDecomposition,
    PCAWhitening,
    VarianceAnticorrelationSelection,
)
from .formatting import (
    ALGORITHM_NAME_MAP,
    HUMAN_READABLE_NAME_MAP,
    _coerce_value,
    _parse_hyperparameter_string,
    destringify_hyperparameters,
    expand_hyperparameters,
    extract_hyperparameters,
    format_clustering_params,
    format_decorrelation_params,
    get_algorithm_type,
    get_decorrelation_type,
    human_readable_name,
    stringify_algorithm,
    stringify_hyperparameters,
)


class TestStringifyAlgorithm:
    def test_known_class(self):
        # Arrange
        cls = LEACE

        # Act
        result = stringify_algorithm(cls)

        # Assert
        assert result == "leace"

    def test_composite_class(self):
        # Arrange
        cls = PCAKMeansClustering

        # Act
        result = stringify_algorithm(cls)

        # Assert
        assert result == "pca_kmeans"

    def test_unknown_class_raises(self):
        # Arrange
        cls = object

        # Act & Assert
        with pytest.raises(KeyError):
            stringify_algorithm(cls)


class TestStringifyHyperparameters:
    def test_no_hyperparameters(self):
        # Arrange
        cls = LEACE
        params = {}

        # Act
        result = stringify_hyperparameters(cls, params)

        # Assert
        assert result == "leace"

    def test_single_numeric_param(self):
        # Arrange
        cls = RLACE
        params = {"rank": 1}

        # Act
        result = stringify_hyperparameters(cls, params)

        # Assert
        assert result == "rlace_rank=1"

    def test_multiple_params_sorted(self):
        # Arrange
        cls = PCAKMeansClustering
        params = {"n_clusters": 14, "n_components": 64}

        # Act
        result = stringify_hyperparameters(cls, params)

        # Assert
        assert result == "pca_kmeans_n_clusters=14_n_components=64"

    def test_string_param_value(self):
        # Arrange
        cls = LEACE
        params = {"concept_type": "dot_product", "whiten": True}

        # Act
        result = stringify_hyperparameters(cls, params)

        # Assert
        assert result == "leace_concept_type=dot_product_whiten=True"

    def test_float_param(self):
        # Arrange
        cls = PCAWhitening
        params = {"k_ratio": 0.25}

        # Act
        result = stringify_hyperparameters(cls, params)

        # Assert
        assert result == "pca_whitening_k_ratio=0.25"


class TestCoerceValue:
    def test_integer(self):
        # Arrange
        value_str = "42"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result == 42
        assert isinstance(result, int)

    def test_float(self):
        # Arrange
        value_str = "0.25"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result == 0.25
        assert isinstance(result, float)

    def test_true(self):
        # Arrange
        value_str = "True"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result is True

    def test_false(self):
        # Arrange
        value_str = "False"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result is False

    def test_none(self):
        # Arrange
        value_str = "None"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result is None

    def test_string_passthrough(self):
        # Arrange
        value_str = "dot_product"

        # Act
        result = _coerce_value(value_str)

        # Assert
        assert result == "dot_product"
        assert isinstance(result, str)


class TestParseHyperparameterString:
    def test_single_numeric_param(self):
        # Arrange
        remainder = "rank=1"
        cls = RLACE

        # Act
        result = _parse_hyperparameter_string(remainder, cls)

        # Assert
        assert result == {"rank": 1}

    def test_multiple_numeric_params(self):
        # Arrange
        remainder = "n_clusters=14_n_components=64"
        cls = PCAKMeansClustering

        # Act
        result = _parse_hyperparameter_string(remainder, cls)

        # Assert
        assert result == {"n_clusters": 14, "n_components": 64}

    def test_string_value_with_underscores(self):
        # Arrange
        remainder = "concept_type=dot_product_whiten=True"
        cls = LEACE

        # Act
        result = _parse_hyperparameter_string(remainder, cls)

        # Assert
        assert result == {"concept_type": "dot_product", "whiten": True}

    def test_empty_string(self):
        # Arrange
        remainder = ""
        cls = LEACE

        # Act
        result = _parse_hyperparameter_string(remainder, cls)

        # Assert
        assert result == {}

    def test_no_equals_sign(self):
        # Arrange
        remainder = "something"
        cls = LEACE

        # Act
        result = _parse_hyperparameter_string(remainder, cls)

        # Assert
        assert result == {}


class TestDestringifyHyperparameters:
    def test_plain_algorithm_name(self):
        # Arrange
        name = "leace"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is LEACE
        assert params == {}

    def test_algorithm_with_numeric_params(self):
        # Arrange
        name = "rlace_rank=1"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is RLACE
        assert params == {"rank": 1}

    def test_algorithm_with_string_params(self):
        # Arrange
        name = "leace_concept_type=dot_product_whiten=True"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is LEACE
        assert params == {"concept_type": "dot_product", "whiten": True}

    def test_multi_word_prefix(self):
        # Arrange
        name = "pca_whitening_k_ratio=0.25"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is PCAWhitening
        assert params == {"k_ratio": 0.25}

    def test_composite_clustering(self):
        # Arrange
        name = "pca_kmeans_n_components=64_n_clusters=14"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is PCAKMeansClustering
        assert params == {"n_components": 64, "n_clusters": 14}

    def test_unknown_algorithm_raises(self):
        # Arrange
        name = "unknown_foo=1"

        # Act & Assert
        with pytest.raises(ValueError, match="Unknown algorithm"):
            destringify_hyperparameters(name)

    def test_leace_with_variance_weighting(self):
        # Arrange
        name = "leace_with_variance_weighting"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is LEACEWithVarianceWeighting
        assert params == {}

    def test_least_magnitude_dime(self):
        # Arrange
        name = "least_magnitude_dime"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is LeastMagnitudeDIME
        assert params == {}

    def test_variance_anticorrelation_selection(self):
        # Arrange
        name = "variance_anticorrelation_selection"

        # Act
        cls, params = destringify_hyperparameters(name)

        # Assert
        assert cls is VarianceAnticorrelationSelection
        assert params == {}


class TestRoundTrip:
    """Verify stringify -> destringify round-trip preserves data."""

    @pytest.mark.parametrize(
        "cls,params",
        [
            (LEACE, {}),
            (RLACE, {"rank": 1}),
            (PCAWhitening, {"k_ratio": 0.25}),
            (PCAKMeansClustering, {"n_components": 64, "n_clusters": 14}),
            (KMeansClusteringWithNClusters, {"n_clusters": 20, "n_init": 10}),
            (OrthogonalDecomposition, {}),
            (INLP, {}),
        ],
    )
    def test_round_trip(self, cls, params):
        # Arrange
        name = stringify_hyperparameters(cls, params)

        # Act
        recovered_cls, recovered_params = destringify_hyperparameters(name)

        # Assert
        assert recovered_cls is cls
        assert recovered_params == params


class TestHumanReadableName:
    def test_known_name(self):
        # Arrange
        name = "leace"

        # Act
        result = human_readable_name(name)

        # Assert
        assert result == "LEACE"

    def test_composite_clustering(self):
        # Arrange
        name = "pca_kmeans"

        # Act
        result = human_readable_name(name)

        # Assert
        assert result == "PCA K-Means"

    def test_unknown_name_raises(self):
        # Arrange
        name = "nonexistent"

        # Act & Assert
        with pytest.raises(KeyError):
            human_readable_name(name)

    def test_all_algorithm_names_have_human_readable(self):
        """Every entry in ALGORITHM_NAME_MAP should have a HUMAN_READABLE_NAME_MAP entry."""
        # Arrange
        base_names = set(ALGORITHM_NAME_MAP.values())

        # Act & Assert
        for name in base_names:
            assert name in HUMAN_READABLE_NAME_MAP, (
                f"'{name}' in ALGORITHM_NAME_MAP but missing from HUMAN_READABLE_NAME_MAP"
            )


class TestExpandHyperparameters:
    def test_single_class_no_params(self):
        # Arrange
        entries: list[HyperparameterEntry] = [
            {"klass": OrthogonalDecomposition, "hyperparameters": None}
        ]

        # Act
        result = expand_hyperparameters(entries)

        # Assert
        assert "orthogonal" in result
        assert isinstance(result["orthogonal"], OrthogonalDecomposition)

    def test_single_class_with_params(self):
        # Arrange
        entries: list[HyperparameterEntry] = [
            {"klass": RLACE, "hyperparameters": {"rank": [1, 2]}}
        ]

        # Act
        result = expand_hyperparameters(entries)

        # Assert
        assert "rlace_rank=1" in result
        assert "rlace_rank=2" in result
        assert len(result) == 2

    def test_cartesian_product(self):
        # Arrange
        entries: list[HyperparameterEntry] = [
            {
                "klass": KMeansClusteringWithNClusters,
                "hyperparameters": {"n_clusters": [10, 20], "n_init": [5, 10]},
            }
        ]

        # Act
        result = expand_hyperparameters(entries)

        # Assert
        assert len(result) == 4
        assert "kmeans_n_clusters=10_n_init=5" in result
        assert "kmeans_n_clusters=10_n_init=10" in result
        assert "kmeans_n_clusters=20_n_init=5" in result
        assert "kmeans_n_clusters=20_n_init=10" in result


# ---------------------------------------------------------------------------
# Display / analysis helper tests
# ---------------------------------------------------------------------------


class TestExtractHyperparameters:
    def test_known_algorithm_with_params(self):
        # Arrange
        name = "rlace_rank=1"

        # Act
        result = extract_hyperparameters(name)

        # Assert
        assert result == {"rank": 1}

    def test_clustering_with_multiple_params(self):
        # Arrange
        name = "pca_kmeans_n_components=64_n_clusters=14"

        # Act
        result = extract_hyperparameters(name)

        # Assert
        assert result == {"n_components": 64, "n_clusters": 14}

    def test_string_param_values(self):
        # Arrange
        name = "leace_concept_type=dot_product_whiten=True"

        # Act
        result = extract_hyperparameters(name)

        # Assert
        assert result == {"concept_type": "dot_product", "whiten": True}

    def test_no_params(self):
        # Arrange
        name = "leace"

        # Act
        result = extract_hyperparameters(name)

        # Assert
        assert result == {}

    def test_unknown_algorithm_returns_empty(self):
        # Arrange
        name = "unknown_foo=bar"

        # Act
        result = extract_hyperparameters(name)

        # Assert
        assert result == {}


class TestGetAlgorithmType:
    def test_clustering_with_params(self):
        # Arrange
        name = "pca_kmeans_n_components=64_n_clusters=14"

        # Act
        result = get_algorithm_type(name)

        # Assert
        assert result == "PCA K-Means"

    def test_decorrelation_with_params(self):
        # Arrange
        name = "leace_concept_type=dot_product"

        # Act
        result = get_algorithm_type(name)

        # Assert
        assert result == "LEACE"

    def test_plain_name(self):
        # Arrange
        name = "hdbscan"

        # Act
        result = get_algorithm_type(name)

        # Assert
        assert result == "HDBSCAN"

    def test_unknown_fallback(self):
        # Arrange
        name = "exotic_thing_x=1"

        # Act
        result = get_algorithm_type(name)

        # Assert
        assert result == "EXOTIC"

    def test_alias_matches_get_algorithm_type(self):
        # Arrange
        name = "leace_with_variance_weighting"

        # Act & Assert
        assert get_decorrelation_type(name) == get_algorithm_type(name)


class TestFormatClusteringParams:
    def test_kmeans_with_skip(self):
        # Arrange
        name = "kmeans_n_clusters=14_n_init=50_random_state=42"

        # Act
        result = format_clustering_params(name)

        # Assert
        assert result == "k=14, init=50"

    def test_pca_kmeans(self):
        # Arrange
        name = "pca_kmeans_n_components=64_n_clusters=14"

        # Act
        result = format_clustering_params(name)

        # Assert
        # Sorted by original param name: n_clusters < n_components
        assert result == "k=14, comp=64"

    def test_no_params(self):
        # Arrange
        name = "kmeans"

        # Act
        result = format_clustering_params(name)

        # Assert
        assert result == "-"

    def test_unknown_algorithm(self):
        # Arrange
        name = "unknown_algo"

        # Act
        result = format_clustering_params(name)

        # Assert
        assert result == "-"


class TestFormatDecorrelationParams:
    def test_numeric_params(self):
        # Arrange
        name = "rlace_rank=1"

        # Act
        result = format_decorrelation_params(name)

        # Assert
        assert result == "rank=1"

    def test_string_params(self):
        # Arrange
        name = "leace_concept_type=dot_product_whiten=True"

        # Act
        result = format_decorrelation_params(name)

        # Assert
        assert result == "concept_type=dot_product, whiten=True"

    def test_no_params(self):
        # Arrange
        name = "orthogonal"

        # Act
        result = format_decorrelation_params(name)

        # Assert
        assert result == "-"

    def test_unknown_algorithm(self):
        # Arrange
        name = "unknown_algo"

        # Act
        result = format_decorrelation_params(name)

        # Assert
        assert result == "-"
