import numpy as np
import pytest

from ...search.hierarchical_search.decorrelations import PCAWhitening
from .whitening import WhiteningSequentialSearch


class TestWhiteningSequentialSearch:
    def test_index_and_search_basic(self):
        # Arrange
        rng = np.random.default_rng(42)
        embeddings = rng.standard_normal((50, 16)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(50)]
        query = rng.standard_normal(16).astype(np.float64)
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=1.0))

        # Act
        search.index(embeddings, ids)
        results = search.search(query, top_k=5)

        # Assert
        assert len(results) == 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(r[0], str) for r in results)
        assert all(isinstance(r[1], float) for r in results)

    def test_whitened_embeddings_are_decorrelated(self):
        # Arrange
        rng = np.random.default_rng(123)
        n, d = 200, 8
        embeddings = rng.standard_normal((n, d)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(n)]
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=1.0))

        # Act
        search.index(embeddings, ids)
        whitened = search._inner._embeddings

        # Assert — covariance should be approximately diagonal with unit variance
        assert whitened is not None
        cov = np.cov(whitened, rowvar=False)
        # Off-diagonal elements should be near zero
        off_diag = cov - np.diag(np.diag(cov))
        assert np.allclose(off_diag, 0, atol=0.15)

    def test_dimensionality_reduction(self):
        # Arrange
        rng = np.random.default_rng(99)
        embeddings = rng.standard_normal((100, 16)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(100)]
        query = rng.standard_normal(16).astype(np.float64)
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=0.5))

        # Act
        search.index(embeddings, ids)
        results = search.search(query, top_k=3)

        # Assert — output dimension should be halved
        assert search._inner._embeddings is not None
        assert search._inner._embeddings.shape == (100, 8)
        assert len(results) == 3

    def test_clear_resets_state(self):
        # Arrange
        rng = np.random.default_rng(7)
        embeddings = rng.standard_normal((20, 8)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(20)]
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=1.0))
        search.index(embeddings, ids)

        # Act
        search.clear()

        # Assert
        assert search._global_mean is None
        assert search._inner._embeddings is None

    def test_search_uses_cached_transform(self):
        # Arrange
        rng = np.random.default_rng(55)
        embeddings = rng.standard_normal((30, 8)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(30)]
        query = rng.standard_normal(8).astype(np.float64)
        pca = PCAWhitening(k_ratio=1.0)
        search = WhiteningSequentialSearch(pca)

        # Act
        search.index(embeddings, ids)
        cache_size_after_index = len(pca._cached_transform)
        search.search(query, top_k=5)
        cache_size_after_search = len(pca._cached_transform)

        # Assert — cache should have been populated during index (1 entry for global mean)
        # and reused during search (no new entry)
        assert cache_size_after_index == 1
        assert cache_size_after_search == 1

    def test_single_embedding(self):
        # Arrange
        rng = np.random.default_rng(0)
        embeddings = rng.standard_normal((1, 8)).astype(np.float64)
        ids = ["only_doc"]
        query = rng.standard_normal(8).astype(np.float64)
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=1.0))

        # Act
        search.index(embeddings, ids)
        results = search.search(query, top_k=1)

        # Assert
        assert len(results) == 1
        assert results[0][0] == "only_doc"

    def test_search_before_index_raises(self):
        # Arrange
        query = np.array([1.0, 2.0, 3.0])
        search = WhiteningSequentialSearch(PCAWhitening(k_ratio=1.0))

        # Act & Assert
        with pytest.raises(ValueError, match="indexed"):
            search.search(query, top_k=1)
