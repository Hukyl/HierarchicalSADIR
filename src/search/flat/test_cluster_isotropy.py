import numpy as np
import pytest

from .cluster_isotropy import ClusterIsotropySearch


class TestClusterIsotropySearch:
    def test_index_and_search_basic(self):
        # Arrange
        rng = np.random.default_rng(42)
        embeddings = rng.standard_normal((100, 16)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(100)]
        query = rng.standard_normal(16).astype(np.float64)
        search = ClusterIsotropySearch(n_clusters=5, n_pc=3)

        # Act
        search.index(embeddings, ids)
        results = search.search(query, top_k=10)

        # Assert
        assert len(results) == 10
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(isinstance(doc_id, str) for doc_id, _ in results)
        assert all(isinstance(score, float) for _, score in results)

    def test_residuals_pc_projection_near_zero(self):
        # Arrange
        rng = np.random.default_rng(123)
        embeddings = rng.standard_normal((200, 16)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(200)]
        search = ClusterIsotropySearch(n_clusters=4, n_pc=3)

        # Act
        search.index(embeddings, ids)
        residuals = search._inner._embeddings
        assert residuals is not None

        # Assert — for each cluster, residuals projected onto removed PCs ≈ 0
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
        labels = kmeans.fit_predict(embeddings)

        assert search._cluster_top_pcs is not None
        for cluster_id in range(4):
            mask = labels == cluster_id
            cluster_residuals = residuals[mask]
            top_pcs = search._cluster_top_pcs[cluster_id]
            if top_pcs.shape[0] > 0:
                projection_norms = np.linalg.norm(
                    cluster_residuals @ top_pcs.T, axis=1
                )
                np.testing.assert_allclose(
                    projection_norms, 0.0, atol=1e-10
                )

    def test_clear_resets_state(self):
        # Arrange
        rng = np.random.default_rng(42)
        embeddings = rng.standard_normal((50, 8)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(50)]
        search = ClusterIsotropySearch(n_clusters=3, n_pc=2)
        search.index(embeddings, ids)

        # Act
        search.clear()

        # Assert
        assert search._cluster_centers is None
        assert search._cluster_means is None
        assert search._cluster_top_pcs is None

    def test_search_before_index_raises(self):
        # Arrange
        query = np.random.default_rng(42).standard_normal(8).astype(np.float64)
        search = ClusterIsotropySearch(n_clusters=3, n_pc=2)

        # Act & Assert
        with pytest.raises(ValueError, match="indexed before searching"):
            search.search(query, top_k=5)

    def test_n_pc_clamped_for_small_clusters(self):
        # Arrange — force some very small clusters by using few samples
        rng = np.random.default_rng(99)
        # 10 samples, 8 features, 5 clusters → ~2 samples per cluster
        embeddings = rng.standard_normal((10, 8)).astype(np.float64)
        ids = [f"doc_{i}" for i in range(10)]
        query = rng.standard_normal(8).astype(np.float64)
        search = ClusterIsotropySearch(n_clusters=5, n_pc=20)

        # Act — should not crash despite n_pc > n_samples_per_cluster
        search.index(embeddings, ids)
        results = search.search(query, top_k=3)

        # Assert
        assert len(results) == 3
