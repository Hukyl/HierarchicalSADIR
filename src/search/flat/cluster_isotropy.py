"""Cluster-based Isotropy Enhancement for flat vector search.

Faithful replication of Rajaee & Pilehvar (ACL 2021):
"A Cluster-based Approach for Improving Isotropy in Contextual Embedding Space"

Algorithm: K-means → subtract per-cluster mean → PCA per cluster →
remove top-D principal components → flat cosine on all residuals.
"""

import logging
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from ..protocols import IVectorSearch
from .base import SequentialVectorSearch

logger = logging.getLogger(__name__)


class ClusterIsotropySearch(IVectorSearch):
    """Flat vector search with per-cluster isotropy enhancement.

    Clusters corpus embeddings via K-means, subtracts each cluster's mean,
    removes the top-D principal components per cluster, then searches all
    residuals with flat cosine similarity.  The centroid signal is discarded
    (not used for scoring), matching the paper's methodology.
    """

    def __init__(self, n_clusters: int, n_pc: int) -> None:
        self._n_clusters = n_clusters
        self._n_pc = n_pc
        self._inner = SequentialVectorSearch()

        self._cluster_centers: npt.NDArray[np.float64] | None = None
        self._cluster_means: list[npt.NDArray[np.float64]] | None = None
        self._cluster_top_pcs: list[npt.NDArray[np.float64]] | None = None

    @implements
    def index(
        self, corpus_embeddings: npt.NDArray[np.float64], corpus_ids: List[str]
    ) -> None:
        n_samples, n_features = corpus_embeddings.shape

        # Step 1: K-means clustering
        kmeans = KMeans(
            n_clusters=self._n_clusters, n_init=10, random_state=42
        )
        labels = kmeans.fit_predict(corpus_embeddings)
        self._cluster_centers = kmeans.cluster_centers_

        # Step 2: Per-cluster mean subtraction + PCA direction removal
        cluster_means: list[npt.NDArray[np.float64]] = []
        cluster_top_pcs: list[npt.NDArray[np.float64]] = []
        all_residuals = np.zeros_like(corpus_embeddings)

        for cluster_id in range(self._n_clusters):
            mask = labels == cluster_id
            cluster_vecs = corpus_embeddings[mask]
            n_cluster_samples = cluster_vecs.shape[0]

            # True cluster mean
            cluster_mean = cluster_vecs.mean(axis=0)
            cluster_means.append(cluster_mean)

            # Zero-mean
            centered = cluster_vecs - cluster_mean

            # PCA per cluster — clamp n_pc for small clusters
            max_components = min(n_cluster_samples, n_features)
            n_pc_actual = min(self._n_pc, max_components)

            if n_pc_actual > 0 and n_cluster_samples > 1:
                pca = PCA(n_components=max_components)
                pca.fit(centered)
                top_pcs = pca.components_[:n_pc_actual]  # (n_pc_actual, n_features)
                cluster_top_pcs.append(top_pcs)

                # Remove top-D PCs: residual = centered - projection onto top PCs
                projections = centered @ top_pcs.T @ top_pcs
                residuals = centered - projections
            else:
                cluster_top_pcs.append(np.empty((0, n_features), dtype=np.float64))
                residuals = centered

            all_residuals[mask] = residuals

        self._cluster_means = cluster_means
        self._cluster_top_pcs = cluster_top_pcs

        # Step 3: Delegate flat search on residuals
        self._inner.index(all_residuals, corpus_ids)

    @implements
    def search(
        self, query_embedding: npt.NDArray[np.float64], top_k: int
    ) -> List[Tuple[str, float]]:
        if self._cluster_centers is None:
            raise ValueError("Vector store must be indexed before searching.")

        assert self._cluster_means is not None
        assert self._cluster_top_pcs is not None

        # Assign query to nearest centroid (Euclidean, matching K-means)
        distances = np.linalg.norm(self._cluster_centers - query_embedding, axis=1)
        cluster_id = int(np.argmin(distances))

        # Apply same transform: subtract cluster mean, remove top PCs
        transformed = query_embedding - self._cluster_means[cluster_id]
        top_pcs = self._cluster_top_pcs[cluster_id]
        if top_pcs.shape[0] > 0:
            transformed = transformed - (transformed @ top_pcs.T @ top_pcs)

        return self._inner.search(transformed, top_k)

    @implements
    def clear(self) -> None:
        self._inner.clear()
        self._cluster_centers = None
        self._cluster_means = None
        self._cluster_top_pcs = None

    def __repr__(self) -> str:
        return f"ClusterIsotropySearch(n_clusters={self._n_clusters}, n_pc={self._n_pc})"
