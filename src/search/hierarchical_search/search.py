import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import numpy.typing as npt

from ..similarities import cosine_similarity
from .clustering import IClusteringAlgorithm
from .decorrelations import IDecorrelateFromCentroid


class HierarchicalVectorSearch:
    """
    The approach neutralizes common signals by decorrelating documents from cluster
    centroids, allowing the search to focus on nuanced differences within clusters.
    """

    def __init__(
        self,
        decorrelate_from_centroid: IDecorrelateFromCentroid,
        clustering_algorithm: IClusteringAlgorithm,
    ):
        self.decorrelate_from_centroid = decorrelate_from_centroid
        self.clustering_algorithm = clustering_algorithm
        self._init()

    def _init(self) -> None:
        # Storage for embeddings and clustering results
        self.corpus_embeddings: Optional[npt.NDArray[np.float64]] = None
        self.corpus_ids: Optional[list[str]] = None
        self.cluster_labels: Optional[npt.NDArray[np.int32]] = None
        self.centroids: Optional[npt.NDArray[np.float64]] = None
        self.differential_vectors: Optional[npt.NDArray[np.float64]] = None

        # Metadata for search
        self._cluster_doc_indices: Optional[dict[int, list[int]]] = None

    def clear(self) -> None:
        self._init()

    @staticmethod
    def calculate_num_search_clusters(k_clusters: int) -> int:
        # return max(1, int(0.25 * k_clusters))
        # return max(1, int(0.7 * k_clusters))
        return max(1, int(1 * k_clusters))
        # return k_clusters

    @staticmethod
    def calculate_compound_score(
        centroid_scores: npt.NDArray[np.float64],
        follower_scores: npt.NDArray[np.float64],
        *,
        p: float,
    ) -> npt.NDArray[np.float64]:
        return p * centroid_scores + (1 - p) * follower_scores

    def index(
        self, corpus_embeddings: npt.NDArray[np.float64], corpus_ids: list[str]
    ) -> None:
        """
        Index the corpus by clustering and creating differential vectors.

        Steps:
        1. Store corpus embeddings and IDs
        2. Calculate optimal number of clusters K using clustering algorithm
        3. Create configured clustering algorithm instance
        4. Perform clustering and extract centroids and cluster labels
        5. Create differential vectors for each cluster

        Args:
            corpus_embeddings: Document embeddings, shape [n_docs, embedding_dim]
            corpus_ids: List of document IDs corresponding to embeddings
        """
        embeddings_count = len(corpus_embeddings)
        if embeddings_count != len(corpus_ids):
            raise ValueError(
                f"Number of embeddings ({embeddings_count}) must match "
                f"number of IDs ({len(corpus_ids)})"
            )

        # Step 1: Store corpus data
        # Optimized: Ensure arrays are contiguous for better cache performance
        self.corpus_embeddings = np.ascontiguousarray(
            corpus_embeddings, dtype=np.float64
        )
        self.corpus_ids = corpus_ids

        # Step 2: Fit the clustering algorithm
        # Note: calculate_num_clusters() provides an estimate, but algorithms like
        # HDBSCAN determine the actual number of clusters automatically
        self.cluster_labels = self.clustering_algorithm.fit_predict(corpus_embeddings)

        # Step 4: Get cluster centroids
        self.centroids = self.clustering_algorithm.cluster_centers

        # Step 5: Create differential vectors
        # Initialize array for differential vectors
        self.differential_vectors: Optional[npt.NDArray[np.float64]] = None

        # Build cluster document indices mapping
        assert self.centroids is not None
        assert self.cluster_labels is not None
        centroids = self.centroids
        cluster_labels = self.cluster_labels

        # Use actual number of centroids, not the estimate
        # HDBSCAN may produce fewer clusters than estimated
        actual_num_clusters = len(centroids)

        self._cluster_doc_indices = {}
        for cluster_id in range(actual_num_clusters):
            cluster_mask = cluster_labels == cluster_id
            doc_indices = np.where(cluster_mask)[0]
            self._cluster_doc_indices[cluster_id] = doc_indices.tolist()

            # Get documents in this cluster
            cluster_docs = corpus_embeddings[cluster_mask]

            # Get centroid for this cluster
            centroid = centroids[cluster_id]

            # Subtract documents from centroid (keep centroid itself unchanged)
            # Note: Centroid is not subtracted from itself; only follower documents
            differential = self.decorrelate_from_centroid(cluster_docs, centroid)

            # Store differential vectors
            # * Some algorithms may reduce the number of dimensions, therefore we
            # * calculate the number of dimensions N_d from the differential vectors.
            # * However, if N_d changes from call to call, we let it error out.
            if self.differential_vectors is None:
                self.differential_vectors = np.zeros(
                    (embeddings_count, differential.shape[1])
                )
            self.differential_vectors[cluster_mask] = differential

    def search(
        self, query_embedding: npt.NDArray[np.float64], top_k: int, p: float = 0.5
    ) -> list[tuple[str, float]]:
        """
        Search for top-k most relevant documents using hierarchical approach.

        Returns:
            List of (document_id, score) tuples, sorted by score (descending)
        """
        centroids = self.centroids
        corpus_embeddings = self.corpus_embeddings
        differential_vectors = self.differential_vectors
        corpus_ids = self.corpus_ids
        cluster_doc_indices = self._cluster_doc_indices

        assert centroids is not None
        assert corpus_embeddings is not None
        assert differential_vectors is not None
        assert corpus_ids is not None
        assert cluster_doc_indices is not None

        # Ensure query is 1D and contiguous
        if query_embedding.ndim != 1:
            query_embedding = query_embedding.flatten()
        # Optimized: Ensure query is contiguous for better cache performance
        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float64)

        # Step 1: Calculate number of clusters to search
        k_clusters = len(centroids)
        m_clusters = self.calculate_num_search_clusters(k_clusters)

        # Step 2: Find M closest clusters
        # Compute similarity between query and all centroids
        centroid_similarities = cosine_similarity(query_embedding, centroids).flatten()

        # Optimized: Use argpartition instead of full argsort for top-k selection
        # This is much faster for large arrays when we only need top-k elements
        if m_clusters >= len(centroid_similarities):
            # If we need all clusters, just use argsort
            top_cluster_indices = np.argsort(centroid_similarities)[::-1]
        else:
            # Use argpartition to get top M clusters without full sort
            # argpartition partially sorts, putting top m_clusters at the end
            top_m_indices = np.argpartition(centroid_similarities, -m_clusters)[
                -m_clusters:
            ]
            # Sort only the top M to get them in descending order
            top_cluster_indices = top_m_indices[
                np.argsort(centroid_similarities[top_m_indices])[::-1]
            ]

        # Step 3: Search within selected clusters
        all_scores: list[tuple[int, float]] = []  # list of (doc_idx, score) tuples

        for cluster_id in top_cluster_indices:
            # Get cluster centroid
            centroid = centroids[cluster_id]

            # Get document indices in this cluster
            doc_indices = cluster_doc_indices[cluster_id]

            if len(doc_indices) == 0:
                continue

            # Subtract query from cluster centroid
            query_diff = self.decorrelate_from_centroid(
                query_embedding.reshape(1, -1), centroid
            ).flatten()

            # Compute centroid similarity score (for all docs in cluster)
            centroid_score = centroid_similarities[cluster_id]

            # Get differential vectors for documents in this cluster
            cluster_differential_vectors = differential_vectors[doc_indices]

            # Compute follower similarity scores
            follower_scores = cosine_similarity(
                query_diff, cluster_differential_vectors
            ).flatten()

            # Calculate compound scores
            centroid_scores_array = np.full(len(doc_indices), centroid_score)
            compound_scores = self.calculate_compound_score(
                centroid_scores_array, follower_scores, p=p
            )

            # Collect scores for this cluster
            for doc_idx, score in zip(doc_indices, compound_scores):
                all_scores.append((doc_idx, score))

        # Step 4 & 5: Sort all documents by score and return top-k
        # Optimized: Use numpy operations for faster top-k selection
        if len(all_scores) == 0:
            return []

        # Convert to numpy array for faster operations
        doc_indices_array = np.array([idx for idx, _ in all_scores], dtype=np.int32)
        scores_array = np.array([score for _, score in all_scores], dtype=np.float64)

        # Use argpartition for faster top-k selection (much faster than full sort)
        k_actual = min(top_k, len(scores_array))
        if k_actual >= len(scores_array):
            # Need all results, just sort
            top_k_indices = np.argsort(scores_array)[::-1]
        else:
            # Use argpartition to get top k without full sort
            top_k_indices = np.argpartition(scores_array, -k_actual)[-k_actual:]
            # Sort only the top k to get them in descending order
            top_k_indices = top_k_indices[np.argsort(scores_array[top_k_indices])[::-1]]

        # Extract top-k results
        top_results = [
            (doc_indices_array[idx], scores_array[idx]) for idx in top_k_indices
        ]

        # Convert document indices to IDs
        results = [
            (corpus_ids[doc_idx], float(score)) for doc_idx, score in top_results
        ]

        return results

    def save(self, filepath: str) -> None:
        """
        Save the indexed model to disk using pickle.

        Saves a single file:
        - {filepath}.pkl: Complete model state

        Args:
            filepath: Path for saving (without extension, .pkl will be added)

        Raises:
            RuntimeError: If index has not been built yet
        """
        if self.corpus_embeddings is None or self.centroids is None:
            raise RuntimeError("Index must be built before saving. Call index() first.")

        # Ensure directory exists
        filepath_obj = Path(filepath)
        if filepath_obj.suffix != ".pkl":
            filepath = f"{filepath}.pkl"
        filepath_obj = Path(filepath)
        filepath_obj.parent.mkdir(parents=True, exist_ok=True)

        # Save entire instance state using pickle
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filepath: str) -> "HierarchicalVectorSearch":
        """
        Load a saved model from disk.

        Loads from a single pickle file:
        - {filepath}.pkl: Complete model state

        Args:
            filepath: Path to load from (with or without .pkl extension)

        Returns:
            Loaded HierarchicalVectorSearch instance

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        # Handle file extension
        if not filepath.endswith(".pkl"):
            filepath = f"{filepath}.pkl"

        # Check file exists
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        # Load entire instance from pickle
        with open(filepath, "rb") as f:
            instance = pickle.load(f)

        return instance
