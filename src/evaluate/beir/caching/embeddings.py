"""File-based embedding cache implementation."""

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def cache_query_embeddings(
    embeddings: Embeddings, queries: dict[str, str]
) -> dict[str, np.ndarray]:
    """
    Compute embeddings for all queries.

    Information Expert: Embeddings object is the expert for computing
    its own embeddings.

    Args:
        embeddings: The embeddings model to use
        queries: Dictionary mapping query_id to query text

    Returns:
        Dictionary mapping query_id to embedding array
    """
    query_embeddings: dict[str, np.ndarray] = {}

    # Compute embeddings for all queries
    query_texts = list(queries.values())
    query_ids = list(queries.keys())

    # Embed queries in batches for efficiency
    batch_size = 100
    for i in range(0, len(query_texts), batch_size):
        batch_texts = query_texts[i : i + batch_size]
        batch_ids = query_ids[i : i + batch_size]

        # Use embed_documents for batch processing
        batch_embeddings = embeddings.embed_documents(batch_texts)

        # Map back to query IDs
        for query_id, embedding in zip(batch_ids, batch_embeddings):
            query_embeddings[query_id] = np.array(embedding, dtype=np.float64)

    return query_embeddings


class EmbeddingCache:
    """
    File-based embedding cache implementation.

    Pure Fabrication: Handles file I/O and storage structure without
    representing a domain concept.
    """

    def __init__(self, cache_dir: Path):
        """
        Initialize the embedding cache.

        Args:
            cache_dir: Base directory for cache storage
        """
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, dataset_name: str, model_id: str, store_type: str) -> Path:
        """
        Get the cache directory path for a given dataset, model, and store type.

        Args:
            dataset_name: Name of the dataset
            model_id: Unique identifier for the embedding model
            store_type: Type of vector store ('flat' or 'max_p')

        Returns:
            Path to the cache directory
        """
        return self.cache_dir / dataset_name / model_id / store_type

    def save_corpus_embeddings(
        self, path: Path, state: dict[str, Any], metadata: dict[str, Any]
    ) -> None:
        """
        Save corpus embeddings state and metadata to cache.

        Args:
            path: Cache directory path
            state: Vector store state dictionary (from export_state())
            metadata: Additional metadata (embedding dims, counts, etc.)
        """
        path.mkdir(parents=True, exist_ok=True)

        # Save state as pickle
        state_path = path / "corpus_embeddings.pkl"
        with open(state_path, "wb") as f:
            pickle.dump(state, f)

        # Save metadata as JSON
        metadata_path = path / "corpus_metadata.json"
        # Convert numpy types to Python types for JSON serialization
        json_metadata = self._convert_to_json_serializable(metadata)
        with open(metadata_path, "w") as f:
            json.dump(json_metadata, f, indent=2)

        logger.info(f"Saved corpus embeddings to {path}")

    def load_corpus_embeddings(
        self, path: Path
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Load corpus embeddings state and metadata from cache.

        Args:
            path: Cache directory path

        Returns:
            Tuple of (state, metadata)

        Raises:
            FileNotFoundError: If cache files don't exist
        """
        state_path = path / "corpus_embeddings.pkl"
        metadata_path = path / "corpus_metadata.json"

        if not state_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(f"Cache not found at {path}")

        # Load state from pickle
        with open(state_path, "rb") as f:
            state = pickle.load(f)

        # Load metadata from JSON
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        logger.info(f"Loaded corpus embeddings from {path}")
        return state, metadata

    def save_query_embeddings(
        self, path: Path, query_embeddings: dict[str, np.ndarray]
    ) -> None:
        """
        Save query embeddings to cache.

        Args:
            path: Cache directory path
            query_embeddings: Dictionary mapping query_id to embedding array
        """
        path.mkdir(parents=True, exist_ok=True)

        # Save query embeddings as pickle
        queries_path = path / "queries_embeddings.pkl"
        with open(queries_path, "wb") as f:
            pickle.dump(query_embeddings, f)

        # Save query metadata as JSON
        queries_metadata_path = path / "queries_metadata.json"
        metadata = {
            "query_ids": sorted(query_embeddings.keys()),
            "query_count": len(query_embeddings),
        }
        with open(queries_metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved query embeddings to {path}")

    def load_query_embeddings(self, path: Path) -> dict[str, np.ndarray]:
        """
        Load query embeddings from cache.

        Args:
            path: Cache directory path

        Returns:
            Dictionary mapping query_id to embedding array

        Raises:
            FileNotFoundError: If cache file doesn't exist
        """
        queries_path = path / "queries_embeddings.pkl"

        if not queries_path.exists():
            raise FileNotFoundError(f"Query cache not found at {queries_path}")

        with open(queries_path, "rb") as f:
            query_embeddings = pickle.load(f)

        logger.info(f"Loaded query embeddings from {path}")
        return query_embeddings

    def corpus_cache_exists(self, path: Path) -> bool:
        """
        Check if corpus cache exists at the given path.

        Args:
            path: Cache directory path

        Returns:
            True if both state and metadata files exist
        """
        state_path = path / "corpus_embeddings.pkl"
        metadata_path = path / "corpus_metadata.json"
        return state_path.exists() and metadata_path.exists()

    def query_cache_exists(self, path: Path) -> bool:
        """
        Check if query cache exists at the given path.

        Args:
            path: Cache directory path

        Returns:
            True if query embeddings file exists
        """
        queries_path = path / "queries_embeddings.pkl"
        return queries_path.exists()

    @staticmethod
    def _convert_to_json_serializable(obj: Any) -> Any:
        """
        Convert numpy types and other non-JSON-serializable types to JSON-compatible types.

        Args:
            obj: Object to convert

        Returns:
            JSON-serializable version of the object
        """
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {
                k: EmbeddingCache._convert_to_json_serializable(v)
                for k, v in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return [EmbeddingCache._convert_to_json_serializable(item) for item in obj]
        return obj
