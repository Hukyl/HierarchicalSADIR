"""Protocol for embedding cache operations."""

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class IEmbeddingCache(Protocol):
    """
    Protocol for embedding cache operations.

    Protected Variations: Allows swapping cache implementations
    (file-based, database, etc.) without changing client code.
    """

    def get_cache_path(self, dataset_name: str, model_id: str, store_type: str) -> Path:
        """Get the cache directory path for a given dataset, model, and store type."""
        ...

    def save_corpus_embeddings(
        self, path: Path, state: dict[str, Any], metadata: dict[str, Any]
    ) -> None:
        """Save corpus embeddings state and metadata to cache."""
        ...

    def load_corpus_embeddings(
        self, path: Path
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load corpus embeddings state and metadata from cache."""
        ...

    def save_query_embeddings(
        self, path: Path, query_embeddings: dict[str, np.ndarray]
    ) -> None:
        """Save query embeddings to cache."""
        ...

    def load_query_embeddings(self, path: Path) -> dict[str, np.ndarray]:
        """Load query embeddings from cache."""
        ...

    def corpus_cache_exists(self, path: Path) -> bool:
        """Check if corpus cache exists at the given path."""
        ...

    def query_cache_exists(self, path: Path) -> bool:
        """Check if query cache exists at the given path."""
        ...
