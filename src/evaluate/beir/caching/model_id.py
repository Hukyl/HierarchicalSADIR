"""Embedding model identification for cache management."""

import hashlib
import json
from typing import Any

from langchain_core.embeddings import Embeddings


class EmbeddingModelIdentifier:
    """
    Generates unique identifiers for embedding models.

    Information Expert: Uses embeddings object's configuration to generate
    a stable, unique identifier for caching purposes.
    """

    @staticmethod
    def get_model_id(embeddings: Embeddings) -> str:
        """
        Generate a unique identifier for an embedding model.

        The identifier is based on:
        - Model class name
        - Model path/name (if available)
        - Encode kwargs (if available)

        Args:
            embeddings: The embeddings object to identify

        Returns:
            A SHA256-based hash string that uniquely identifies the model configuration
        """
        # Collect identifying information
        model_info: dict[str, Any] = {
            "class": embeddings.__class__.__name__,
            "module": embeddings.__class__.__module__,
        }

        # Try to extract model-specific configuration
        # For HuggingFaceEmbeddings
        if hasattr(embeddings, "model_name"):
            model_info["model_name"] = embeddings.model_name  # type: ignore

        # For HuggingFaceEmbeddings - encode_kwargs
        if hasattr(embeddings, "encode_kwargs"):
            # Sort encode_kwargs for consistent hashing
            encode_kwargs = embeddings.encode_kwargs or {}  # type: ignore
            model_info["encode_kwargs"] = dict(sorted(encode_kwargs.items()))

        # For OpenVINO embeddings - model_name_or_path
        if hasattr(embeddings, "model_name_or_path"):
            model_info["model_name_or_path"] = embeddings.model_name_or_path  # type: ignore

        # For OpenVINO embeddings - model_kwargs
        if hasattr(embeddings, "model_kwargs"):
            model_kwargs = embeddings.model_kwargs or {}  # type: ignore
            # Sort for consistent hashing
            model_info["model_kwargs"] = dict(sorted(model_kwargs.items()))

        # Convert to JSON string for hashing
        # Use sort_keys=True for consistent ordering
        model_info_json = json.dumps(model_info, sort_keys=True, default=str)

        # Generate SHA256 hash
        hash_obj = hashlib.sha256(model_info_json.encode("utf-8"))
        return hash_obj.hexdigest()[:16]  # Use first 16 chars for readability
