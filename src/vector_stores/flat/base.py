import logging
from itertools import batched
from typing import Any, List, Tuple

import numpy as np
import numpy.typing as npt
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from nipyco.protocols.decorators import implements

from ...logutils import log_timing
from ...search.protocols import IVectorSearch
from ..base import IVectorStore

logger = logging.getLogger(__name__)


class FlatVectorStore(IVectorStore):
    """
    A simple vector store that embeds documents directly without chunking.

    This class orchestrates the process of:
    1. Embedding documents directly (no chunking)
    2. Embedding queries
    3. Performing vector search
    """

    def __init__(
        self,
        embeddings: Embeddings,
        vector_search: IVectorSearch,
        *,
        embeddings_batch_size: int = 100,
    ):
        """
        Initialize the FlatVectorStore.

        Args:
            embeddings: Langchain embeddings model for encoding documents/queries
            vector_search: Vector search instance for indexing/searching
            embeddings_batch_size: Batch size for embedding documents
        """
        self.embeddings = embeddings
        self.vector_search = vector_search
        self.embeddings_batch_size = embeddings_batch_size

        # Storage for accumulated embeddings and IDs
        self._document_embeddings_list: List[npt.NDArray[np.float64]] = []
        self._document_ids: List[str] = []

        # Store original Document objects by ID
        self._documents: dict[str, Document] = {}

    @implements
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.

        This method:
        1. Validates documents have IDs
        2. Embeds all documents
        3. Rebuilds the vector search index with all accumulated documents

        Args:
            documents: List of Langchain Document objects with id field filled in

        Raises:
            ValueError: If any document is missing an id field
        """
        # Validate documents have IDs
        for doc in documents:
            if not hasattr(doc, "id") or doc.id is None:
                raise ValueError("All documents must have an 'id' field filled in")

        # Process each document
        new_document_ids: List[str] = []
        new_document_texts: List[str] = []

        for doc in documents:
            logger.debug(f"Adding document: {doc.id}")

            document_id = doc.id
            if document_id is None:
                raise ValueError("Document id cannot be None")

            # Store the original document
            self._documents[document_id] = doc

            new_document_ids.append(document_id)
            new_document_texts.append(doc.page_content)

        # Embed all new documents
        if not new_document_texts:
            return

        document_embeddings_list = []
        with log_timing(
            "Embedding documents...",
            "Documents embedded in {:.2f} seconds",
            logger=logger,
        ):
            for doc_texts in batched(new_document_texts, self.embeddings_batch_size):
                doc_embeddings = self.embeddings.embed_documents(list(doc_texts))
                document_embeddings_list.extend(doc_embeddings)

        document_embeddings_array = np.array(document_embeddings_list, dtype=np.float64)

        # Accumulate embeddings and IDs
        for emb in document_embeddings_array:
            self._document_embeddings_list.append(emb)
        self._document_ids.extend(new_document_ids)

        self.rebuild_index()

    @implements
    def rebuild_index(self) -> None:
        """Rebuild the vector search index with all accumulated documents."""
        self.vector_search.clear()
        # Optimized: Pre-allocate array instead of vstack for better performance
        if not self._document_embeddings_list:
            return

        # Pre-allocate array with known shape (faster than vstack)
        n_docs = len(self._document_embeddings_list)
        embedding_dim = self._document_embeddings_list[0].shape[0]
        all_embeddings = np.empty((n_docs, embedding_dim), dtype=np.float64)

        # Fill pre-allocated array (faster than vstack)
        for i, emb in enumerate(self._document_embeddings_list):
            all_embeddings[i] = emb

        self.vector_search.index(all_embeddings, self._document_ids)

    @implements
    def similarity_search(
        self,
        query: str,
        k: int,
        *,
        extra_search_kwargs: dict[str, Any] | None = None,
        query_embedding: npt.NDArray[np.float64] | None = None,
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents using the query text.

        This method:
        1. Embeds the query (unless query_embedding is provided)
        2. Searches for top-k documents

        Args:
            query: Query text to search for
            k: Number of results to return
            extra_search_kwargs: Additional keyword arguments to pass to vector search
            query_embedding: Pre-computed query embedding. When provided, skips
                the embedding step.

        Returns:
            List of tuples (Document, score) sorted by score (descending)

        Raises:
            RuntimeError: If no documents have been added yet
        """
        if not self._document_ids:
            raise RuntimeError("No documents have been added to the vector store yet")

        if query_embedding is not None:
            query_embedding_array = query_embedding
        else:
            # Embed the query
            raw_embedding = self.embeddings.embed_query(query)
            query_embedding_array = np.array(raw_embedding, dtype=np.float64)

        # Search for top-k documents
        search_results = self.vector_search.search(
            query_embedding_array, top_k=k, **(extra_search_kwargs or {})
        )

        # Convert to Document objects using stored originals
        results: List[Tuple[Document, float]] = []
        for document_id, score in search_results:
            # Retrieve the original document
            doc = self._documents.get(document_id)
            if doc is None:
                # Fallback: create a minimal Document if not found
                doc = Document(id=document_id, page_content="")
            results.append((doc, score))

        return results

    def export_state(self) -> dict[str, Any]:
        """
        Export the vector store's internal state for caching.

        Information Expert: This class owns the embeddings and state,
        so it's responsible for exporting them.

        Returns:
            Dictionary containing embeddings, IDs, and documents
        """
        if not self._document_embeddings_list:
            raise RuntimeError("Cannot export state: no documents have been added")

        return {
            "embeddings": [emb.copy() for emb in self._document_embeddings_list],
            "ids": self._document_ids.copy(),
            "documents": self._documents.copy(),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """
        Import the vector store's internal state from cache.

        Information Expert: This class owns the embeddings and state,
        so it's responsible for importing them.

        Args:
            state: Dictionary containing embeddings, IDs, and documents
                (from export_state())

        Raises:
            ValueError: If state structure is invalid
        """
        required_keys = {"embeddings", "ids", "documents"}
        if not required_keys.issubset(state.keys()):
            missing = required_keys - set(state.keys())
            raise ValueError(f"Invalid state: missing keys {missing}")

        # Restore state
        self._document_embeddings_list = [
            np.array(emb, dtype=np.float64) for emb in state["embeddings"]
        ]
        self._document_ids = state["ids"].copy()
        self._documents = state["documents"].copy()

        # Rebuild index
        self.rebuild_index()
