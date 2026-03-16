import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from .chunking import DocumentByTokenChunker

logger = logging.getLogger(__name__)


class MaxPVectorStore(IVectorStore):
    """
    A vector store that combines document chunking, embedding, and hierarchical
    vector search.

    This class orchestrates the process of:
    1. Chunking documents to avoid token limits
    2. Embedding document chunks and queries
    3. Performing hierarchical vector search
    4. Mapping child chunk IDs back to parent document IDs
    """

    def __init__(
        self,
        embeddings: Embeddings,
        chunker: DocumentByTokenChunker,
        vector_search: IVectorSearch,
        *,
        embeddings_batch_size: int = 100,
        search_retry_attempts: int = 5,
        chunk_max_workers: int | None = None,
    ):
        """
        Initialize the HierarchicalVectorStore.

        Args:
            embeddings: Langchain embeddings model for encoding documents/queries
            chunker: Token-based chunker for splitting documents
            vector_search: Hierarchical vector search instance for indexing/searching
            embeddings_batch_size: Batch size for embedding documents
            chunk_max_workers: Max threads for parallel chunking. None means
                sequential chunking.
        """
        self.embeddings = embeddings
        self.chunker = chunker
        self.vector_search = vector_search
        self.embeddings_batch_size = embeddings_batch_size
        self.search_retry_attempts = search_retry_attempts
        self.chunk_max_workers = chunk_max_workers

        # Storage for accumulated embeddings and IDs
        # Store as list of arrays, will stack when indexing
        self._chunk_embeddings_list: List[npt.NDArray[np.float64]] = []
        self._chunk_ids: List[str] = []

        # Mapping from child chunk ID to parent document ID
        self._chunk_to_parent: dict[str, str] = {}

        # Mapping from parent document ID to list of child chunk IDs
        self._parent_to_chunks: dict[str, List[str]] = defaultdict(list)

        # Store original Document objects by parent ID
        self._parent_documents: dict[str, Document] = {}

    def _make_chunk_id(self, parent_id: str, chunk_idx: int) -> str:
        return f"{parent_id}__chunk_{chunk_idx}"

    @implements
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.

        This method:
        1. Chunks each document using the token-based chunker
        2. Creates unique IDs for each chunk
        3. Maps child chunk IDs to parent document IDs
        4. Embeds all chunks
        5. Rebuilds the vector search index with all accumulated chunks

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
        new_chunk_ids: List[str] = []
        new_chunk_texts: List[str] = []

        with log_timing(
            "Chunking documents...",
            "Documents chunked in {:.2f} seconds",
            logger=logger,
        ):
            texts = []
            parent_ids: List[str] = []
            for doc in documents:
                parent_id = doc.id
                if parent_id is None:
                    raise ValueError("Document id cannot be None")
                self._parent_documents[parent_id] = doc
                texts.append(doc.page_content)
                parent_ids.append(parent_id)

            # Chunk all documents (parallel or sequential)
            if self.chunk_max_workers is not None and self.chunk_max_workers > 1:
                with ThreadPoolExecutor(
                    max_workers=self.chunk_max_workers
                ) as executor:
                    all_chunks = list(executor.map(self.chunker.chunk, texts))
            else:
                all_chunks = [self.chunker.chunk(text) for text in texts]

            # Build mappings from chunking results
            for parent_id, chunks in zip(parent_ids, all_chunks):
                for chunk_idx, chunk_text in enumerate(chunks):
                    child_chunk_id = self._make_chunk_id(parent_id, chunk_idx)

                    new_chunk_ids.append(child_chunk_id)
                    new_chunk_texts.append(chunk_text)

                    self._chunk_to_parent[child_chunk_id] = parent_id
                    self._parent_to_chunks[parent_id].append(child_chunk_id)

        # Embed all new chunks
        if not new_chunk_texts:
            return

        chunk_embeddings_list = []
        for chunk_texts in batched(new_chunk_texts, self.embeddings_batch_size):
            chunk_embeddings = self.embeddings.embed_documents(list(chunk_texts))
            chunk_embeddings_list.extend(chunk_embeddings)

        chunk_embeddings_array = np.array(chunk_embeddings_list, dtype=np.float64)

        # Accumulate embeddings and IDs
        # Store each embedding as a separate array in the list
        for emb in chunk_embeddings_array:
            self._chunk_embeddings_list.append(emb)
        self._chunk_ids.extend(new_chunk_ids)

        self.rebuild_index()

    @implements
    def rebuild_index(self) -> None:
        self.vector_search.clear()
        # Optimized: Pre-allocate array instead of vstack for better performance
        if not self._chunk_embeddings_list:
            return

        # Pre-allocate array with known shape (faster than vstack)
        n_chunks = len(self._chunk_embeddings_list)
        embedding_dim = self._chunk_embeddings_list[0].shape[0]
        all_embeddings = np.empty((n_chunks, embedding_dim), dtype=np.float64)

        # Fill pre-allocated array (faster than vstack)
        for i, emb in enumerate(self._chunk_embeddings_list):
            all_embeddings[i] = emb

        self.vector_search.index(all_embeddings, self._chunk_ids)

    def _search_with_adaptive_k(
        self,
        query_embedding_array: npt.NDArray[np.float64],
        k: int,
        extra_search_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Tuple[str, float]]:
        # Calculate the ratio of children chunks to parent chunks
        num_children_chunks = len(self._chunk_ids)
        num_parent_chunks = len(self._parent_to_chunks)

        if num_parent_chunks == 0:
            return {}

        chunks_per_parent_ratio = num_children_chunks / num_parent_chunks

        initial_multiplier = max(2.0, chunks_per_parent_ratio)
        search_k = max(k, int(k * initial_multiplier))

        max_search_k = num_children_chunks  # Can't search more than total chunks

        # Map child chunk IDs to parent document IDs
        # Group by parent ID and keep only the highest scoring chunk per parent
        parent_scores: dict[
            str, Tuple[str, float]
        ] = {}  # parent_id -> (chunk_id, score)

        for attempt in range(self.search_retry_attempts):
            # Search for chunks
            chunk_results = self.vector_search.search(
                query_embedding_array, top_k=search_k, **(extra_search_kwargs or {})
            )

            for chunk_id, score in chunk_results:
                parent_id = self._chunk_to_parent.get(chunk_id)
                if parent_id is None:
                    # This shouldn't happen, but handle gracefully
                    continue

                # If we haven't seen this parent, or this chunk has a higher score
                if (
                    parent_id not in parent_scores
                    or score > parent_scores[parent_id][1]
                ):
                    parent_scores[parent_id] = (chunk_id, score)

            # If we got enough unique parents, return
            if len(parent_scores) >= k:
                return parent_scores

            # If we've reached the maximum search_k, return what we have
            if search_k >= max_search_k:
                logger.warning(
                    f"Could only find {len(parent_scores)} unique parents "
                    f"out of {k} requested (searched {search_k} chunks)"
                )
                return parent_scores

            search_k = min(search_k * 2, max_search_k)
            logger.debug(
                f"Attempt {attempt + 1}: Found {len(parent_scores)} unique parents, "
                f"increasing search_k to {search_k}"
            )

        logger.warning(
            f"Reached max attempts ({self.search_retry_attempts}), found "
            f"{len(parent_scores)} unique parents out of {k} requested"
        )
        return parent_scores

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
        1. Chunks the query (raises error if >1 chunk) — skipped when
           query_embedding is provided
        2. Embeds the query — skipped when query_embedding is provided
        3. Searches for top-k chunks
        4. Maps child chunk IDs back to parent document IDs
        5. If multiple chunks from the same parent are selected, keeps only
           the one with the highest similarity score

        Args:
            query: Query text to search for
            k: Number of results to return
            extra_search_kwargs: Additional keyword arguments to pass to vector search
            query_embedding: Pre-computed query embedding. When provided, skips
                chunking validation and embedding.

        Returns:
            List of tuples (Document, score) sorted by score (descending)
            Each Document represents the parent document (not the chunk)

        Raises:
            ValueError: If query produces more than 1 chunk
            RuntimeError: If no documents have been added yet
        """
        if not self._chunk_ids:
            raise RuntimeError("No documents have been added to the vector store yet")

        if query_embedding is not None:
            query_embedding_array = query_embedding
        else:
            # Chunk the query
            query_chunks = self.chunker.chunk(query)

            if len(query_chunks) > 1:
                raise ValueError(
                    f"Query produced {len(query_chunks)} chunks, but only 1 "
                    f"chunk is allowed. Please shorten your query or increase "
                    f"max_tokens_per_chunk."
                )

            if len(query_chunks) == 0:
                raise ValueError(
                    "Query produced no chunks (empty query after processing)"
                )

            # Embed the query
            raw_embedding = self.embeddings.embed_query(query)
            query_embedding_array = np.array(raw_embedding, dtype=np.float64)

        # Search for top-k chunks with adaptive search_k and retry logic
        parent_scores = self._search_with_adaptive_k(
            query_embedding_array, k, extra_search_kwargs
        )

        # Sort by score (descending) and take top k
        sorted_parents = sorted(
            parent_scores.items(), key=lambda x: x[1][1], reverse=True
        )[:k]

        # Convert to Document objects using stored originals
        results: List[Tuple[Document, float]] = []
        for parent_id, (chunk_id, score) in sorted_parents:
            # Retrieve the original document
            doc = self._parent_documents.get(parent_id)
            if doc is None:
                # Fallback: create a minimal Document if not found
                doc = Document(id=parent_id, page_content="")
            results.append((doc, score))

        return results

    def export_state(self) -> dict[str, Any]:
        """
        Export the vector store's internal state for caching.

        Information Expert: This class owns the embeddings and state,
        so it's responsible for exporting them.

        Returns:
            Dictionary containing chunk embeddings, IDs, mappings, and documents
        """
        if not self._chunk_embeddings_list:
            raise RuntimeError("Cannot export state: no documents have been added")

        # Convert defaultdict to regular dict for serialization
        parent_to_chunks = dict(self._parent_to_chunks)

        return {
            "chunk_embeddings": [emb.copy() for emb in self._chunk_embeddings_list],
            "chunk_ids": self._chunk_ids.copy(),
            "chunk_to_parent": self._chunk_to_parent.copy(),
            "parent_to_chunks": parent_to_chunks,
            "documents": self._parent_documents.copy(),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """
        Import the vector store's internal state from cache.

        Information Expert: This class owns the embeddings and state,
        so it's responsible for importing them.

        Args:
            state: Dictionary containing chunk embeddings, IDs, mappings, and documents
                (from export_state())

        Raises:
            ValueError: If state structure is invalid
        """
        required_keys = {
            "chunk_embeddings",
            "chunk_ids",
            "chunk_to_parent",
            "parent_to_chunks",
            "documents",
        }
        if not required_keys.issubset(state.keys()):
            missing = required_keys - set(state.keys())
            raise ValueError(f"Invalid state: missing keys {missing}")

        # Restore state
        self._chunk_embeddings_list = [
            np.array(emb, dtype=np.float64) for emb in state["chunk_embeddings"]
        ]
        self._chunk_ids = state["chunk_ids"].copy()
        self._chunk_to_parent = state["chunk_to_parent"].copy()
        # Convert back to defaultdict
        self._parent_to_chunks = defaultdict(list, state["parent_to_chunks"])
        self._parent_documents = state["documents"].copy()

        # Rebuild index
        self.rebuild_index()
