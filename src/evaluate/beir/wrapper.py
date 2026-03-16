import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple
from typing import cast as typecast

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval
from langchain_core.documents import Document

from ...logutils import log_timing
from ...vector_stores.base import IVectorStore
from ...vector_stores.flat.base import FlatVectorStore
from ...vector_stores.max_p.base import MaxPVectorStore
from .caching.embeddings import cache_query_embeddings
from .caching.model_id import EmbeddingModelIdentifier
from .caching.protocol import IEmbeddingCache

logger = logging.getLogger(__name__)


# TODO: cache saving is AI slop; if you need to modify the behaviour, make sure to refactor
class VectorStoreBEIREvaluator:
    def __init__(
        self,
        vector_store: IVectorStore,
        corpus: dict[str, dict[str, str]],  # {doc_id: {"title": ..., "text": ...}}
        queries: dict[str, str],  # {query_id: query_text}
        qrels: dict[str, dict[str, int]],  # {query_id: {doc_id: relevance_score}}
        cache: IEmbeddingCache | None = None,
        dataset_name: str | None = None,
        export_on_compute: bool = False,
    ):
        self.vector_store = vector_store
        self._was_built = False
        self.corpus = corpus
        self.queries = queries
        self.qrels = qrels
        self.cache = cache
        self.dataset_name = dataset_name
        self.export_on_compute = export_on_compute

        self.queries_ids: List[str] = list(self.queries.keys())
        self._cached_query_embeddings: dict[str, np.ndarray] | None = None

    @property
    def was_built(self) -> bool:
        return self._was_built

    @staticmethod
    def corpus_to_documents(
        corpus: dict[str, dict[str, str]],
    ) -> List[Document]:
        """Convert BEIR corpus format to Langchain Documents.

        Args:
            corpus: Dictionary of {doc_id: {"title": ..., "text": ...}}

        Returns:
            List of Langchain Document objects with id field set
        """
        documents = []
        for doc_id, doc_dict in corpus.items():
            title = doc_dict.get("title", "")
            text = doc_dict.get("text", "")
            # Combine title and text with a newline separator
            combined_text = f"{title}\n{text}".strip() if title else text

            document = Document(
                id=doc_id,
                page_content=combined_text,
                metadata={"title": title, "text": text},
            )
            documents.append(document)

        return documents

    def build_vector_store(self):
        """
        Build the vector store, using cache if available.

        Controller: Coordinates caching operations but delegates to experts:
        - VectorStore for export_state/import_state
        - EmbeddingCache for file I/O
        - EmbeddingModelIdentifier for model ID generation
        """
        # Determine store type
        if isinstance(self.vector_store, FlatVectorStore):
            store_type = "flat"
        elif isinstance(self.vector_store, MaxPVectorStore):
            store_type = "max_p"
        else:
            store_type = "unknown"

        # Try to load from cache if cache is available
        if self.cache is not None and self.dataset_name is not None:
            # Get embedding model ID
            embeddings = getattr(self.vector_store, "embeddings", None)
            if embeddings is not None:
                model_id = EmbeddingModelIdentifier.get_model_id(embeddings)
                cache_path = self.cache.get_cache_path(
                    self.dataset_name, model_id, store_type
                )

                # Try to load from cache
                if self.cache.corpus_cache_exists(cache_path):
                    try:
                        logger.info(
                            f"Loading corpus embeddings from cache: {cache_path}"
                        )
                        state, metadata = self.cache.load_corpus_embeddings(cache_path)

                        # Delegate to VectorStore to import state
                        # Type check ensures we have the right store type
                        if isinstance(
                            self.vector_store, (FlatVectorStore, MaxPVectorStore)
                        ):
                            self.vector_store.import_state(state)
                            self._was_built = True
                        else:
                            raise TypeError(
                                f"Vector store type {type(self.vector_store)} "
                                "does not support import_state"
                            )

                        logger.info("Corpus embeddings loaded from cache successfully")
                        return
                    except Exception as e:
                        logger.warning(
                            f"Failed to load from cache: {e}. "
                            "Falling back to computation."
                        )

        # Cache miss or cache disabled - compute embeddings
        # Convert BEIR corpus format to Langchain Documents
        documents = self.corpus_to_documents(self.corpus)

        with log_timing(
            "Building vector store...",
            "Vector store built in {:.2f} seconds",
            logger=logger,
        ):
            self.vector_store.add_documents(documents)
        self._was_built = True

        # Export to cache if requested
        if (
            self.export_on_compute
            and self.cache is not None
            and self.dataset_name is not None
            and store_type != "unknown"
        ):
            embeddings = getattr(self.vector_store, "embeddings", None)
            if embeddings is not None:
                try:
                    model_id = EmbeddingModelIdentifier.get_model_id(embeddings)
                    cache_path = self.cache.get_cache_path(
                        self.dataset_name, model_id, store_type
                    )

                    # Delegate to VectorStore to export state
                    # Type check ensures we have the right store type
                    if isinstance(
                        self.vector_store, (FlatVectorStore, MaxPVectorStore)
                    ):
                        state = self.vector_store.export_state()
                    else:
                        logger.warning(
                            f"Vector store type {type(self.vector_store)} "
                            "does not support export_state, skipping cache export"
                        )
                        return

                    # Create metadata
                    if isinstance(self.vector_store, FlatVectorStore):
                        embedding_dim = (
                            state["embeddings"][0].shape[0]
                            if state["embeddings"]
                            else 0
                        )
                        metadata = {
                            "embedding_dim": embedding_dim,
                            "document_count": len(state["ids"]),
                            "store_type": "flat",
                        }
                    elif isinstance(self.vector_store, MaxPVectorStore):
                        embedding_dim = (
                            state["chunk_embeddings"][0].shape[0]
                            if state["chunk_embeddings"]
                            else 0
                        )
                        metadata = {
                            "embedding_dim": embedding_dim,
                            "chunk_count": len(state["chunk_ids"]),
                            "document_count": len(state["documents"]),
                            "store_type": "max_p",
                        }
                    else:
                        metadata = {"store_type": store_type}

                    # Delegate to EmbeddingCache to save
                    self.cache.save_corpus_embeddings(cache_path, state, metadata)
                    logger.info(f"Exported corpus embeddings to cache: {cache_path}")
                except Exception as e:
                    logger.warning(f"Failed to export to cache: {e}")

    def _retrieve_single_query(
        self, query_id: str, top_k: int, kwargs: dict[str, Any]
    ) -> tuple[str, dict[str, float]]:
        query_text = self.queries[query_id]
        cached_embedding = (
            self._cached_query_embeddings.get(query_id)
            if self._cached_query_embeddings is not None
            else None
        )
        search_results = self.vector_store.similarity_search(
            query=query_text,
            k=top_k,
            extra_search_kwargs=kwargs,
            query_embedding=cached_embedding,
        )
        scores: dict[str, float] = {}
        for doc, score in search_results:
            if doc.id is not None:
                scores[doc.id] = score
        return query_id, scores

    def retrieve(
        self, top_k: int = 10, max_workers: int = 1, **kwargs: Any
    ) -> Dict[str, Dict[str, float]]:
        if not self._was_built:
            raise ValueError("Vector store must be built before evaluating.")

        # Load query embeddings from cache if available
        self._load_query_embeddings_if_needed()

        results: dict[str, dict[str, float]] = defaultdict(dict)

        with log_timing(
            "Retrieving results...",
            "Results retrieved in {:.2f} seconds",
            logger=logger,
        ):
            if max_workers > 1:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(
                            self._retrieve_single_query, query_id, top_k, kwargs
                        )
                        for query_id in self.queries_ids
                    ]
                    for future in futures:
                        query_id, scores = future.result()
                        results[query_id] = scores
            else:
                for query_id in self.queries_ids:
                    _, scores = self._retrieve_single_query(query_id, top_k, kwargs)
                    results[query_id] = scores

        return results

    def _load_query_embeddings_if_needed(self) -> None:
        """Load query embeddings from cache if available."""
        if self._cached_query_embeddings is not None:
            return  # Already loaded

        if self.cache is None or self.dataset_name is None:
            return

        # Determine store type
        if isinstance(self.vector_store, FlatVectorStore):
            store_type = "flat"
        elif isinstance(self.vector_store, MaxPVectorStore):
            store_type = "max_p"
        else:
            return

        # Get embedding model ID
        embeddings = getattr(self.vector_store, "embeddings", None)
        if embeddings is None:
            return

        model_id = EmbeddingModelIdentifier.get_model_id(embeddings)
        cache_path = self.cache.get_cache_path(self.dataset_name, model_id, store_type)

        # Try to load query embeddings from cache
        if self.cache.query_cache_exists(cache_path):
            try:
                logger.info(f"Loading query embeddings from cache: {cache_path}")
                self._cached_query_embeddings = self.cache.load_query_embeddings(
                    cache_path
                )
                logger.info("Query embeddings loaded from cache successfully")
            except Exception as e:
                logger.warning(
                    f"Failed to load query embeddings from cache: {e}. "
                    "Will compute on the fly."
                )

        # If cache doesn't exist and export is enabled, compute and save
        if (
            self._cached_query_embeddings is None
            and self.export_on_compute
            and self.cache is not None
        ):
            try:
                logger.info("Computing query embeddings for caching...")
                # Delegate to Embeddings (Information Expert)
                self._cached_query_embeddings = cache_query_embeddings(
                    embeddings, self.queries
                )
                # Delegate to EmbeddingCache to save
                self.cache.save_query_embeddings(
                    cache_path, self._cached_query_embeddings
                )
                logger.info(f"Exported query embeddings to cache: {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to export query embeddings to cache: {e}")

    def _make_evaluator(self, k_values: List[int] | None = None) -> EvaluateRetrieval:
        kwargs: dict[str, Any] = {}
        if k_values is not None:
            kwargs["k_values"] = k_values
        retriever = EvaluateRetrieval(**kwargs)
        return retriever

    def evaluate(
        self, results: dict[str, dict[str, float]], k_values: List[int] | None = None
    ) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """
        Returns:
            Tuple of (ndcg, map, recall, precision, mrr)
        """
        retriever = self._make_evaluator(k_values)

        ndcg, _map, recall, precision = retriever.evaluate(
            self.qrels, results, retriever.k_values
        )
        mrr = typecast(
            dict[str, float],
            retriever.evaluate_custom(
                self.qrels, results, retriever.k_values, metric="mrr"
            ),
        )

        return ndcg, _map, recall, precision, mrr

    def retrieve_and_evaluate(
        self, k_values: List[int] | None = None, **kwargs: Any
    ) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        evaluator = self._make_evaluator(k_values)

        results = self.retrieve(evaluator.top_k, **kwargs)
        return self.evaluate(results, evaluator.k_values)
