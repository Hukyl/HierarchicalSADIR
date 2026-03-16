import logging
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from ..protocols import IVectorSearch
from ..similarities import cosine_similarity

logger = logging.getLogger(__name__)


class SequentialVectorSearch(IVectorSearch):
    def __init__(self):
        self._embeddings: npt.NDArray[np.float64] | None = None
        self._ids: List[str] | None = None

    @implements
    def index(
        self, corpus_embeddings: npt.NDArray[np.float64], corpus_ids: List[str]
    ) -> None:
        self._embeddings = corpus_embeddings
        self._ids = corpus_ids

    @implements
    def search(
        self, query_embedding: npt.NDArray[np.float64], top_k: int
    ) -> List[Tuple[str, float]]:
        if self._embeddings is None or self._ids is None:
            raise ValueError("Vector store must be indexed before searching.")

        # Compute cosine similarity between query embedding and corpus embeddings
        similarities = cosine_similarity(self._embeddings, query_embedding)
        top_k_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self._ids[i], float(similarities[i])) for i in top_k_indices]

    @implements
    def clear(self) -> None:
        self._embeddings = None
        self._ids = None
