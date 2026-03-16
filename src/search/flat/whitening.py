import logging
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from ...search.hierarchical_search.decorrelations import PCAWhitening
from ..protocols import IVectorSearch
from .base import SequentialVectorSearch

logger = logging.getLogger(__name__)


class WhiteningSequentialSearch(IVectorSearch):
    """Sequential vector search with global PCA whitening.

    Applies Su et al.'s whitening transform globally (using the corpus mean
    as the single centroid) before delegating to a ``SequentialVectorSearch``.
    This serves as a baseline to isolate the effect of whitening itself from
    the per-cluster hierarchical framework.
    """

    def __init__(self, pca_whitening: PCAWhitening) -> None:
        self._pca_whitening = pca_whitening
        self._inner = SequentialVectorSearch()
        self._global_mean: npt.NDArray[np.float64] | None = None

    @implements
    def index(
        self, corpus_embeddings: npt.NDArray[np.float64], corpus_ids: List[str]
    ) -> None:
        self._global_mean = corpus_embeddings.mean(axis=0)
        assert self._global_mean is not None
        whitened = self._pca_whitening(corpus_embeddings, self._global_mean)
        self._inner.index(whitened, corpus_ids)

    @implements
    def search(
        self, query_embedding: npt.NDArray[np.float64], top_k: int
    ) -> List[Tuple[str, float]]:
        if self._global_mean is None:
            raise ValueError("Vector store must be indexed before searching.")
        whitened_query = self._pca_whitening(
            query_embedding[np.newaxis, :], self._global_mean
        )[0]
        return self._inner.search(whitened_query, top_k)

    @implements
    def clear(self) -> None:
        self._inner.clear()
        self._global_mean = None
