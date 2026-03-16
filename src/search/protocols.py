from typing import List, Protocol, Tuple

import numpy as np
import numpy.typing as npt


class IVectorSearch(Protocol):
    def index(
        self, corpus_embeddings: npt.NDArray[np.float64], corpus_ids: List[str]
    ) -> None: ...
    def search(
        self, query_embedding: npt.NDArray[np.float64], top_k: int
    ) -> List[Tuple[str, float]]: ...
    def clear(self) -> None: ...
