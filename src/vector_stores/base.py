from typing import Any, List, Protocol, Tuple

import numpy as np
import numpy.typing as npt
from langchain_core.documents import Document


class IVectorStore(Protocol):
    def add_documents(self, documents: List[Document]) -> None: ...

    def similarity_search(
        self,
        query: str,
        k: int,
        *,
        extra_search_kwargs: dict[str, Any] | None = None,
        query_embedding: npt.NDArray[np.float64] | None = None,
    ) -> List[Tuple[Document, float]]: ...

    def rebuild_index(self) -> None: ...
