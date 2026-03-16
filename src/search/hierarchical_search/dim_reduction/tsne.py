import logging
from typing import Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from sklearn.manifold import TSNE

from .base import IDimensionalityReducer

logger = logging.getLogger(__name__)


class TSNEReducer(IDimensionalityReducer):
    """
    t-Distributed Stochastic Neighbor Embedding (t-SNE).
    """

    def __init__(
        self,
        n_components: int = 3,
        perplexity: float = 30.0,
        n_iter: int = 1000,
        random_state: int = 42,
        n_jobs: int | None = None,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._tsne: Optional[TSNE] = None

    @implements
    def fit_transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        self._tsne = TSNE(
            n_components=self.n_components,
            perplexity=self.perplexity,
            n_iter=self.n_iter,
            random_state=self.random_state,
            init="pca",
            learning_rate="auto",
            n_jobs=self.n_jobs,
        )
        # Sklearn TSNE fit_transform is the main entry point.
        return self._tsne.fit_transform(X)

    @implements
    def clear_model(self) -> None:
        """
        Clear the fitted t-SNE model to free memory.

        This is useful when running hyperparameter search where many
        t-SNE instances are created and memory needs to be freed.
        """
        self._tsne = None
