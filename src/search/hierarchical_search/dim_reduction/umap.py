import logging
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDimensionalityReducer

logger = logging.getLogger(__name__)


class UMAPReducer(IDimensionalityReducer):
    """
    Uniform Manifold Approximation and Projection (UMAP).
    Requires 'umap-learn' package.

    Performance optimizations:
    - low_memory=False: Trades memory for speed (recommended with RAM)
    - init='spectral': Faster initialization than 'random' (UMAP default)
    """

    def __init__(
        self,
        n_components: int = 15,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "cosine",
        random_state: int = 42,
        n_jobs: int = -1,
        low_memory: bool = False,
        n_epochs: int | None = None,
        init: str = "spectral",
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.low_memory = low_memory
        self.n_epochs = n_epochs
        self.init = init

        self._umap: Optional[Any] = None

    @implements
    def fit_transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        try:
            import umap
        except ImportError:
            raise ImportError(
                "umap-learn is not installed. "
                "Please install it with `pip install umap-learn`."
            )

        # Build UMAP parameters with performance optimizations
        umap_params = {
            "n_components": self.n_components,
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
            "metric": self.metric,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "low_memory": self.low_memory,
            "init": self.init,
        }

        # Add n_epochs if explicitly specified (otherwise use UMAP's default)
        if self.n_epochs is not None:
            umap_params["n_epochs"] = self.n_epochs

        logger.debug(f"Initializing UMAP with parameters: {umap_params}")

        self._umap = umap.UMAP(**umap_params)
        return self._umap.fit_transform(X)

    @implements
    def clear_model(self) -> None:
        """
        Clear the fitted UMAP model to free memory.

        This is useful when running hyperparameter search where many
        UMAP instances are created and memory needs to be freed.
        """
        self._umap = None
