from typing import Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from sklearn.decomposition import PCA

from .base import IDimensionalityReducer


class PCAReducer(IDimensionalityReducer):
    """
    Principal Component Analysis (PCA) dimensionality reduction.
    """

    def __init__(self, n_components: int = 128, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self._pca: Optional[PCA] = None

    @implements
    def fit_transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # If n_components > min(n_samples, n_features), PCA will fail or cap it.
        # We handle this by capping n_components.
        n_samples, n_features = X.shape
        n_components = min(self.n_components, n_samples, n_features)

        self._pca = PCA(n_components=n_components, random_state=self.random_state)
        return self._pca.fit_transform(X)

    @implements
    def clear_model(self) -> None:
        """
        Clear the fitted PCA model to free memory.

        This is useful when running hyperparameter search where many
        PCA instances are created and memory needs to be freed.
        """
        self._pca = None
