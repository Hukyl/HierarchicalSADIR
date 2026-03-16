from typing import Protocol

import numpy as np
import numpy.typing as npt


class IDimensionalityReducer(Protocol):
    """
    Interface for dimensionality reduction algorithms.
    """

    def fit_transform(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Fit the model and apply the dimensionality reduction.

        Args:
            X: Input data, shape [n_samples, n_features]

        Returns:
            Transformed data, shape [n_samples, n_components]
        """
        ...

    def clear_model(self) -> None:
        """
        Clear the model.
        """
        ...
