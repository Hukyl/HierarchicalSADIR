import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class PowerNormalization(IDecorrelateFromCentroid):
    """
    Apply power normalization to residual vectors.

    Reduces impact of dominant features. Common alpha values: 0.2-0.5
    """

    def __init__(self, alpha: float = 0.5):
        """
        Initialize power normalization.

        Args:
            alpha: Power normalization exponent (typically 0.2-0.5)
        """
        self.alpha = alpha

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply power normalization transformation."""
        # Compute residuals
        residuals = centroid - vectors

        # Optimized: Pre-compute abs(residuals) to avoid repeated computation
        abs_residuals = np.abs(residuals)
        # Apply power transformation: sign(x) * |x|^alpha
        return np.sign(residuals) * np.power(abs_residuals, self.alpha)

    def __repr__(self) -> str:
        return f"PowerNormalization(alpha={self.alpha})"
