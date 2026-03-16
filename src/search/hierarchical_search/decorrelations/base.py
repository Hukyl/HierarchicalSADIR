from typing import Protocol

import numpy as np
import numpy.typing as npt


class IDecorrelateFromCentroid(Protocol):
    def __call__(
        self, vectors: npt.NDArray[np.float64], centroid: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]: ...
