import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import correlation


def cosine_similarity(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Computes the cosine similarity cos_sim(a[i], b[j]) for all i and j.
    :return: Matrix with res[i][j] = cos_sim(a[i], b[j])
    """
    # Track original shapes to handle 1D inputs
    a_was_1d = len(a.shape) == 1
    b_was_1d = len(b.shape) == 1

    # Ensure 2D arrays
    if a_was_1d:
        a = a[np.newaxis, :]
    if b_was_1d:
        b = b[np.newaxis, :]

    # Optimized normalization: use direct computation for better cache locality
    # Instead of np.linalg.norm(), compute sqrt(sum(squares)) directly
    # This avoids function call overhead and can be faster for large arrays
    a_norms = np.sqrt(np.sum(a**2, axis=1, keepdims=True))
    b_norms = np.sqrt(np.sum(b**2, axis=1, keepdims=True))

    # Avoid division by zero
    EPSILON = 1e-10
    a_norm = a / (a_norms + EPSILON)
    b_norm = b / (b_norms + EPSILON)

    # Compute cosine similarity matrix
    result = np.dot(a_norm, b_norm.T)

    # Squeeze dimensions if original inputs were 1D
    if a_was_1d and b_was_1d:
        return result.squeeze()
    elif a_was_1d or b_was_1d:
        return result.squeeze(axis=0 if a_was_1d else 1)
    return result


def abs_pearson_correlation(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Computes the absolute Pearson correlation correlation(a[i], b[j]) for all i and j.
    :return: Matrix with res[i][j] = correlation(a[i], b[j])
    """
    dist = correlation(a, b)
    return np.abs(1 - dist)
