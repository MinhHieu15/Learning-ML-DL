"""Feature preprocessing: scaling the columns of a data matrix."""

import numpy as np


def standardize(X: np.ndarray) -> np.ndarray:
    """Scale every column of X to mean 0 and standard deviation 1.

    Each column j becomes (X[:, j] - mean_j) / std_j. Use the population std
    (ddof=0), like sklearn's StandardScaler. A constant column (std 0) becomes
    all zeros, not nan. X itself is not changed.

    Args:
        X: array of shape (n_samples, n_features), ints or floats.

    Returns:
        A new float array with the same shape as X.
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)  # constant column: (x - mean) is 0, so it stays 0
    return (X - mean) / std
