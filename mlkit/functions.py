"""Functions used by classifiers and neural networks: one-hot labels and softmax."""

import numpy as np


def one_hot(y: np.ndarray, k: int) -> np.ndarray:
    """Turn integer class labels into one-hot rows.

    Row i is all zeros except a 1 in column y[i]. Labels must be in 0..k-1.
    A class that never appears in y still gets its own column (all zeros).

    Args:
        y: array of shape (n,) with integer labels.
        k: number of classes.

    Returns:
        A float array of shape (n, k).
    """
    y = np.asarray(y)
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along one axis.

    softmax(z)_i = exp(z_i) / sum_j exp(z_j). Subtract the max along `axis`
    first, so exp never overflows: the result does not change, and inputs
    like [1000, 1001, 1002] give no inf or nan. z itself is not changed.

    Args:
        z: array of scores (logits), any shape, ints or floats.
        axis: the axis that should sum to 1. The default -1 means "each row"
            for a 2-D batch of shape (n_samples, n_classes).

    Returns:
        A float array with the same shape as z. Values are in [0, 1] and
        sum to 1 along `axis`.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
