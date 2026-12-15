"""Tests for mlkit.functions, checked against scikit-learn, PyTorch and SciPy."""

import numpy as np
import pytest
import scipy.special
import torch
from sklearn.preprocessing import OneHotEncoder

from mlkit.functions import one_hot, softmax

DAY4 = pytest.mark.skip(reason="Day 4: delete the @DAY4 lines when done")


@DAY4
def test_one_hot_matches_sklearn():
    y = np.random.default_rng(0).integers(0, 5, size=100)
    expected = OneHotEncoder(categories=[range(5)], sparse_output=False).fit_transform(y.reshape(-1, 1))
    np.testing.assert_array_equal(one_hot(y, 5), expected)


@DAY4
def test_one_hot_matches_torch():
    y = np.array([0, 2, 1, 2])
    expected = torch.nn.functional.one_hot(torch.tensor(y), num_classes=3).numpy()
    Y = one_hot(y, 3)
    assert Y.dtype == float
    np.testing.assert_array_equal(Y, expected)


@DAY4
def test_one_hot_unused_class_gets_zero_column():
    Y = one_hot(np.array([0, 1, 1]), 4)
    assert Y.shape == (3, 4)
    np.testing.assert_array_equal(Y.sum(axis=0), [1, 2, 0, 0])


@DAY4
def test_softmax_matches_scipy_1d():
    z = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(softmax(z), scipy.special.softmax(z))


@DAY4
def test_softmax_matches_torch_on_rows():
    Z = np.random.default_rng(1).normal(0, 3, size=(8, 5))
    expected = torch.softmax(torch.tensor(Z), dim=1).numpy()
    S = softmax(Z)
    np.testing.assert_allclose(S, expected)
    np.testing.assert_allclose(S.sum(axis=1), 1)


@DAY4
def test_softmax_axis_0():
    Z = np.random.default_rng(2).normal(size=(4, 3))
    np.testing.assert_allclose(softmax(Z, axis=0), scipy.special.softmax(Z, axis=0))


@DAY4
def test_softmax_large_inputs_are_stable():
    Z = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -1001.0, -1002.0], [800.0, 0.0, -800.0]])
    S = softmax(Z)
    assert np.isfinite(S).all()
    np.testing.assert_allclose(S, scipy.special.softmax(Z, axis=1))
    np.testing.assert_allclose(S[0], softmax(np.array([1.0, 2.0, 3.0])))


@DAY4
def test_softmax_int_input_and_no_side_effects():
    z = np.array([[1, 2, 3], [0, 0, 0]])
    before = z.copy()
    S = softmax(z)
    np.testing.assert_array_equal(z, before)
    np.testing.assert_allclose(S, scipy.special.softmax(z.astype(float), axis=1))
