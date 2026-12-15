"""Tests for mlkit.preprocessing, checked against scikit-learn's StandardScaler."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from mlkit.preprocessing import standardize

DAY3 = pytest.mark.skip(reason="Day 3: delete the @DAY3 lines when done")


@DAY3
def test_matches_standard_scaler():
    X = np.random.default_rng(0).normal(5, 2, size=(200, 4))
    np.testing.assert_allclose(standardize(X), StandardScaler().fit_transform(X))


@DAY3
def test_mean_zero_std_one():
    X = np.random.default_rng(1).uniform(-10, 10, size=(50, 3))
    Z = standardize(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1)


@DAY3
def test_constant_column_becomes_zero():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    Z = standardize(X)
    assert not np.isnan(Z).any()
    np.testing.assert_allclose(Z, StandardScaler().fit_transform(X))


@DAY3
def test_int_input_and_no_side_effects():
    X = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
    before = X.copy()
    Z = standardize(X)
    np.testing.assert_array_equal(X, before)
    np.testing.assert_allclose(Z, StandardScaler().fit_transform(X.astype(float)))
