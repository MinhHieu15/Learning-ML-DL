"""Smoke tests: the environment and the package import, so CI is green from Day 1."""

import numpy as np

import mlkit


def test_numpy_works():
    assert np.array([1, 2, 3]).sum() == 6


def test_package_imports():
    assert mlkit.__doc__
