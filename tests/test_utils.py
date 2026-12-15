"""Tests for mlkit.utils, checked against seeding Python, NumPy and PyTorch directly."""

import random

import numpy as np
import pytest
import torch

from mlkit.utils import set_seed

DAY2 = pytest.mark.skip(reason="Day 2: delete the @DAY2 lines when done")


def draw():
    """One number from each library, in a fixed order."""
    return random.random(), float(np.random.rand()), float(torch.rand(1))


@DAY2
def test_same_seed_same_numbers():
    set_seed(0)
    first = draw()
    set_seed(0)
    assert draw() == first


@DAY2
def test_different_seeds_differ():
    set_seed(0)
    a = draw()
    set_seed(1)
    b = draw()
    assert all(x != y for x, y in zip(a, b))


@DAY2
def test_matches_library_seeding():
    set_seed(123)
    assert random.random() == random.Random(123).random()
    np.testing.assert_array_equal(np.random.rand(3), np.random.RandomState(123).rand(3))
    expected = torch.rand(3, generator=torch.Generator().manual_seed(123))
    assert torch.equal(torch.rand(3), expected)


@DAY2
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_seeds_cuda():
    set_seed(7)
    got = torch.rand(3, device="cuda")
    torch.cuda.manual_seed(7)
    assert torch.equal(got, torch.rand(3, device="cuda"))
