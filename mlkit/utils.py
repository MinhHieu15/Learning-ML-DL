"""Small helpers used everywhere: seeds, timing, devices."""


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy's global generator and torch (CPU and all GPUs).

    After `set_seed(s)`, the next draws from `random.random()`, `np.random.rand()`
    and `torch.rand()` (also on "cuda") are the same on every run.

    Args:
        seed: a non-negative integer, for example 0 or 42.
    """
    raise NotImplementedError
