import math


def softplus(x: float) -> float:
    r"""Computes :math:`\log(1 + \exp(x))` without overflow."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def lp(p: float) -> float:
    """Returns the log probability, including negative infinity for zero."""
    return math.log(p) if p > 0.0 else -math.inf
