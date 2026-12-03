import math

import pytest

from .ops import lp, softplus


@pytest.mark.parametrize("x", [-2.0, 0.0, 2.0])
def test_softplus(x: float) -> None:
    assert softplus(x) == pytest.approx(math.log(1.0 + math.exp(x)))


def test_softplus_avoids_overflow() -> None:
    assert softplus(1000.0) == 1000.0


def test_softplus_preserves_small_values() -> None:
    # In this range, log(1 + exp(x)) is exp(x) to float precision.
    assert softplus(-50.0) == pytest.approx(math.exp(-50.0), abs=0.0)


@pytest.mark.parametrize("p", [0.25, 0.5, 1.0])
def test_lp(p: float) -> None:
    assert lp(p) == pytest.approx(math.log(p))


def test_lp_zero() -> None:
    assert lp(0.0) == -math.inf
