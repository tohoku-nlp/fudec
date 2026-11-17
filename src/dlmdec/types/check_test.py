import pytest

from .check import check_positive


def test_check_positive() -> None:
    check_positive(1)


@pytest.mark.parametrize("x", [0, -1])
def test_check_positive_invalid(x: int) -> None:
    with pytest.raises(ValueError):
        check_positive(x)
