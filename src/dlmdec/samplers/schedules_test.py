import math

import pytest

from .schedules import Linear


class TestLinear:
    def test_post_init(self) -> None:
        with pytest.raises(ValueError):
            Linear(0)

    @pytest.mark.parametrize(
        ("step", "expected"),
        [
            (0, -math.inf),
            (1, -math.log(3)),
            (2, 0.0),
            (3, math.log(3)),
            (4, math.inf),
        ],
    )
    def test_log_snr(self, step: int, expected: float) -> None:
        assert Linear(4).log_snr(step) == pytest.approx(expected)
