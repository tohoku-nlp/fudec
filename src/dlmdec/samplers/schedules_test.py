import math

import pytest

from .schedules import Linear


class TestLinear:
    @pytest.mark.parametrize(
        ("step", "num_steps", "expected"),
        [
            (0, 4, -math.inf),
            (1, 4, -math.log(3)),
            (2, 4, 0.0),
            (3, 4, math.log(3)),
            (4, 4, math.inf),
            (1, 8, -math.log(7)),
        ],
    )
    def test_log_snr(self, step: int, num_steps: int, expected: float) -> None:
        assert Linear().log_snr(step, num_steps) == pytest.approx(expected)
