import math

import pytest
import torch

from .schedules import Cosine, Linear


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


class TestCosine:
    @pytest.mark.parametrize(
        ("step", "expected"),
        [(0, -math.inf), (1, -math.log(3)), (3, math.inf)],
    )
    def test_log_snr(self, step: int, expected: float) -> None:
        assert Cosine().log_snr(step, 3) == pytest.approx(expected)

    def test_log_snr_sumi(self) -> None:
        num_steps = 128
        schedule = Cosine(time_eps=1e-3, min_log_snr=-9.0, max_log_snr=9.0)

        t = torch.linspace(0.999, 0.001, num_steps + 1, dtype=torch.float64)
        alpha = (0.5 + 0.5 * torch.cos(math.pi * t)).clamp(1e-6, 1.0 - 1e-6)
        expected = (alpha.log() - torch.log1p(-alpha)).clamp(-9.0, 9.0)

        actual = torch.tensor(
            [schedule.log_snr(step, num_steps) for step in range(num_steps + 1)],
            dtype=torch.float64,
        )
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        ("time_eps", "min_log_snr", "max_log_snr"),
        [(0.5, -9.0, 9.0), (0.0, 9.0, -9.0)],
    )
    def test_post_init(
        self, time_eps: float, min_log_snr: float, max_log_snr: float
    ) -> None:
        with pytest.raises(ValueError):
            Cosine(time_eps, min_log_snr, max_log_snr)
