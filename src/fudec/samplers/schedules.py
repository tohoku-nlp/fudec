import abc
import math
from dataclasses import dataclass
from typing import override


class Schedule(metaclass=abc.ABCMeta):
    """Maps denoising steps to noise levels."""

    @abc.abstractmethod
    def log_snr(self, step: int, num_steps: int) -> float:
        """Returns the log signal-to-noise ratio.

        Args:
            step (int): Denoising step, from `0` to `num_steps` inclusive.
            num_steps (int): Total number of denoising steps.

        Returns:
            float: Log signal-to-noise ratio.
        """


@dataclass
class Linear(Schedule):
    """Schedules a linear increase in the signal fraction."""

    @override
    def log_snr(self, step: int, num_steps: int) -> float:
        """Returns the log signal-to-noise ratio.

        Args:
            step (int): Denoising step, from `0` to `num_steps` inclusive.
            num_steps (int): Total number of denoising steps.

        Returns:
            float: Log signal-to-noise ratio.
        """
        if step == 0:
            return -math.inf
        if step == num_steps:
            return math.inf

        # logit(step / num_steps) = log(step) - log(num_steps - step).
        return math.log(step) - math.log(num_steps - step)


@dataclass
class Cosine(Schedule):
    """Schedules a cosine increase in the signal fraction.

    Attributes:
        time_eps (float): Amount trimmed from each end of the time interval.
        min_log_snr (float): Lower bound on log-SNR.
        max_log_snr (float): Upper bound on log-SNR.
    """

    time_eps: float = 0.0
    min_log_snr: float = -math.inf
    max_log_snr: float = math.inf

    def __post_init__(self) -> None:
        """Checks settings.

        Raises:
            ValueError: If a setting has an invalid value.
        """
        if not 0.0 <= self.time_eps < 0.5:
            raise ValueError("time_eps must be in [0, 0.5).")
        if not self.min_log_snr < self.max_log_snr:
            raise ValueError("min_log_snr must be less than max_log_snr.")

    @override
    def log_snr(self, step: int, num_steps: int) -> float:
        """Returns the log signal-to-noise ratio.

        Args:
            step (int): Denoising step, from `0` to `num_steps` inclusive.
            num_steps (int): Total number of denoising steps.

        Returns:
            float: Log signal-to-noise ratio.
        """
        remaining = (num_steps - step) / num_steps
        t = self.time_eps + (1.0 - 2.0 * self.time_eps) * remaining
        alpha = (1.0 + math.cos(math.pi * t)) / 2.0

        if alpha == 0.0:
            return self.min_log_snr
        if alpha == 1.0:
            return self.max_log_snr

        log_snr = math.log(alpha) - math.log1p(-alpha)
        return min(self.max_log_snr, max(self.min_log_snr, log_snr))
