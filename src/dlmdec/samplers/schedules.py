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
