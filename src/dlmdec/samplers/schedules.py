import abc
import math
from dataclasses import dataclass
from typing import override

from dlmdec.types.check import check_positive


class Schedule(metaclass=abc.ABCMeta):
    """Maps denoising steps to noise levels."""

    @abc.abstractmethod
    def log_snr(self, step: int) -> float:
        """Returns the log signal-to-noise ratio.

        Args:
            step (int): Step index.

        Returns:
            float: Log signal-to-noise ratio.
        """


@dataclass
class Linear(Schedule):
    """Schedules a linear increase in the signal fraction.

    Attributes:
        num_steps (int): Number of steps.
    """

    num_steps: int

    def __post_init__(self) -> None:
        """Checks settings.

        Raises:
            ValueError: If a setting has an invalid value.
        """
        check_positive(self.num_steps)

    @override
    def log_snr(self, step: int) -> float:
        """Returns the log signal-to-noise ratio.

        Args:
            step (int): Step index.

        Returns:
            float: Log signal-to-noise ratio.
        """
        if step == 0:
            return -math.inf
        if step == self.num_steps:
            return math.inf

        # logit(step / num_steps) = log(step) - log(num_steps - step).
        return math.log(step) - math.log(self.num_steps - step)
