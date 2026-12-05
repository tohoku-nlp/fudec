from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

from torch import Tensor


@dataclass(frozen=True, slots=True)
class Step:
    """Stores the current index and total number of denoising steps.

    Attributes:
        index (int): Zero-based index of the current step.
        num_steps (int): Total number of denoising steps.
    """

    index: int
    num_steps: int

    @classmethod
    def iter(cls, num_steps: int) -> Iterator[Self]:
        """Yields denoising steps in order.

        Args:
            num_steps (int): Total number of denoising steps.

        Yields:
            Self: Current denoising step.
        """
        for index in range(num_steps):
            yield cls(index, num_steps)

    def remaining_steps(self) -> int:
        """Returns the number of remaining steps, including the current step."""
        return self.num_steps - self.index

    def is_final(self) -> bool:
        """Returns whether this is the final denoising step."""
        return self.remaining_steps() == 1


@dataclass(slots=True, eq=False)
class DenoiseState:
    """Stores the current state of denoising for one block.

    Attributes:
        tokens (Tensor): Token IDs with shape `(bsz, blk_len)`.
        noise_mask (Tensor): Boolean mask indicating positions treated as noise,
            with shape `(bsz, blk_len)`.
    """

    tokens: Tensor
    noise_mask: Tensor

    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """
        return type(self)(
            self.tokens.index_select(0, indices),
            self.noise_mask.index_select(0, indices),
        )
