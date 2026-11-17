from dataclasses import dataclass
from typing import Self

from torch import Tensor


@dataclass(slots=True, eq=False)
class DenoiseState:
    """Stores the current state of denoising for one block.

    Attributes:
        tokens (Tensor): Token IDs with shape `(bsz, blk_len)`.
        noise_mask (Tensor): Boolean mask indicating positions treated as noise,
            with shape `(bsz, blk_len)`.
        step (int): Zero-based index of the current denoising step.
    """

    tokens: Tensor
    noise_mask: Tensor
    step: int = 0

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
            self.step,
        )
