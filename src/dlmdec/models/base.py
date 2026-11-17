import abc
from typing import Self

import torch
from torch import Tensor


class ModelState(metaclass=abc.ABCMeta):
    """Stores model runtime state."""

    @abc.abstractmethod
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """


class Model[State: ModelState](metaclass=abc.ABCMeta):
    """Diffusion language model."""

    @property
    @abc.abstractmethod
    def pad_id(self) -> int:
        """Returns the padding token ID.

        Returns:
            int: Padding token ID.
        """

    @property
    @abc.abstractmethod
    def eos_ids(self) -> list[int]:
        """Returns the end-of-sequence token IDs.

        Returns:
            list[int]: End-of-sequence token IDs.
        """

    @abc.abstractmethod
    def sample_noise(self, seq_len: int, rng: torch.Generator) -> Tensor:
        """Samples noise tokens.

        Args:
            seq_len (int): Number of tokens.
            rng (torch.Generator): Random number generator.

        Returns:
            Tensor: Token IDs with shape `(seq_len,)`.
        """

    @abc.abstractmethod
    def new_state(self, inputs: list[Tensor]) -> State:
        """Initializes model runtime state.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.

        Returns:
            State: Initial model runtime state.
        """

    @abc.abstractmethod
    def forward(
        self, tokens: Tensor, span: slice, state: State
    ) -> tuple[Tensor, State]:
        """Computes logits for a response span.

        Args:
            tokens (Tensor): Response canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Contiguous span indexed from the start of the response.
            state (State): Current model runtime state.

        Returns:
            tuple[Tensor, State]: Logits for `span` with shape `(bsz, blk_len, vsz)`
                and updated model runtime state.
        """

    @abc.abstractmethod
    def condition(self, logits: Tensor, state: State) -> State:
        """Updates conditioning for the next denoising step.

        Args:
            logits (Tensor): Processed prediction logits with shape
                `(bsz, blk_len, vsz)`.
            state (State): Current model runtime state.

        Returns:
            State: Updated model runtime state.
        """

    @abc.abstractmethod
    def commit(self, tokens: Tensor, state: State) -> State:
        """Commits completed response tokens.

        Args:
            tokens (Tensor): Newly completed response token IDs with shape
                `(bsz, blk_len)`.
            state (State): Model runtime state.

        Returns:
            State: Model runtime state for the next block.
        """
