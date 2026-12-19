import abc
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor

from fudec.state import DenoiseState


class UpdateStrategy(metaclass=abc.ABCMeta):
    """Updates the denoising state."""

    @abc.abstractmethod
    def update(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        selected_mask: Tensor,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        """Updates the denoising state.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            selected_mask (Tensor): Boolean selection mask with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            DenoiseState: Updated denoising state.
        """


@dataclass
class Resample(UpdateStrategy):
    """Keeps selected positions available for later updates."""

    @override
    def update(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        selected_mask: Tensor,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        return DenoiseState(
            torch.where(selected_mask, sampled_tokens, state.tokens),
            state.noise_mask,
        )


@dataclass
class Commit(UpdateStrategy):
    """Commits all selected positions."""

    @override
    def update(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        selected_mask: Tensor,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        return DenoiseState(
            torch.where(selected_mask, sampled_tokens, state.tokens),
            state.noise_mask & ~selected_mask,
        )


@dataclass
class CommitUnmasked(UpdateStrategy):
    """Commits selected positions whose proposed token is not MASK.

    Attributes:
        mask_id (int): Mask token ID.
    """

    mask_id: int

    @override
    def update(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        selected_mask: Tensor,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        commit_mask = selected_mask & (sampled_tokens != self.mask_id)
        return DenoiseState(
            torch.where(selected_mask, sampled_tokens, state.tokens),
            state.noise_mask & ~commit_mask,
        )


@dataclass
class RenoiseUniform(UpdateStrategy):
    """Replaces unselected noise positions with uniform noise."""

    @override
    def update(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        selected_mask: Tensor,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        vsz = logits.shape[-1]
        random_tokens = torch.empty_like(state.tokens)
        for i, rng in enumerate(rngs):
            random_tokens[i].random_(vsz, generator=rng)

        tokens = torch.where(selected_mask, sampled_tokens, random_tokens)
        return DenoiseState(
            torch.where(state.noise_mask, tokens, state.tokens),
            state.noise_mask,
        )
