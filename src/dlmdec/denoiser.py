from dataclasses import dataclass
from typing import assert_never

import torch
from torch import Tensor

from dlmdec.samplers.kernels import AncestralUniform
from dlmdec.samplers.positions import PositionSampler
from dlmdec.samplers.tokens import TokenSampler
from dlmdec.state import DenoiseState, Step


@dataclass(frozen=True)
class Resample:
    """Keeps selected positions available for later updates."""


@dataclass(frozen=True)
class Commit:
    """Commits all selected positions."""


@dataclass(frozen=True)
class CommitUnmasked:
    """Commits selected positions whose proposed token is not MASK.

    Attributes:
        mask_id (int): Mask token ID.
    """

    mask_id: int


@dataclass(frozen=True)
class RenoiseUniform:
    """Replaces unselected noise positions with uniform noise."""


type UpdateStrategy = Resample | Commit | CommitUnmasked | RenoiseUniform


@dataclass
class Denoiser:
    """Denoises tokens using token and position samplers.

    Attributes:
        token_sampler (TokenSampler): Token sampler.
        position_sampler (PositionSampler): Position sampler.
        update_strategy (UpdateStrategy): Token update strategy.
        reverse_kernel (AncestralUniform | None): Reverse kernel used to
            compute proposal logits. `None` uses model logits.
    """

    token_sampler: TokenSampler
    position_sampler: PositionSampler
    update_strategy: UpdateStrategy
    reverse_kernel: AncestralUniform | None = None

    def denoise(
        self,
        state: DenoiseState,
        logits: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> DenoiseState:
        """Denoises tokens for one step.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            DenoiseState: Updated denoising state.
        """

        if self.reverse_kernel is None:
            proposal_logits = logits
        else:
            proposal_logits = self.reverse_kernel.logits(state, logits, step)

        sampled_tokens = self.token_sampler.sample(proposal_logits, rngs)
        selected_mask = self.position_sampler.sample(
            state, proposal_logits, sampled_tokens, step, rngs
        )

        tokens = torch.where(selected_mask, sampled_tokens, state.tokens)

        match self.update_strategy:
            case Resample():
                noise_mask = state.noise_mask
            case Commit():
                noise_mask = state.noise_mask & ~selected_mask
            case CommitUnmasked(mask_id=mask_id):
                commit_mask = selected_mask & (sampled_tokens != mask_id)
                noise_mask = state.noise_mask & ~commit_mask
            case RenoiseUniform():
                noise_mask = state.noise_mask
                renoise_mask = noise_mask & ~selected_mask

                vsz = logits.shape[-1]
                random_tokens = torch.empty_like(state.tokens)
                for row, rng in zip(random_tokens, rngs, strict=True):
                    row.random_(vsz, generator=rng)

                tokens = torch.where(renoise_mask, random_tokens, tokens)
            case _ as unreachable:
                assert_never(unreachable)

        return DenoiseState(tokens, noise_mask)
