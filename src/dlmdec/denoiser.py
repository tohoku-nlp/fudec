from dataclasses import dataclass
from enum import StrEnum, auto

import torch
from torch import Tensor

from dlmdec.samplers.kernels import AncestralUniform
from dlmdec.samplers.positions import PositionSampler
from dlmdec.samplers.tokens import TokenSampler
from dlmdec.state import DenoiseState


class UpdateStrategy(StrEnum):
    """Strategy for updates.

    Attributes:
        RESAMPLE (UpdateStrategy): Update selected positions and keep them eligible.
        COMMIT (UpdateStrategy): Update selected positions and exclude them
            from later updates.
    """

    RESAMPLE = auto()
    COMMIT = auto()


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

    def step(
        self, state: DenoiseState, logits: Tensor, rngs: list[torch.Generator]
    ) -> DenoiseState:
        """Computes one denoising step.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            DenoiseState: Updated denoising state.
        """

        if self.reverse_kernel is None:
            proposal_logits = logits
        else:
            proposal_logits = self.reverse_kernel.logits(state, logits)

        sampled_tokens = self.token_sampler.sample(state, proposal_logits, rngs)
        update_mask = self.position_sampler.sample(
            state, proposal_logits, sampled_tokens, rngs
        )

        match self.update_strategy:
            case UpdateStrategy.RESAMPLE:
                noise_mask = state.noise_mask
            case UpdateStrategy.COMMIT:
                noise_mask = state.noise_mask & ~update_mask

        return DenoiseState(
            tokens=torch.where(update_mask, sampled_tokens, state.tokens),
            noise_mask=noise_mask,
            step=state.step + 1,
        )
