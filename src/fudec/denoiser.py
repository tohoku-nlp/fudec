from dataclasses import dataclass

import torch
from torch import Tensor

from fudec.samplers.kernels import AncestralUniform
from fudec.samplers.positions import PositionSampler
from fudec.samplers.tokens import TokenSampler
from fudec.samplers.updates import UpdateStrategy
from fudec.state import DenoiseState, Step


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

        return self.update_strategy.update(
            state, proposal_logits, sampled_tokens, selected_mask, rngs
        )
