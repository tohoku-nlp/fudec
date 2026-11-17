import abc
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor

from dlmdec.state import DenoiseState


class TokenSampler(metaclass=abc.ABCMeta):
    """Samples tokens for each position."""

    @abc.abstractmethod
    def sample(
        self, state: DenoiseState, logits: Tensor, rngs: list[torch.Generator]
    ) -> Tensor:
        """Samples tokens for each position.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            Tensor: Sampled token IDs with shape `(bsz, blk_len)`.
        """


@dataclass
class Argmax(TokenSampler):
    """Selects the token with the highest probability for each position."""

    @override
    def sample(
        self, state: DenoiseState, logits: Tensor, rngs: list[torch.Generator]
    ) -> Tensor:
        """Selects the token with the highest logit for each position.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            Tensor: Selected token IDs with shape `(bsz, blk_len)`.
        """
        return logits.argmax(dim=-1)


@dataclass
class Categorical(TokenSampler):
    """Samples tokens from categorical distributions.

    Attributes:
        temperature (float): Sampling temperature.
    """

    temperature: float = 1.0

    @override
    def sample(
        self, state: DenoiseState, logits: Tensor, rngs: list[torch.Generator]
    ) -> Tensor:
        """Samples tokens from categorical distributions.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            rngs (list[torch.Generator]): Random number generators per sequence.

        Returns:
            Tensor: Sampled token IDs with shape `(bsz, blk_len)`.
        """
        scores = logits.float() / self.temperature
        q = torch.empty_like(scores)

        for i, rng in enumerate(rngs):
            q[i].exponential_(generator=rng)

        # Gumbel-max via exponential noise: argmax(logits / T - log(E)).
        # E ~ Exp(1); sampling directly from logits avoids softmax.
        scores.sub_(q.log_())
        return scores.argmax(dim=-1)
