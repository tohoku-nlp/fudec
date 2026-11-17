import abc
import math
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor

from dlmdec.samplers.schedules import Schedule
from dlmdec.state import DenoiseState


class PositionSampler(metaclass=abc.ABCMeta):
    """Selects positions to update."""

    @abc.abstractmethod
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """


@dataclass
class All(PositionSampler):
    """Selects all positions."""

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects all positions.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        return state.noise_mask


def _topk_mask(scores: Tensor, noise_mask: Tensor, k: int) -> Tensor:
    """Selects positions with the highest scores.

    Args:
        scores (Tensor): Position scores with shape `(bsz, blk_len)`.
        noise_mask (Tensor): Boolean mask of eligible positions with shape
            `(bsz, blk_len)`.
        k (int): Number of positions to select per sequence.

    Returns:
        Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
    """
    scores = scores.masked_fill(~noise_mask, -torch.inf)
    k = min(k, scores.shape[-1])
    indices = scores.topk(k, dim=-1).indices
    update_mask = torch.zeros_like(noise_mask)
    update_mask.scatter_(-1, indices, True)
    return update_mask & noise_mask


@dataclass
class ConfidenceGain(PositionSampler):
    """Selects positions by their potential probability gain.

    The score is `max_v p(v) - p(z)`, where `p = softmax(logits)`
    and `z` is the current token. For a uniform prior, this is proportional
    to the generalized confidence heuristic of von Rütte et al.
    (2026, Appendix A.1, Eq. 9).

    Attributes:
        k (int): Number of positions to select per sequence.
    """

    k: int

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        probs = logits.softmax(dim=-1)
        current_probs = probs.gather(-1, state.tokens.unsqueeze(-1)).squeeze(-1)
        scores = probs.amax(dim=-1) - current_probs
        return _topk_mask(scores, state.noise_mask, self.k)


@dataclass
class ConfidenceProb(PositionSampler):
    """Selects positions by the predicted probability of sampled tokens.

    The score is `p(z_hat)`, where `p = softmax(logits)` and `z_hat`
    is the sampled token.

    Attributes:
        k (int): Number of positions to select per sequence.
    """

    k: int

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        probs = logits.softmax(dim=-1)
        scores = probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
        return _topk_mask(scores, state.noise_mask, self.k)


@dataclass
class ScheduledBernoulli(PositionSampler):
    """Selects positions according to a Bernoulli distribution with a noise schedule.

    Attributes:
        schedule (Schedule): Noise schedule.
    """

    schedule: Schedule

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        # alpha is the mixture weight of clean tokens.
        # beta is the mixture weight of noise.
        # Therefore, beta = 1 - alpha.
        # Signal-to-noise ratio (SNR) = alpha / (1 - alpha)
        log_snr = self.schedule.log_snr(state.step)
        next_log_snr = self.schedule.log_snr(state.step + 1)

        # Compute the log noise fraction directly to avoid subtracting
        # alpha from 1 when alpha is close to 1.
        #
        # log(beta) = -softplus(log_snr)
        #
        # Evaluate softplus without overflowing:
        # softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
        log_beta = -max(log_snr, 0.0) - math.log1p(math.exp(-abs(log_snr)))
        next_log_beta = -max(next_log_snr, 0.0) - math.log1p(
            math.exp(-abs(next_log_snr))
        )

        # Reveal probability conditional on a position still being noisy:
        #
        # p_i = (alpha_{i+1} - alpha_i) / (1 - alpha_i)
        #
        # Compute this using log noise fractions:
        #
        # p_i = 1 - beta_{i+1} / beta_i
        #     = 1 - exp(next_log_beta - log_beta)
        #
        # Use expm1 to preserve small probabilities.
        p = -math.expm1(next_log_beta - log_beta)

        noise = torch.empty_like(state.noise_mask, dtype=torch.float32)
        for i, rng in enumerate(rngs):
            noise[i].uniform_(generator=rng)

        return (noise < p) & state.noise_mask
