import abc
import math
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor

from fudec.samplers import topk
from fudec.samplers.schedules import Schedule
from fudec.state import DenoiseState, Step


class PositionSampler(metaclass=abc.ABCMeta):
    """Selects positions to update."""

    @abc.abstractmethod
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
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
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects all positions.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        return state.noise_mask


@dataclass
class ConfidenceGainMax(PositionSampler):
    r"""Selects positions by their potential probability gain.

    The score is :math:`\max_v p(v) - p(z)`, where
    :math:`p = \operatorname{softmax}(\mathrm{logits})` and :math:`z`
    is the current token. For a uniform prior, this is proportional to
    the generalized confidence heuristic of von Rütte et al.
    (2026, Appendix A.1, Eq. 9).

    Attributes:
        k_policy (topk.KPolicy): Policy for the number of positions to update.
    """

    k_policy: topk.KPolicy

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        probs = logits.softmax(dim=-1)
        cur_probs = probs.gather(-1, state.tokens.unsqueeze(-1)).squeeze(-1)
        scores = probs.amax(dim=-1) - cur_probs
        ks = self.k_policy.decide(scores, state.noise_mask, step)
        return topk.topk_mask(scores, state.noise_mask, ks)


@dataclass
class ConfidenceProb(PositionSampler):
    r"""Selects positions by the predicted probability of sampled tokens.

    The score is :math:`p(\hat{z})`, where
    :math:`p = \operatorname{softmax}(\mathrm{logits})` and
    :math:`\hat{z}` is the sampled token.

    Attributes:
        k_policy (topk.KPolicy): Policy for the number of positions to update.
    """

    k_policy: topk.KPolicy

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        probs = logits.softmax(dim=-1)
        scores = probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
        ks = self.k_policy.decide(scores, state.noise_mask, step)
        return topk.topk_mask(scores, state.noise_mask, ks)


@dataclass
class EntropyBound(PositionSampler):
    """Selects positions with the lowest entropy under a shared bound.

    Selects the largest group whose total entropy minus its highest
    entropy is at most `entropy_bound`.

    Attributes:
        entropy_bound (float): Entropy bound per sequence.
    """

    entropy_bound: float

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Prediction logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        lp = logits.log_softmax(dim=-1, dtype=torch.float32)
        p = lp.exp()

        # Clamp log probabilities so zero-probability terms contribute zero.
        lp = lp.clamp_min(torch.finfo(torch.float32).min)
        entropy = -(p * lp).sum(dim=-1)

        sorted_entropy, indices = entropy.sort(dim=-1)
        sorted_noise_mask = state.noise_mask.gather(-1, indices)
        sorted_entropy = sorted_entropy.masked_fill(~sorted_noise_mask, 0.0)

        # Subtract the largest entropy from each prefix sum.
        cumulative_entropy = sorted_entropy.cumsum(dim=-1)
        sorted_selected_mask = sorted_noise_mask & (
            cumulative_entropy - sorted_entropy <= self.entropy_bound
        )
        return torch.empty_like(state.noise_mask).scatter_(
            -1, indices, sorted_selected_mask
        )


@dataclass
class Random(PositionSampler):
    """Selects positions uniformly at random.

    Attributes:
        k_policy (topk.KPolicy): Policy for the number of positions to update.
    """

    k_policy: topk.KPolicy

    @override
    def sample(
        self,
        state: DenoiseState,
        logits: Tensor,
        sampled_tokens: Tensor,
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update at random.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        scores = torch.empty_like(state.noise_mask, dtype=torch.float32)
        for i, rng in enumerate(rngs):
            scores[i].uniform_(generator=rng)

        ks = self.k_policy.decide(scores, state.noise_mask, step)
        return topk.topk_mask(scores, state.noise_mask, ks)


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
        step: Step,
        rngs: list[torch.Generator],
    ) -> Tensor:
        """Selects positions to update.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Model logits with shape `(bsz, blk_len, vsz)`.
            sampled_tokens (Tensor): Sampled token IDs with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.
            rngs (list[torch.Generator]): Random number generators.

        Returns:
            Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
        """
        # alpha is the mixture weight of clean tokens.
        # beta is the mixture weight of noise.
        # Therefore, beta = 1 - alpha.
        # Signal-to-noise ratio (SNR) = alpha / (1 - alpha)
        log_snr = self.schedule.log_snr(step.index, step.num_steps)
        next_log_snr = self.schedule.log_snr(step.index + 1, step.num_steps)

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
