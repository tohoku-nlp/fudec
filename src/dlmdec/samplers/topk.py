import abc
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor

from dlmdec.state import Step


class KPolicy(metaclass=abc.ABCMeta):
    """Decides the number of positions to update per sequence."""

    @abc.abstractmethod
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """


@dataclass
class Fixed(KPolicy):
    """Decides a fixed selection count per sequence.

    Attributes:
        k (int): Requested number of positions to update per sequence.
    """

    k: int

    @override
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """
        bsz = noise_mask.shape[0]
        return torch.full((bsz,), self.k, dtype=torch.long, device=noise_mask.device)


@dataclass
class BalancedBlkLen(KPolicy):
    """Divides the block length evenly across denoising steps.

    Gives any extra positions to the first steps, one per step.
    """

    @override
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """
        bsz, blk_len = noise_mask.shape
        base, remainder = divmod(blk_len, step.num_steps)
        k = base + int(step.index < remainder)
        return torch.full((bsz,), k, dtype=torch.long, device=noise_mask.device)


def _balanced_ceil_ks(noise_mask: Tensor, remaining_steps: int) -> Tensor:
    """Returns the rounded-up share of positions marked as noise.

    Args:
        noise_mask (Tensor): Boolean mask of positions that can be updated
            with shape `(bsz, blk_len)`.
        remaining_steps (int): Remaining denoising steps including the current step.

    Returns:
        Tensor: Integer selection counts per sequence with shape `(bsz,)`.
    """
    remaining = noise_mask.sum(dim=-1)
    return (remaining + remaining_steps - 1) // remaining_steps


@dataclass
class BalancedCeil(KPolicy):
    """Uses a rounded-up share of the remaining positions.

    Divides the number of positions marked as noise by the number of
    remaining steps and rounds up.
    """

    @override
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """
        return _balanced_ceil_ks(noise_mask, step.remaining_steps())


@dataclass
class BalancedCeilThreshold(KPolicy):
    """Uses a rounded-up share of the remaining positions.

    Divides the number of positions marked as noise by the number of
    remaining steps and rounds up.

    Also includes all noisy positions whose scores equal or exceed
    the threshold.

    Attributes:
        threshold (float): Score threshold.
    """

    threshold: float

    @override
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """
        balanced_ks = _balanced_ceil_ks(noise_mask, step.remaining_steps())
        threshold_ks = ((scores >= self.threshold) & noise_mask).sum(dim=-1)
        return torch.maximum(balanced_ks, threshold_ks)


@dataclass
class Threshold(KPolicy):
    """Requests all noisy positions above a threshold, with a minimum of one.

    Attributes:
        threshold (float): Exclusive score threshold.
    """

    threshold: float

    @override
    def decide(self, scores: Tensor, noise_mask: Tensor, step: Step) -> Tensor:
        """Decides the number of positions to update.

        Args:
            scores (Tensor): Position scores with shape `(bsz, blk_len)`.
            noise_mask (Tensor): Boolean mask of positions that can be updated
                with shape `(bsz, blk_len)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Integer selection counts per sequence with shape `(bsz,)`.
        """
        above_mask = (scores > self.threshold) & noise_mask
        return above_mask.sum(dim=-1).clamp_min(1)


def topk_mask(scores: Tensor, noise_mask: Tensor, ks: Tensor) -> Tensor:
    """Selects the highest-scoring positions marked as noise.

    Each sequence selects up to its requested count.

    Args:
        scores (Tensor): Position scores with shape `(bsz, blk_len)`.
        noise_mask (Tensor): Boolean mask of positions that can be updated
            with shape `(bsz, blk_len)`.
        ks (Tensor): Integer selection counts per sequence with shape `(bsz,)`.

    Returns:
        Tensor: Boolean selection mask with shape `(bsz, blk_len)`.
    """
    indices = scores.argsort(dim=-1, descending=True)
    sorted_noise_mask = noise_mask.gather(-1, indices)

    # Advance the rank only at positions marked as noise.
    ranks = sorted_noise_mask.cumsum(dim=-1)
    selected_mask = sorted_noise_mask & (ranks <= ks.unsqueeze(-1))

    return torch.empty_like(noise_mask).scatter_(-1, indices, selected_mask)
