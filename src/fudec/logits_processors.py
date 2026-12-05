from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor
from transformers import LogitsProcessor


def seen_mask(input_ids: Tensor, scores: Tensor) -> Tensor:
    """Returns a per-sequence mask of tokens seen in the committed output.

    Args:
        input_ids (Tensor): Committed output and current block token IDs,
            with shape `(bsz, seq_len)`.
        scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

    Returns:
        Tensor: Boolean mask of seen tokens with shape `(bsz, vsz)`.
    """
    bsz, blk_len, vsz = scores.shape
    committed_tokens = input_ids[:, :-blk_len]
    vocab_mask = torch.zeros((bsz, vsz), dtype=torch.bool, device=scores.device)
    return vocab_mask.scatter_(1, committed_tokens, True)


@dataclass(frozen=True, slots=True)
class PenaltyPresence(LogitsProcessor):
    """Subtracts a penalty from tokens seen in the committed output.

    Attributes:
        penalty (float): Penalty for each seen token.
    """

    penalty: float

    @override
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """Applies the presence penalty across the current block.

        Args:
            input_ids (Tensor): Committed output and current block token IDs,
                with shape `(bsz, seq_len)`.
            scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            Tensor: Processed logits with shape `(bsz, blk_len, vsz)`.
        """
        return scores - seen_mask(input_ids, scores)[:, None, :] * self.penalty


@dataclass(frozen=True, slots=True)
class PenaltyFrequency(LogitsProcessor):
    """Subtracts a penalty for each committed occurrence of a token.

    Attributes:
        penalty (float): Penalty per committed occurrence.
    """

    penalty: float

    @override
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """Applies the frequency penalty across the current block.

        Args:
            input_ids (Tensor): Committed output and current block token IDs,
                with shape `(bsz, seq_len)`.
            scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            Tensor: Processed logits with shape `(bsz, blk_len, vsz)`.
        """
        bsz, blk_len, vsz = scores.shape
        committed_tokens = input_ids[:, :-blk_len]
        counts = torch.zeros((bsz, vsz), dtype=torch.long, device=scores.device)
        counts.scatter_add_(1, committed_tokens, torch.ones_like(committed_tokens))
        return scores - counts[:, None, :].float() * self.penalty


@dataclass(frozen=True, slots=True)
class PenaltyRepetition(LogitsProcessor):
    """Adjusts logits of seen tokens based on their sign.

    Attributes:
        penalty (float): Multiplier for negative logits and divisor otherwise.
    """

    penalty: float

    @override
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """Applies the repetition penalty across the current block.

        Args:
            input_ids (Tensor): Committed output and current block token IDs,
                with shape `(bsz, seq_len)`.
            scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            Tensor: Processed logits with shape `(bsz, blk_len, vsz)`.
        """
        adjusted = torch.where(scores < 0, scores * self.penalty, scores / self.penalty)
        return torch.where(seen_mask(input_ids, scores)[:, None, :], adjusted, scores)


def linear_position_bias(
    input_ids: Tensor, scores: Tensor, start: int, window: int, strength: float
) -> Tensor:
    """Returns a clamped linear bias at the current block's output positions.

    Args:
        input_ids (Tensor): Committed output and current block token IDs,
            with shape `(bsz, seq_len)`.
        scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.
        start (int): One-based output position at which the bias starts.
        window (int): Number of positions over which the bias increases.
        strength (float): Maximum bias.

    Returns:
        Tensor: Bias at each block position with shape `(blk_len,)`.
    """
    seq_len = input_ids.size(1)
    blk_len = scores.size(1)
    positions = torch.arange(seq_len - blk_len + 1, seq_len + 1, device=scores.device)
    return ((positions.float() - start) / window).clamp(0, 1) * strength


@dataclass(frozen=True, slots=True)
class PenaltyLength(LogitsProcessor):
    """Increases stop-token logits as the output grows.

    Attributes:
        stop_ids (list[int]): Unique token IDs receiving the bias.
        strength (float): Maximum bias.
        start (int): One-based output position at which the ramp starts.
        window (int): Number of positions over which the bias increases.
    """

    stop_ids: list[int]
    strength: float
    start: int
    window: int

    @override
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """Adds the length-dependent bias at each block position.

        Args:
            input_ids (Tensor): Committed output and current block token IDs,
                with shape `(bsz, seq_len)`.
            scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            Tensor: Processed logits with shape `(bsz, blk_len, vsz)`.
        """
        bias = linear_position_bias(
            input_ids, scores, self.start, self.window, self.strength
        )
        output = scores.clone()
        output[..., self.stop_ids] += bias[:, None]
        return output


@dataclass(frozen=True, slots=True)
class BiasThinkEnd(LogitsProcessor):
    """Increases the end-of-thinking logit until the marker appears.

    Attributes:
        token_id (int): End-of-thinking token ID.
        mask_id (int): Mask token ID.
        strength (float): Maximum bias.
        start (int): One-based output position at which the bias starts.
        window (int): Number of positions over which the bias increases.
    """

    token_id: int
    mask_id: int
    strength: float
    start: int
    window: int

    @override
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """Adds the bias to sequences that have yet to produce the marker.

        Args:
            input_ids (Tensor): Committed output and current block token IDs,
                with shape `(bsz, seq_len)`.
            scores (Tensor): Current block logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            Tensor: Processed logits with shape `(bsz, blk_len, vsz)`.
        """
        blk_len = scores.size(1)
        committed_tokens = input_ids[:, :-blk_len]
        block_tokens = input_ids[:, -blk_len:]
        committed_mask = (committed_tokens == self.token_id).any(dim=-1)
        visible_mask = (
            (block_tokens == self.token_id) & (block_tokens != self.mask_id)
        ).any(dim=-1)
        enabled_mask = ~(committed_mask | visible_mask)

        bias = linear_position_bias(
            input_ids, scores, self.start, self.window, self.strength
        )
        output = scores.clone()
        output[..., self.token_id] += enabled_mask[:, None] * bias
        return output
