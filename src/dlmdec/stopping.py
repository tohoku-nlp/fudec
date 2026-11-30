import abc
from dataclasses import dataclass
from typing import Self, override

import torch
from torch import Tensor

from dlmdec.types.check import check_positive


class StoppingHistory(metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def select(self, indices: Tensor) -> Self:
        """Selects histories by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(num_selected,)`.

        Returns:
            Self: History for the selected sequences.
        """


class StoppingCriterion[H: StoppingHistory](metaclass=abc.ABCMeta):
    """Determines when to stop denoising."""

    @abc.abstractmethod
    def new_history(self) -> H:
        """Initializes history for one denoising block.

        Returns:
            H: Initial history.
        """

    @abc.abstractmethod
    def check(self, logits: Tensor, history: H) -> tuple[Tensor, H]:
        """Checks which sequences can stop denoising.

        Args:
            logits (Tensor): Processed logits with shape `(bsz, blk_len, vsz)`.

        Returns:
            tuple[Tensor, H]: Boolean stopping mask with shape `(bsz,)`
                and updated history.
        """


@dataclass(frozen=True, eq=False)
class AndHistory[L: StoppingHistory, R: StoppingHistory](StoppingHistory):
    """Stores the history of both stopping criteria.

    Attributes:
        left (L): History of the first criterion.
        right (R): History of the second criterion.
    """

    left: L
    right: R

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(num_selected,)`.

        Returns:
            Self: History for the selected sequences.
        """
        return type(self)(self.left.select(indices), self.right.select(indices))


@dataclass
class And[L: StoppingHistory, R: StoppingHistory](StoppingCriterion[AndHistory[L, R]]):
    """Stops denoising when both criteria are met.

    Attributes:
        left (StoppingCriterion[L]): First stopping criterion.
        right (StoppingCriterion[R]): Second stopping criterion.
    """

    left: StoppingCriterion[L]
    right: StoppingCriterion[R]

    @override
    def new_history(self) -> AndHistory[L, R]:
        """Initializes history for one denoising block.

        Returns:
            AndHistory[L, R]: Initial history.
        """
        return AndHistory(self.left.new_history(), self.right.new_history())

    @override
    def check(
        self, logits: Tensor, history: AndHistory[L, R]
    ) -> tuple[Tensor, AndHistory[L, R]]:
        """Checks which sequences satisfy both criteria.

        Args:
            logits (Tensor): Processed logits with shape `(bsz, blk_len, vsz)`.
            history (AndHistory[L, R]): Current history of both criteria.

        Returns:
            tuple[Tensor, AndHistory[L, R]]: Boolean stopping mask with shape
                `(bsz,)` and updated history.
        """
        left_mask, left_history = self.left.check(logits, history.left)
        right_mask, right_history = self.right.check(logits, history.right)
        return left_mask & right_mask, AndHistory(left_history, right_history)


@dataclass(frozen=True, eq=False)
class PatienceHistory(StoppingHistory):
    """Stores consecutive argmax matches.

    Attributes:
        previous (tuple[Tensor, Tensor] | None): Previous argmax token IDs
            with shape `(bsz, blk_len)` and consecutive match counts with
            shape `(bsz,)`.
    """

    previous: tuple[Tensor, Tensor] | None

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(num_selected,)`.

        Returns:
            Self: History for the selected sequences.
        """
        if self.previous is None:
            return self

        argmax_ids, match_steps = self.previous
        return type(self)(
            (argmax_ids.index_select(0, indices), match_steps.index_select(0, indices))
        )


@dataclass
class Patience(StoppingCriterion[PatienceHistory]):
    """Stops denoising after consecutive matches of the argmax predictions.

    Attributes:
        patience (int): Number of consecutive matches required to stop.
    """

    patience: int

    def __post_init__(self) -> None:
        """Checks settings.

        Raises:
            ValueError: If `patience` is not positive.
        """
        check_positive(self.patience)

    @override
    def new_history(self) -> PatienceHistory:
        """Initializes history for one denoising block.

        Returns:
            PatienceHistory: Initial history.
        """
        return PatienceHistory(None)

    @override
    def check(
        self, logits: Tensor, history: PatienceHistory
    ) -> tuple[Tensor, PatienceHistory]:
        """Checks which sequences can stop denoising.

        Args:
            logits (Tensor): Processed logits with shape `(bsz, blk_len, vsz)`.
            history (PatienceHistory): Current history.

        Returns:
            tuple[Tensor, PatienceHistory]: Boolean stopping mask with shape
                `(bsz,)` and updated history.
        """
        argmax_ids = logits.argmax(dim=-1)
        if history.previous is None:
            match_steps = argmax_ids.new_zeros((argmax_ids.shape[0],))
        else:
            prev_argmax_ids, prev_match_steps = history.previous
            same_mask = (argmax_ids == prev_argmax_ids).all(dim=-1)
            match_steps = torch.where(same_mask, prev_match_steps + 1, 0)

        return match_steps >= self.patience, PatienceHistory((argmax_ids, match_steps))


@dataclass(frozen=True)
class NoHistory(StoppingHistory):
    """Represents the absence of prediction history."""

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(num_selected,)`.

        Returns:
            Self: History for the selected sequences.
        """
        return self


@dataclass
class MeanEntropy(StoppingCriterion[NoHistory]):
    """Stops denoising when mean token entropy falls below a threshold.

    Attributes:
        threshold (float): Upper bound on mean token entropy.
    """

    threshold: float

    @override
    def new_history(self) -> NoHistory:
        """Initializes history for one denoising block.

        Returns:
            NoHistory: Initial history.
        """
        return NoHistory()

    @override
    def check(self, logits: Tensor, history: NoHistory) -> tuple[Tensor, NoHistory]:
        """Checks which sequences can stop denoising.

        Args:
            logits (Tensor): Processed logits with shape `(bsz, blk_len, vsz)`.
            history (NoHistory): Current history.

        Returns:
            tuple[Tensor, NoHistory]: Boolean stopping mask with shape
                `(bsz,)` and updated history.
        """
        lp = logits.log_softmax(dim=-1, dtype=torch.float32)
        p = lp.exp()

        # Clamp log probabilities so zero-probability terms contribute zero.
        lp = lp.clamp_min(torch.finfo(torch.float32).min)
        entropy = -(p * lp).sum(dim=-1)

        return entropy.mean(dim=-1) < self.threshold, history
