import pytest
import torch

from dlmdec.rng import new_rng
from dlmdec.samplers.schedules import Linear
from dlmdec.state import DenoiseState

from .positions import (
    All,
    ConfidenceGain,
    ConfidenceProb,
    ScheduledBernoulli,
    _topk_mask,
)


def test_topk_mask() -> None:
    scores = torch.tensor([[0.9, 0.8, 0.7]])
    noise_mask = torch.tensor([[True, False, True]])

    actual = _topk_mask(scores, noise_mask, k=4)

    torch.testing.assert_close(actual, noise_mask)


class TestAll:
    def test_eligible_positions(self) -> None:
        bsz, blk_len, vsz = 2, 3, 4
        noise_mask = torch.tensor(
            [
                [True, False, True],
                [False, False, False],
            ]
        )
        state = DenoiseState(
            tokens=torch.zeros((bsz, blk_len), dtype=torch.long),
            noise_mask=noise_mask,
        )
        logits = torch.zeros((bsz, blk_len, vsz))
        sampled_tokens = torch.ones((bsz, blk_len), dtype=torch.long)

        actual = All().sample(state, logits, sampled_tokens, [])

        torch.testing.assert_close(actual, noise_mask)


class TestScheduledBernoulli:
    @pytest.mark.parametrize(
        ("step", "expected"),
        [(0, 1 / 4), (1, 1 / 3), (2, 1 / 2), (3, 1.0)],
    )
    def test_sample(self, step: int, expected: float) -> None:
        blk_len = 8192
        tokens = torch.zeros((1, blk_len), dtype=torch.long)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool), step)
        logits = torch.zeros((1, blk_len, 2))
        rng = new_rng(0, torch.device("cpu"))

        actual = ScheduledBernoulli(Linear(4)).sample(state, logits, tokens, [rng])

        assert actual.float().mean().item() == pytest.approx(expected, abs=0.03)

    def test_sample_final_step(self) -> None:
        tokens = torch.zeros((1, 4), dtype=torch.long)
        noise_mask = torch.tensor([[True, False, True, False]])
        state = DenoiseState(tokens, noise_mask)
        logits = torch.zeros((1, 4, 2))
        rng = new_rng(0, torch.device("cpu"))

        actual = ScheduledBernoulli(Linear(1)).sample(state, logits, tokens, [rng])

        torch.testing.assert_close(actual, noise_mask)


class TestConfidenceGain:
    def test_selection(self) -> None:
        bsz, blk_len, vsz = 2, 4, 2
        probs = torch.tensor(
            [
                [0.95, 0.05],
                [0.10, 0.90],
                [0.20, 0.80],
                [0.40, 0.60],
            ]
        )
        logits = probs.log().expand(bsz, blk_len, vsz)
        state = DenoiseState(
            tokens=torch.zeros((bsz, blk_len), dtype=torch.long),
            noise_mask=torch.tensor(
                [
                    [True, False, True, True],
                    [False, True, False, False],
                ]
            ),
        )
        sampled_tokens = torch.ones((bsz, blk_len), dtype=torch.long)

        actual = ConfidenceGain(k=2).sample(state, logits, sampled_tokens, [])

        expected = torch.tensor(
            [
                [False, False, True, True],
                [False, True, False, False],
            ]
        )
        torch.testing.assert_close(actual, expected)


class TestConfidenceProb:
    def test_sample(self) -> None:
        probs = torch.tensor([[[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]])
        state = DenoiseState(
            torch.zeros((1, 3), dtype=torch.long), torch.ones((1, 3), dtype=torch.bool)
        )
        sampled_tokens = torch.tensor([[1, 0, 0]])

        actual = ConfidenceProb(1).sample(state, probs.log(), sampled_tokens, [])

        expected = torch.tensor([[False, True, False]])
        torch.testing.assert_close(actual, expected)
