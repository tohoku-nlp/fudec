import pytest
import torch

from fudec.rng import new_rng
from fudec.state import DenoiseState

from .updates import Commit, CommitUnmasked, RenoiseUniform, Resample, UpdateStrategy


class TestUpdateStrategy:
    @pytest.mark.parametrize(
        ("strategy", "expected_mask"),
        [
            (Resample(), [True, True, True, False]),
            (Commit(), [False, False, True, False]),
            (CommitUnmasked(mask_id=7), [True, False, True, False]),
        ],
    )
    def test_update(self, strategy: UpdateStrategy, expected_mask: list[bool]) -> None:
        state = DenoiseState(
            torch.tensor([[1, 7, 7, 4]]),
            torch.tensor([[True, True, True, False]]),
        )
        logits = torch.zeros((1, 4, 8))
        sampled_tokens = torch.tensor([[7, 2, 3, 5]])
        selected_mask = torch.tensor([[True, True, False, False]])

        actual = strategy.update(state, logits, sampled_tokens, selected_mask, [])

        torch.testing.assert_close(actual.tokens, torch.tensor([[7, 2, 7, 4]]))
        torch.testing.assert_close(actual.noise_mask, torch.tensor([expected_mask]))
        torch.testing.assert_close(state.tokens, torch.tensor([[1, 7, 7, 4]]))
        torch.testing.assert_close(
            state.noise_mask, torch.tensor([[True, True, True, False]])
        )


class TestRenoiseUniform:
    def test_update(self) -> None:
        state = DenoiseState(
            torch.tensor([[1, 2, 3], [4, 5, 6]]),
            torch.tensor([[True, True, False], [False, True, True]]),
        )
        logits = torch.zeros((2, 3, 8))
        sampled_tokens = torch.tensor([[6, 6, 6], [1, 1, 1]])
        selected_mask = torch.tensor([[True, False, False], [False, False, True]])
        rngs = [new_rng(0, logits.device), new_rng(1, logits.device)]
        reference_rngs = [rng.clone_state() for rng in rngs]
        noise = torch.stack(
            [torch.randint(8, (3,), generator=rng) for rng in reference_rngs]
        )

        actual = RenoiseUniform().update(
            state, logits, sampled_tokens, selected_mask, rngs
        )

        expected = torch.tensor([[6, 2, 3], [4, 5, 1]])
        expected[:, 1] = noise[:, 1]
        torch.testing.assert_close(actual.tokens, expected)
        torch.testing.assert_close(actual.noise_mask, state.noise_mask)
        torch.testing.assert_close(state.tokens, torch.tensor([[1, 2, 3], [4, 5, 6]]))
        torch.testing.assert_close(
            state.noise_mask, torch.tensor([[True, True, False], [False, True, True]])
        )
        for rng, reference in zip(rngs, reference_rngs, strict=True):
            torch.testing.assert_close(rng.get_state(), reference.get_state())
