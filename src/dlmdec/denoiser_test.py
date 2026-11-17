import pytest
import torch

from dlmdec.rng import new_rng
from dlmdec.samplers.positions import All, ScheduledBernoulli
from dlmdec.samplers.schedules import Linear
from dlmdec.samplers.tokens import Argmax, Categorical
from dlmdec.state import DenoiseState

from .denoiser import Denoiser, UpdateStrategy


class TestDenoiser:
    @pytest.mark.parametrize(
        ("strategy", "expected_mask"),
        [
            (UpdateStrategy.RESAMPLE, [True, False, True]),
            (UpdateStrategy.COMMIT, [False, False, False]),
        ],
    )
    def test_step(self, strategy: UpdateStrategy, expected_mask: list[bool]) -> None:
        bsz, blk_len = 1, 3
        state = DenoiseState(
            tokens=torch.zeros((bsz, blk_len), dtype=torch.long),
            noise_mask=torch.tensor([[True, False, True]]),
        )
        logits = torch.tensor(
            [
                [
                    [0.0, 1.0],
                    [0.0, 4.0],
                    [0.0, 3.0],
                ]
            ]
        )
        denoiser = Denoiser(
            token_sampler=Argmax(),
            position_sampler=All(),
            update_strategy=strategy,
        )

        actual = denoiser.step(state, logits, [])

        torch.testing.assert_close(actual.tokens, torch.tensor([[1, 0, 1]]))
        torch.testing.assert_close(actual.noise_mask, torch.tensor([expected_mask]))
        assert actual.step == 1

        torch.testing.assert_close(state.tokens, torch.zeros_like(state.tokens))
        torch.testing.assert_close(
            state.noise_mask, torch.tensor([[True, False, True]])
        )
        assert state.step == 0

    def test_step_masked_ancestral(self) -> None:
        num_steps = 4
        mask_id = 0
        tokens = torch.full((1, 32), mask_id, dtype=torch.long)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        logits = torch.tensor([-torch.inf, 0.0, 0.0]).expand(1, 32, 3)
        rng = new_rng(0, torch.device("cpu"))
        denoiser = Denoiser(
            Categorical(),
            ScheduledBernoulli(Linear(num_steps)),
            UpdateStrategy.COMMIT,
        )

        for _ in range(num_steps):
            state = denoiser.step(state, logits, [rng])

        assert (state.tokens != mask_id).all()
