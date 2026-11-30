import pytest
import torch
from pytest_mock import MockerFixture

from dlmdec.rng import new_rng
from dlmdec.samplers.kernels import AncestralUniform
from dlmdec.samplers.positions import All, ScheduledBernoulli
from dlmdec.samplers.schedules import Linear
from dlmdec.samplers.tokens import Argmax, Categorical
from dlmdec.state import DenoiseState, Step

from .denoiser import (
    Commit,
    CommitUnmasked,
    Denoiser,
    RenoiseUniform,
    Resample,
    UpdateStrategy,
)


class TestDenoiser:
    @pytest.mark.parametrize(
        ("strategy", "expected_mask"),
        [
            (Resample(), [True, False, True]),
            (Commit(), [False, False, False]),
        ],
    )
    def test_denoise(self, strategy: UpdateStrategy, expected_mask: list[bool]) -> None:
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

        actual = denoiser.denoise(state, logits, Step(0, 1), [])

        torch.testing.assert_close(actual.tokens, torch.tensor([[1, 0, 1]]))
        torch.testing.assert_close(actual.noise_mask, torch.tensor([expected_mask]))

        torch.testing.assert_close(state.tokens, torch.zeros_like(state.tokens))
        torch.testing.assert_close(
            state.noise_mask, torch.tensor([[True, False, True]])
        )

    def test_denoise_commit_unmasked(self) -> None:
        mask_id = 0
        state = DenoiseState(
            torch.tensor([[mask_id, mask_id]]),
            torch.tensor([[True, True]]),
        )
        logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        denoiser = Denoiser(Argmax(), All(), CommitUnmasked(mask_id))

        actual = denoiser.denoise(state, logits, Step(0, 2), [])

        torch.testing.assert_close(actual.noise_mask, torch.tensor([[True, False]]))

    def test_denoise_renoise_uniform(self, mocker: MockerFixture) -> None:
        state = DenoiseState(
            torch.tensor([[1, 2, 3]]),
            torch.tensor([[True, True, False]]),
        )
        logits = torch.zeros((1, 3, 8))
        logits[..., 6] = 1.0

        position_sampler = All()
        mocker.patch.object(
            position_sampler,
            "sample",
            return_value=torch.tensor([[True, False, False]]),
        )

        def draw_noise(
            row: torch.Tensor, vsz: int, *, generator: torch.Generator
        ) -> torch.Tensor:
            return row.fill_(7)

        mocker.patch.object(torch.Tensor, "random_", draw_noise)
        denoiser = Denoiser(Argmax(), position_sampler, RenoiseUniform())

        actual = denoiser.denoise(
            state, logits, Step(0, 2), [new_rng(0, logits.device)]
        )

        torch.testing.assert_close(actual.tokens, torch.tensor([[6, 7, 3]]))

    def test_denoise_masked_ancestral(self) -> None:
        num_steps = 4
        mask_id = 0
        tokens = torch.full((1, 32), mask_id, dtype=torch.long)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        logits = torch.tensor([-torch.inf, 0.0, 0.0]).expand(1, 32, 3)
        rng = new_rng(0, torch.device("cpu"))
        denoiser = Denoiser(
            Categorical(),
            ScheduledBernoulli(Linear()),
            Commit(),
        )

        for step in Step.iter(num_steps):
            state = denoiser.denoise(state, logits, step, [rng])

        assert (state.tokens != mask_id).all()

    def test_denoise_reverse_kernel(self, mocker: MockerFixture) -> None:
        state = DenoiseState(torch.tensor([[0]]), torch.tensor([[True]]))
        logits = torch.tensor([[[1.0, 0.0]]])
        kernel = AncestralUniform(Linear())
        token_sampler = Argmax()
        position_sampler = All()
        denoiser = Denoiser(
            token_sampler,
            position_sampler,
            Resample(),
            reverse_kernel=kernel,
        )
        kernel_logits = mocker.spy(kernel, "logits")
        token_sample = mocker.spy(token_sampler, "sample")
        pos_sample = mocker.spy(position_sampler, "sample")

        denoiser.denoise(state, logits, Step(0, 4), [])

        token_call = token_sample.call_args
        pos_call = pos_sample.call_args
        assert token_call is not None
        assert pos_call is not None

        token_logits, _ = token_call.args
        _, pos_logits, _, _, _ = pos_call.args
        torch.testing.assert_close(token_logits, kernel_logits.spy_return)
        torch.testing.assert_close(pos_logits, kernel_logits.spy_return)
