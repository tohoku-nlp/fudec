import torch
from pytest_mock import MockerFixture

from fudec.rng import new_rng
from fudec.samplers.kernels import AncestralUniform
from fudec.samplers.positions import All, ScheduledBernoulli
from fudec.samplers.schedules import Linear
from fudec.samplers.tokens import Argmax, Categorical
from fudec.samplers.updates import Commit, Resample
from fudec.state import DenoiseState, Step

from .denoiser import Denoiser


class TestDenoiser:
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
        strategy = Resample()
        denoiser = Denoiser(
            token_sampler,
            position_sampler,
            strategy,
            reverse_kernel=kernel,
        )
        kernel_logits = mocker.spy(kernel, "logits")
        token_sample = mocker.spy(token_sampler, "sample")
        pos_sample = mocker.spy(position_sampler, "sample")
        update = mocker.spy(strategy, "update")

        actual = denoiser.denoise(state, logits, Step(0, 4), [])

        token_call = token_sample.call_args
        pos_call = pos_sample.call_args
        assert token_call is not None
        assert pos_call is not None

        token_logits, _ = token_call.args
        _, pos_logits, _, _, _ = pos_call.args
        torch.testing.assert_close(token_logits, kernel_logits.spy_return)
        torch.testing.assert_close(pos_logits, kernel_logits.spy_return)
        update.assert_called_once_with(
            state,
            kernel_logits.spy_return,
            token_sample.spy_return,
            pos_sample.spy_return,
            [],
        )
        assert actual is update.spy_return
