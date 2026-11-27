import pytest
import torch
from torch import Tensor

from dlmdec.samplers.schedules import Linear
from dlmdec.state import DenoiseState, Step

from .kernels import AncestralUniform


def _reference_probs(
    clean_probs: Tensor, tokens: Tensor, alpha_t: float, alpha_s: float
) -> Tensor:
    """Computes reverse probabilities using dense forward transition matrices."""
    vsz = clean_probs.shape[-1]
    copy = torch.eye(vsz)
    uniform = torch.full((vsz, vsz), 1 / vsz)
    rho = alpha_t / alpha_s

    clean_to_s = alpha_s * copy + (1 - alpha_s) * uniform
    s_to_t = rho * copy + (1 - rho) * uniform
    prior = clean_probs @ clean_to_s
    likelihood = s_to_t.T[tokens]
    weights = prior * likelihood
    return weights / weights.sum(dim=-1, keepdim=True)


class TestAncestralUniform:
    @pytest.mark.parametrize("index", [0, 1, 3])
    def test_logits(self, index: int) -> None:
        num_steps = 4
        clean_probs = torch.tensor([0.25, 0.75])
        tokens = torch.tensor([[0, 1]])
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        logits = clean_probs.log().expand(1, 2, 2)
        expected = _reference_probs(
            clean_probs, tokens, index / num_steps, (index + 1) / num_steps
        )

        actual = AncestralUniform(Linear()).logits(
            state, logits, Step(index, num_steps)
        )

        torch.testing.assert_close(actual.softmax(dim=-1), expected)

    def test_logits_same_noise_level(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def log_snr(step: int, num_steps: int) -> float:
            return 0.0

        schedule = Linear()
        monkeypatch.setattr(schedule, "log_snr", log_snr)
        state = DenoiseState(torch.tensor([[0]]), torch.tensor([[True]]))
        logits = torch.tensor([[[0.0, 4.0]]])

        actual = AncestralUniform(schedule).logits(state, logits, Step(0, 1))

        torch.testing.assert_close(actual.softmax(dim=-1), torch.tensor([[[1.0, 0.0]]]))
