import torch

from .state import DenoiseState


class TestDenoiseState:
    def test_select(self) -> None:
        tokens = torch.tensor([[1, 2], [3, 4], [5, 6]])
        noise_mask = torch.tensor([[True, False], [False, False], [False, True]])
        state = DenoiseState(tokens, noise_mask, 5)

        selected = state.select(torch.tensor([2, 0]))

        torch.testing.assert_close(selected.tokens, torch.tensor([[5, 6], [1, 2]]))
        torch.testing.assert_close(
            selected.noise_mask,
            torch.tensor([[False, True], [True, False]]),
        )
        assert selected.step == 5

        selected.tokens[0, 0] = 9
        selected.noise_mask[0, 1] = False

        assert state.tokens[2, 0].item() == 5
        assert state.noise_mask[2, 1].item()
