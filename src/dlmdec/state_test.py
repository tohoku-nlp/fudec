import pytest
import torch

from .state import DenoiseState, Step


class TestStep:
    def test_iter(self) -> None:
        assert list(Step.iter(3)) == [Step(0, 3), Step(1, 3), Step(2, 3)]

    @pytest.mark.parametrize(("index", "expected"), [(0, 5), (4, 1)])
    def test_remaining_steps(self, index: int, expected: int) -> None:
        assert Step(index, num_steps=5).remaining_steps() == expected

    @pytest.mark.parametrize(
        ("index", "num_steps", "expected"),
        [(0, 3, False), (2, 3, True), (0, 1, True)],
    )
    def test_is_final(self, index: int, num_steps: int, expected: bool) -> None:
        assert Step(index, num_steps).is_final() is expected


class TestDenoiseState:
    def test_select(self) -> None:
        tokens = torch.tensor([[1, 2], [3, 4], [5, 6]])
        noise_mask = torch.tensor([[True, False], [False, False], [False, True]])
        state = DenoiseState(tokens, noise_mask)

        selected = state.select(torch.tensor([2, 0]))

        torch.testing.assert_close(selected.tokens, torch.tensor([[5, 6], [1, 2]]))
        torch.testing.assert_close(
            selected.noise_mask,
            torch.tensor([[False, True], [True, False]]),
        )

        selected.tokens[0, 0] = 9
        selected.noise_mask[0, 1] = False

        assert state.tokens[2, 0].item() == 5
        assert state.noise_mask[2, 1].item()
