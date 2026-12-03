import torch

from dlmdec.state import Step

from .topk import (
    BalancedBlkLen,
    BalancedCeil,
    BalancedCeilThreshold,
    Fixed,
    Threshold,
    topk_mask,
)


class TestFixed:
    def test_decide(self) -> None:
        noise_mask = torch.tensor([[True, True, True], [False, True, False]])
        scores = torch.zeros(noise_mask.shape)

        actual = Fixed(2).decide(scores, noise_mask, Step(0, 3))

        torch.testing.assert_close(actual, torch.tensor([2, 2]))


class TestBalancedBlkLen:
    def test_decide(self) -> None:
        noise_mask = torch.ones((1, 5), dtype=torch.bool)
        scores = torch.zeros(noise_mask.shape)
        policy = BalancedBlkLen()

        actual = [
            policy.decide(scores, noise_mask, step).item() for step in Step.iter(3)
        ]

        assert actual == [2, 2, 1]


class TestBalancedCeil:
    def test_decide(self) -> None:
        noise_mask = torch.tensor(
            [[True, True, True, True], [True, False, True, False]]
        )
        scores = torch.zeros(noise_mask.shape)

        actual = BalancedCeil().decide(scores, noise_mask, Step(0, 3))

        torch.testing.assert_close(actual, torch.tensor([2, 1]))


class TestBalancedCeilThreshold:
    def test_decide(self) -> None:
        scores = torch.tensor(
            [
                [0.9, 0.75, 0.75, 0.2, 0.1, 0.0],
                [0.9, 0.2, 0.1, 0.0, 0.99, 0.98],
            ]
        )
        noise_mask = torch.tensor(
            [
                [True, True, True, True, True, True],
                [True, True, True, True, False, False],
            ]
        )

        actual = BalancedCeilThreshold(0.75).decide(scores, noise_mask, Step(0, 3))

        torch.testing.assert_close(actual, torch.tensor([3, 2]))


class TestThreshold:
    def test_decide(self) -> None:
        scores = torch.tensor([[0.9, 0.8, 0.75, 0.99, 0.2]])
        noise_mask = torch.tensor([[True, True, True, False, True]])

        actual = Threshold(0.75).decide(scores, noise_mask, Step(2, 3))

        torch.testing.assert_close(actual, torch.tensor([2]))

    def test_decide_without_scores_above_threshold(self) -> None:
        scores = torch.tensor([[0.3, 0.5, 0.75, 0.99]])
        noise_mask = torch.tensor([[True, True, True, False]])

        actual = Threshold(0.75).decide(scores, noise_mask, Step(0, 4))

        torch.testing.assert_close(actual, torch.tensor([1]))


def test_topk_mask() -> None:
    scores = torch.tensor([[0.2, 0.9, 0.6, 0.8], [0.9, 0.5, 0.8, 0.3]])
    noise_mask = torch.tensor([[True, False, True, True], [False, True, True, False]])

    actual = topk_mask(scores, noise_mask, torch.tensor([2, 1]))

    expected = torch.tensor([[False, False, True, True], [False, False, True, False]])
    torch.testing.assert_close(actual, expected)


def test_topk_mask_neg_inf() -> None:
    scores = torch.tensor([[-torch.inf, -torch.inf]])
    noise_mask = torch.tensor([[False, True]])

    actual = topk_mask(scores, noise_mask, torch.tensor([1]))

    torch.testing.assert_close(actual, noise_mask)
