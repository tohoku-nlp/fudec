import torch
from transformers import LogitsProcessorList, SuppressTokensLogitsProcessor

from .logits_processors import (
    BiasThinkEnd,
    PenaltyFrequency,
    PenaltyLength,
    PenaltyPresence,
    PenaltyRepetition,
    linear_position_bias,
    seen_mask,
)


def test_seen_mask() -> None:
    input_ids = torch.tensor([[1, 1, 2, 0], [2, 3, 1, 0]])
    scores = torch.zeros((2, 2, 4))

    actual = seen_mask(input_ids, scores)

    expected = torch.tensor([[False, True, False, False], [False, False, True, True]])
    torch.testing.assert_close(actual, expected)


class TestPenaltyPresence:
    def test_call(self) -> None:
        input_ids = torch.tensor([[1, 1, 3, 2, 2], [2, 3, 2, 1, 0]])
        scores = torch.zeros((2, 2, 4))

        actual = PenaltyPresence(0.9)(input_ids, scores)

        expected = torch.tensor(
            [
                [[0.0, -0.9, 0.0, -0.9], [0.0, -0.9, 0.0, -0.9]],
                [[0.0, 0.0, -0.9, -0.9], [0.0, 0.0, -0.9, -0.9]],
            ]
        )
        torch.testing.assert_close(actual, expected)

    def test_call_without_committed_tokens(self) -> None:
        input_ids = torch.tensor([[1, 2]])
        scores = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)

        actual = PenaltyPresence(0.9)(input_ids, scores)

        torch.testing.assert_close(actual, scores)

    def test_call_in_logits_processor_list(self) -> None:
        input_ids = torch.tensor([[1, 0, 0]])
        scores = torch.zeros((1, 2, 3))
        processors = LogitsProcessorList([SuppressTokensLogitsProcessor([0])])
        processors.append(PenaltyPresence(0.9))

        actual = processors(input_ids, scores, cur_step=2)

        expected = torch.tensor([[[-torch.inf, -0.9, 0.0], [-torch.inf, -0.9, 0.0]]])
        torch.testing.assert_close(actual, expected)


class TestPenaltyFrequency:
    def test_call(self) -> None:
        input_ids = torch.tensor([[1, 1, 3, 2, 2], [2, 3, 2, 1, 0]])
        scores = torch.zeros((2, 2, 4))

        actual = PenaltyFrequency(0.5)(input_ids, scores)

        expected = torch.tensor(
            [
                [[0.0, -1.0, 0.0, -0.5], [0.0, -1.0, 0.0, -0.5]],
                [[0.0, 0.0, -1.0, -0.5], [0.0, 0.0, -1.0, -0.5]],
            ]
        )
        torch.testing.assert_close(actual, expected)

    def test_call_without_committed_tokens(self) -> None:
        input_ids = torch.tensor([[1, 2]])
        scores = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)

        actual = PenaltyFrequency(0.5)(input_ids, scores)

        torch.testing.assert_close(actual, scores)


class TestPenaltyRepetition:
    def test_call(self) -> None:
        input_ids = torch.tensor([[1, 2, 3, 0]])
        scores = torch.tensor([[[1.0, 4.0, -2.0, 6.0], [1.0, -2.0, 4.0, 6.0]]])

        actual = PenaltyRepetition(2.0)(input_ids, scores)

        expected = torch.tensor([[[1.0, 2.0, -4.0, 6.0], [1.0, -4.0, 2.0, 6.0]]])
        torch.testing.assert_close(actual, expected)

    def test_call_after_presence(self) -> None:
        input_ids = torch.tensor([[1, 0]])
        scores = torch.tensor([[[0.0, 0.5]]])
        processors = LogitsProcessorList(
            [PenaltyPresence(0.75), PenaltyRepetition(2.0)]
        )

        actual = processors(input_ids, scores, cur_step=2)

        torch.testing.assert_close(actual, torch.tensor([[[0.0, -0.5]]]))


class TestPenaltyLength:
    def test_call(self) -> None:
        input_ids = torch.tensor([[1, 2, 0, 0, 0, 0, 0]])
        scores = torch.ones((1, 5, 4))

        actual = PenaltyLength(stop_ids=[1, 3], strength=6.0, start=4, window=2)(
            input_ids, scores
        )

        expected = torch.tensor(
            [
                [
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 4.0, 1.0, 4.0],
                    [1.0, 7.0, 1.0, 7.0],
                    [1.0, 7.0, 1.0, 7.0],
                ]
            ]
        )
        torch.testing.assert_close(actual, expected)


def test_linear_position_bias() -> None:
    input_ids = torch.tensor([[1, 1, 0, 0, 0, 0, 0]])
    scores = torch.zeros((1, 5, 3))

    actual = linear_position_bias(input_ids, scores, start=4, window=2, strength=6.0)

    torch.testing.assert_close(actual, torch.tensor([0.0, 0.0, 3.0, 6.0, 6.0]))


class TestBiasThinkEnd:
    def test_call(self) -> None:
        input_ids = torch.tensor([[1, 0, 0]])
        scores = torch.zeros((1, 2, 3))

        actual = BiasThinkEnd(token_id=2, mask_id=0, strength=4.0, start=1, window=2)(
            input_ids, scores
        )

        expected = torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]])
        torch.testing.assert_close(actual, expected)

    def test_call_with_visible_marker(self) -> None:
        input_ids = torch.tensor([[2, 0, 0], [1, 2, 0], [1, 0, 0]])
        scores = torch.zeros((3, 2, 3))

        actual = BiasThinkEnd(token_id=2, mask_id=0, strength=4.0, start=1, window=2)(
            input_ids, scores
        )

        expected = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]],
            ]
        )
        torch.testing.assert_close(actual, expected)
