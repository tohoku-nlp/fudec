import pytest
import torch

from .stopping import And, AndHistory, MeanEntropy, NoHistory, Patience, PatienceHistory


class TestAnd:
    def test_new_history(self) -> None:
        history = And(Patience(1), MeanEntropy(0.5)).new_history()

        assert history.left.previous is None
        assert isinstance(history.right, NoHistory)

    def test_check(self) -> None:
        criterion = And(MeanEntropy(0.5), Patience(1))
        first = torch.zeros((3, 1, 2))
        second = torch.tensor([[[2.0, 0.0]], [[0.0, 2.0]], [[0.0, 0.0]]])
        _, history = criterion.check(first, criterion.new_history())

        stop_mask, _ = criterion.check(second, history)

        assert torch.equal(stop_mask, torch.tensor([True, False, False]))

    def test_check_updates_history(self) -> None:
        criterion = And(Patience(2), Patience(1))
        argmax_ids = torch.tensor([[0]])
        history = AndHistory(
            PatienceHistory((argmax_ids, torch.tensor([0]))),
            PatienceHistory((argmax_ids, torch.tensor([1]))),
        )
        logits = torch.tensor([[[2.0, 0.0]]])

        _, updated = criterion.check(logits, history)

        assert updated.left.previous is not None
        assert updated.right.previous is not None
        _, left_match_steps = updated.left.previous
        _, right_match_steps = updated.right.previous
        assert left_match_steps.tolist() == [1]
        assert right_match_steps.tolist() == [2]


class TestAndHistory:
    def test_select(self) -> None:
        left = PatienceHistory((torch.tensor([[0], [1], [2]]), torch.tensor([0, 1, 2])))
        right = PatienceHistory(
            (torch.tensor([[3], [4], [5]]), torch.tensor([3, 4, 5]))
        )

        selected = AndHistory(left, right).select(torch.tensor([2, 0]))

        torch.testing.assert_close(
            selected.left.previous, (torch.tensor([[2], [0]]), torch.tensor([2, 0]))
        )
        torch.testing.assert_close(
            selected.right.previous, (torch.tensor([[5], [3]]), torch.tensor([5, 3]))
        )


class TestPatience:
    @pytest.mark.parametrize("patience", [0, -1])
    def test_post_init(self, patience: int) -> None:
        with pytest.raises(ValueError):
            Patience(patience)

    def test_new_history(self) -> None:
        history = Patience(1).new_history()

        assert history.previous is None

    @pytest.mark.parametrize(
        ("patience", "expected"),
        [
            (1, [False, True, False, True, True]),
            (2, [False, False, False, False, True]),
        ],
    )
    def test_check(self, patience: int, expected: list[bool]) -> None:
        criterion = Patience(patience)
        history = criterion.new_history()
        first = torch.tensor([[[2.0, 0.0], [2.0, 0.0]]])
        changed = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])

        stop_masks = []
        for logits in (first, first, changed, changed, changed):
            stop_mask, history = criterion.check(logits, history)
            stop_masks.append(stop_mask)

        assert torch.equal(torch.cat(stop_masks), torch.tensor(expected))


class TestPatienceHistory:
    def test_select(self) -> None:
        history = PatienceHistory(None)

        selected = history.select(torch.tensor([0]))

        assert selected.previous is None


class TestMeanEntropy:
    def test_new_history(self) -> None:
        history = MeanEntropy(0.5).new_history()

        assert isinstance(history, NoHistory)

    def test_check(self) -> None:
        criterion = MeanEntropy(0.5)
        logits = torch.tensor(
            [
                # Entropies are 0 and log(2), with a mean of about 0.347.
                [[0.0, -torch.inf], [0.0, 0.0]],
                # Both entropies are log(2), with a mean of about 0.693.
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        )

        stop_mask, _ = criterion.check(logits, criterion.new_history())

        assert torch.equal(stop_mask, torch.tensor([True, False]))

    def test_check_at_threshold(self) -> None:
        criterion = MeanEntropy(0.0)
        # The only possible token has probability 1, so the entropy is 0.
        logits = torch.tensor([[[0.0, -torch.inf]]])

        stop_mask, _ = criterion.check(logits, criterion.new_history())

        assert torch.equal(stop_mask, torch.tensor([False]))


class TestNoHistory:
    def test_select(self) -> None:
        history = NoHistory()

        assert history.select(torch.tensor([0])) is history
