import torch

from dlmdec.rng import new_rng
from dlmdec.state import DenoiseState

from .tokens import Argmax, Categorical


class TestArgmax:
    def test_highest_logit(self) -> None:
        logits = torch.tensor(
            [
                [[0.0, 2.0, 1.0], [-1.0, -3.0, -2.0]],
                [[1.0, 0.0, 4.0], [0.0, 5.0, 2.0]],
            ]
        )
        state = DenoiseState(
            tokens=torch.zeros((2, 2), dtype=torch.long),
            noise_mask=torch.ones((2, 2), dtype=torch.bool),
        )

        actual = Argmax().sample(state, logits, [])

        expected = torch.tensor([[1, 0], [2, 1]])
        torch.testing.assert_close(actual, expected)


class TestCategorical:
    def test_distribution(self) -> None:
        blk_len = 10_000
        logits = torch.tensor([1.0, 3.0]).log().expand(1, blk_len, 2)
        state = DenoiseState(
            tokens=torch.zeros((1, blk_len), dtype=torch.long),
            noise_mask=torch.ones((1, blk_len), dtype=torch.bool),
        )
        sampler = Categorical(temperature=0.5)
        device = torch.device("cpu")
        rngs = [new_rng(0, device)]

        actual = sampler.sample(state, logits, rngs)

        # Temperature 0.5 changes the weights from [1, 3] to [1, 9].
        frequencies = torch.bincount(actual.flatten(), minlength=2) / blk_len
        expected = torch.tensor([0.1, 0.9])
        torch.testing.assert_close(frequencies, expected, atol=0.02, rtol=0)

    def test_batch_independence(self) -> None:
        logits = torch.zeros((2, 64, 3))
        state = DenoiseState(
            tokens=torch.zeros((2, 64), dtype=torch.long),
            noise_mask=torch.ones((2, 64), dtype=torch.bool),
        )
        sampler = Categorical()
        device = torch.device("cpu")
        rngs = [new_rng(0, device), new_rng(1, device)]
        batched = sampler.sample(state, logits, rngs)

        single_state = DenoiseState(
            tokens=state.tokens[1:],
            noise_mask=state.noise_mask[1:],
        )
        single_rngs = [new_rng(1, device)]
        single = sampler.sample(single_state, logits[1:], single_rngs)

        torch.testing.assert_close(single, batched[1:])
