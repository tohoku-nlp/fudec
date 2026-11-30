import pytest
import torch
from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
    EntropyBoundSampler,
    EntropyBoundSamplerConfig,
)

from dlmdec.rng import new_rng
from dlmdec.samplers import topk
from dlmdec.samplers.schedules import Linear
from dlmdec.state import DenoiseState, Step

from .positions import (
    All,
    ConfidenceGainMax,
    ConfidenceProb,
    EntropyBound,
    Random,
    ScheduledBernoulli,
)


class TestAll:
    def test_eligible_positions(self) -> None:
        bsz, blk_len, vsz = 2, 3, 4
        noise_mask = torch.tensor(
            [
                [True, False, True],
                [False, False, False],
            ]
        )
        state = DenoiseState(
            tokens=torch.zeros((bsz, blk_len), dtype=torch.long),
            noise_mask=noise_mask,
        )
        logits = torch.zeros((bsz, blk_len, vsz))
        sampled_tokens = torch.ones((bsz, blk_len), dtype=torch.long)

        actual = All().sample(state, logits, sampled_tokens, Step(0, 1), [])

        torch.testing.assert_close(actual, noise_mask)


class TestScheduledBernoulli:
    @pytest.mark.parametrize(
        ("index", "expected"),
        [(0, 1 / 4), (1, 1 / 3), (2, 1 / 2), (3, 1.0)],
    )
    def test_sample(self, index: int, expected: float) -> None:
        blk_len = 8192
        tokens = torch.zeros((1, blk_len), dtype=torch.long)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        logits = torch.zeros((1, blk_len, 2))
        rng = new_rng(0, torch.device("cpu"))

        actual = ScheduledBernoulli(Linear()).sample(
            state, logits, tokens, Step(index, 4), [rng]
        )

        assert actual.float().mean().item() == pytest.approx(expected, abs=0.03)

    def test_sample_final_step(self) -> None:
        tokens = torch.zeros((1, 4), dtype=torch.long)
        noise_mask = torch.tensor([[True, False, True, False]])
        state = DenoiseState(tokens, noise_mask)
        logits = torch.zeros((1, 4, 2))
        rng = new_rng(0, torch.device("cpu"))

        actual = ScheduledBernoulli(Linear()).sample(
            state, logits, tokens, Step(0, 1), [rng]
        )

        torch.testing.assert_close(actual, noise_mask)


class TestConfidenceGainMax:
    def test_selection(self) -> None:
        bsz, blk_len, vsz = 2, 4, 2
        probs = torch.tensor(
            [
                [0.95, 0.05],
                [0.10, 0.90],
                [0.20, 0.80],
                [0.40, 0.60],
            ]
        )
        logits = probs.log().expand(bsz, blk_len, vsz)
        state = DenoiseState(
            tokens=torch.zeros((bsz, blk_len), dtype=torch.long),
            noise_mask=torch.tensor(
                [
                    [True, False, True, True],
                    [False, True, False, False],
                ]
            ),
        )
        sampled_tokens = torch.ones((bsz, blk_len), dtype=torch.long)

        actual = ConfidenceGainMax(topk.Fixed(2)).sample(
            state, logits, sampled_tokens, Step(0, 1), []
        )

        expected = torch.tensor(
            [
                [False, False, True, True],
                [False, True, False, False],
            ]
        )
        torch.testing.assert_close(actual, expected)


class TestConfidenceProb:
    def test_sample(self) -> None:
        probs = torch.tensor([[[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]]])
        state = DenoiseState(
            torch.zeros((1, 3), dtype=torch.long), torch.ones((1, 3), dtype=torch.bool)
        )
        sampled_tokens = torch.tensor([[1, 0, 0]])

        actual = ConfidenceProb(topk.BalancedCeil()).sample(
            state, probs.log(), sampled_tokens, Step(1, 3), []
        )

        expected = torch.tensor([[False, True, True]])
        torch.testing.assert_close(actual, expected)


class TestEntropyBound:
    def test_sample(self) -> None:
        logits = torch.tensor([[[0.0, 0.0], [7.0, 0.0], [0.0, -torch.inf], [4.0, 0.0]]])
        tokens = torch.zeros((1, 4), dtype=torch.long)
        sampled_tokens = torch.ones_like(tokens)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        entropy_bound = 0.04

        official = EntropyBoundSampler(
            EntropyBoundSamplerConfig(entropy_bound),
            canvas_length=4,
            vocab_size=2,
            max_denoising_steps=1,
        )
        # Transformers uses dtype-specific tensor annotations for these inputs.
        # pyrefly: ignore [bad-argument-type]
        accepted = official.accept_canvas(tokens, sampled_tokens, logits, cur_step=1)
        expected = accepted == sampled_tokens

        actual = EntropyBound(entropy_bound).sample(
            state, logits, sampled_tokens, Step(0, 1), []
        )

        torch.testing.assert_close(actual, expected)

    def test_sample_noise_mask(self) -> None:
        logits = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]]])
        tokens = torch.zeros((1, 3), dtype=torch.long)
        state = DenoiseState(tokens, torch.tensor([[True, False, True]]))

        actual = EntropyBound(0.6).sample(state, logits, tokens, Step(0, 1), [])

        expected = torch.tensor([[True, False, True]])
        torch.testing.assert_close(actual, expected)


class TestRandom:
    def test_sample(self) -> None:
        tokens = torch.zeros((2, 5), dtype=torch.long)
        noise_mask = torch.tensor(
            [[True, False, True, True, True], [False, True, False, False, True]]
        )
        state = DenoiseState(tokens, noise_mask)
        logits = torch.zeros((2, 5, 2))
        device = torch.device("cpu")
        rngs = [new_rng(0, device), new_rng(1, device)]

        actual = Random(topk.BalancedCeil()).sample(
            state, logits, tokens, Step(0, 2), rngs
        )

        torch.testing.assert_close(actual.sum(dim=-1), torch.tensor([2, 1]))
        assert not (actual & ~noise_mask).any()

    def test_sample_batch_independence(self) -> None:
        tokens = torch.zeros((2, 16), dtype=torch.long)
        state = DenoiseState(tokens, torch.ones_like(tokens, dtype=torch.bool))
        logits = torch.zeros((2, 16, 2))
        step = Step(0, 1)
        device = torch.device("cpu")
        sampler = Random(topk.Fixed(4))

        batched = sampler.sample(
            state, logits, tokens, step, [new_rng(0, device), new_rng(1, device)]
        )
        single = sampler.sample(
            state.select(torch.tensor([1])),
            logits[1:],
            tokens[1:],
            step,
            [new_rng(1, device)],
        )

        torch.testing.assert_close(single, batched[1:])
