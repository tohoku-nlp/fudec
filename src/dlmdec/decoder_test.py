import pytest
import torch
from torch import Tensor
from transformers import LogitsProcessorList

from dlmdec.denoiser import Denoiser, UpdateStrategy
from dlmdec.models.sumi import Sumi, SumiState
from dlmdec.rng import new_rng
from dlmdec.samplers.positions import All, ConfidenceGain
from dlmdec.samplers.tokens import Argmax, Categorical, TokenSampler
from dlmdec.state import DenoiseState

from .decoder import DecoderDlm


class TestDecoderDlm:
    @pytest.mark.parametrize(
        ("max_new_tokens", "num_steps", "blk_len"),
        [(0, 1, None), (1, 0, None), (1, 1, 0)],
    )
    def test_post_init(
        self, max_new_tokens: int, num_steps: int, blk_len: int | None
    ) -> None:
        denoiser = Denoiser(Argmax(), All(), UpdateStrategy.RESAMPLE)

        with pytest.raises(ValueError):
            DecoderDlm(denoiser, max_new_tokens, num_steps, blk_len)

    @pytest.fixture
    def batch_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[DecoderDlm, LogitsProcessorList]:
        def select_positions(
            state: DenoiseState,
            logits: Tensor,
            sampled_tokens: Tensor,
            rngs: list[torch.Generator],
        ) -> Tensor:
            update_mask = state.noise_mask.clone()
            if state.step == 0:
                update_mask[-1, 1:] = False
            return update_mask

        def force_eos(input_ids: Tensor, scores: Tensor) -> Tensor:
            logits = torch.full_like(scores, -torch.inf)
            logits[:, :, 3] = 0
            if scores.shape[0] == 3:
                logits[0, 1, 2] = 1
            return logits

        positions = All()
        monkeypatch.setattr(positions, "sample", select_positions)
        denoiser = Denoiser(Argmax(), positions, UpdateStrategy.COMMIT)
        decoder = DecoderDlm(denoiser, 6, 4, 3)
        processor = LogitsProcessorList([force_eos])

        return decoder, processor

    @pytest.fixture
    def forward_calls(
        self, model_sumi: Sumi, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[slice, list[int]]]:
        forward = model_sumi.forward
        calls: list[tuple[slice, list[int]]] = []

        def record_forward(
            tokens: Tensor, span: slice, state: SumiState
        ) -> tuple[Tensor, SumiState]:
            calls.append((span, state.attention_mask.sum(dim=-1).tolist()))
            return forward(tokens, span, state)

        monkeypatch.setattr(model_sumi, "forward", record_forward)
        return calls

    @pytest.mark.parametrize("blk_len", [None, 3])
    @pytest.mark.parametrize("final_sampler", [None, Argmax()])
    @torch.inference_mode()
    def test_decode(
        self, model_sumi: Sumi, blk_len: int | None, final_sampler: TokenSampler | None
    ) -> None:
        denoiser = Denoiser(Categorical(), All(), UpdateStrategy.RESAMPLE)
        decoder = DecoderDlm(denoiser, 5, 4, blk_len, final_sampler)
        inputs = [torch.tensor([1, 3, 4]), torch.tensor([1, 5])]
        device = torch.device("cpu")
        rngs = [new_rng(i, device) for i in range(len(inputs))]

        actual = decoder.decode(inputs, model_sumi, rngs)

        expected = []
        for i, tokens in enumerate(inputs):
            rng = new_rng(i, device)
            output = decoder.decode([tokens], model_sumi, [rng])
            expected.append(output[0])

        for tokens, expected_tokens in zip(actual, expected, strict=True):
            torch.testing.assert_close(tokens, expected_tokens)

    @torch.inference_mode()
    def test_decode_eos(
        self, model_sumi: Sumi, batch_setup: tuple[DecoderDlm, LogitsProcessorList]
    ) -> None:
        decoder, processor = batch_setup
        inputs = [
            torch.tensor([1, 4]),
            torch.tensor([1, 5, 6]),
            torch.tensor([1, 7, 8, 9]),
        ]
        device = torch.device("cpu")
        rngs = [new_rng(i, device) for i in range(len(inputs))]

        actual = decoder.decode(inputs, model_sumi, rngs, processor)

        expected = [
            torch.tensor([3, 2]),
            torch.tensor([3, 3, 3, 3, 3, 3]),
            torch.tensor([3, 3, 3, 3, 3, 3]),
        ]
        for tokens, expected_tokens in zip(actual, expected, strict=True):
            torch.testing.assert_close(tokens, expected_tokens)

    @torch.inference_mode()
    def test_decode_commit(self, model_sumi: Sumi) -> None:
        class PreferTokens:
            def __call__(
                self, input_ids: Tensor, scores: Tensor, cur_step: int
            ) -> Tensor:
                logits = torch.zeros_like(scores)
                if cur_step == 2:
                    logits[:, :, 4] = 1
                    logits[:, 0, 3] = 10
                else:
                    logits[:, :, 5] = 10
                return logits

        denoiser = Denoiser(Argmax(), ConfidenceGain(1), UpdateStrategy.COMMIT)
        decoder = DecoderDlm(denoiser, 3, 2, None, Argmax())
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]
        processor = LogitsProcessorList([PreferTokens()])

        actual = decoder.decode(inputs, model_sumi, rngs, processor)

        torch.testing.assert_close(actual[0], torch.tensor([3, 5, 5]))

    @pytest.mark.parametrize("num_steps", [1, 3])
    @pytest.mark.parametrize("final_sampler", [None, Argmax()])
    @torch.inference_mode()
    def test_decode_steps(
        self,
        model_sumi: Sumi,
        monkeypatch: pytest.MonkeyPatch,
        num_steps: int,
        final_sampler: TokenSampler | None,
    ) -> None:
        forward = model_sumi.forward
        calls = 0

        def count_forward(
            tokens: Tensor, span: slice, state: SumiState
        ) -> tuple[Tensor, SumiState]:
            nonlocal calls
            calls += 1
            return forward(tokens, span, state)

        monkeypatch.setattr(model_sumi, "forward", count_forward)
        denoiser = Denoiser(Categorical(), All(), UpdateStrategy.RESAMPLE)
        decoder = DecoderDlm(denoiser, 3, num_steps, None, final_sampler)
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]

        decoder.decode(inputs, model_sumi, rngs)

        assert calls == num_steps

    @pytest.mark.parametrize("final_sampler", [None, Argmax()])
    @torch.inference_mode()
    def test_decode_early_stop(
        self,
        model_sumi: Sumi,
        monkeypatch: pytest.MonkeyPatch,
        final_sampler: TokenSampler | None,
    ) -> None:
        forward = model_sumi.forward
        calls = 0

        def count_forward(
            tokens: Tensor, span: slice, state: SumiState
        ) -> tuple[Tensor, SumiState]:
            nonlocal calls
            calls += 1
            return forward(tokens, span, state)

        monkeypatch.setattr(model_sumi, "forward", count_forward)
        denoiser = Denoiser(Argmax(), All(), UpdateStrategy.COMMIT)
        decoder = DecoderDlm(denoiser, 3, 4, None, final_sampler)
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]

        decoder.decode(inputs, model_sumi, rngs)

        assert calls == 1

    @torch.inference_mode()
    def test_decode_batch_shrink(
        self,
        model_sumi: Sumi,
        batch_setup: tuple[DecoderDlm, LogitsProcessorList],
        forward_calls: list[tuple[slice, list[int]]],
    ) -> None:
        decoder, processor = batch_setup
        inputs = [
            torch.tensor([1, 4]),
            torch.tensor([1, 5, 6]),
            torch.tensor([1, 7, 8, 9]),
        ]
        device = torch.device("cpu")
        rngs = [new_rng(i, device) for i in range(len(inputs))]

        decoder.decode(inputs, model_sumi, rngs, processor)

        actual = [lengths for span, lengths in forward_calls if span == slice(0, 3)]
        assert actual == [[2, 3, 4], [4]]

    @torch.inference_mode()
    def test_decode_next_block(
        self,
        model_sumi: Sumi,
        batch_setup: tuple[DecoderDlm, LogitsProcessorList],
        forward_calls: list[tuple[slice, list[int]]],
    ) -> None:
        decoder, processor = batch_setup
        inputs = [
            torch.tensor([1, 4]),
            torch.tensor([1, 5, 6]),
            torch.tensor([1, 7, 8, 9]),
        ]
        device = torch.device("cpu")
        rngs = [new_rng(i, device) for i in range(len(inputs))]

        decoder.decode(inputs, model_sumi, rngs, processor)

        actual = [lengths for span, lengths in forward_calls if span == slice(3, 6)]
        assert actual == [[6, 7], [7]]

    def test_decode_no_grad(self, model_sumi: Sumi) -> None:
        grad_modes: list[bool] = []

        def record_grad(module: torch.nn.Module, args: tuple[object, ...]) -> None:
            grad_modes.append(torch.is_grad_enabled())

        denoiser = Denoiser(Argmax(), All(), UpdateStrategy.RESAMPLE)
        decoder = DecoderDlm(denoiser, 3, 2, None)
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]

        with (
            model_sumi.model.base_model.register_forward_pre_hook(record_grad),
            torch.enable_grad(),
        ):
            decoder.decode(inputs, model_sumi, rngs)

        assert grad_modes and not any(grad_modes)
