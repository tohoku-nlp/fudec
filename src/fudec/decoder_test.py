from dataclasses import replace

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor
from transformers import LogitsProcessorList

from fudec.denoiser import Denoiser
from fudec.models.base import Model
from fudec.models.diffusion_gemma import DiffusionGemma
from fudec.models.llada import Llada
from fudec.models.sumi import Sumi, SumiState
from fudec.profiler import Profiler
from fudec.rng import new_rng
from fudec.samplers.positions import (
    All,
    ConfidenceGainMax,
    ConfidenceProb,
    EntropyBound,
    PositionSampler,
    Random,
)
from fudec.samplers.tokens import Argmax, Categorical, TokenSampler
from fudec.samplers.topk import BalancedBlkLen, BalancedCeil, Fixed
from fudec.samplers.updates import Commit, CommitUnmasked, RenoiseUniform, Resample
from fudec.state import DenoiseState, Step
from fudec.stopping import And, MeanEntropy, Patience

from .decoder import DecoderDlm


class TestDecoderDlm:
    def test_decode_empty(self, mocker: MockerFixture) -> None:
        model = mocker.create_autospec(Model, instance=True)
        decoder = DecoderDlm(
            Denoiser(Argmax(), All(), Resample()), 3, 2, None, stopping_criterion=None
        )

        actual = decoder.decode([], model, [])

        assert actual == []
        assert model.mock_calls == []

    @pytest.mark.parametrize(
        ("max_new_tokens", "num_steps", "blk_len"),
        [(0, 1, None), (1, 0, None), (1, 1, 0)],
    )
    def test_post_init(
        self, max_new_tokens: int, num_steps: int, blk_len: int | None
    ) -> None:
        denoiser = Denoiser(Argmax(), All(), Resample())

        with pytest.raises(ValueError):
            DecoderDlm(
                denoiser, max_new_tokens, num_steps, blk_len, stopping_criterion=None
            )

    @pytest.fixture
    def batch_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[DecoderDlm, LogitsProcessorList]:
        def select_positions(
            state: DenoiseState,
            logits: Tensor,
            sampled_tokens: Tensor,
            step: Step,
            rngs: list[torch.Generator],
        ) -> Tensor:
            update_mask = state.noise_mask.clone()
            if step.index == 0:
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
        denoiser = Denoiser(Argmax(), positions, Commit())
        decoder = DecoderDlm(denoiser, 6, 4, 3, stopping_criterion=None)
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
        denoiser = Denoiser(Categorical(), All(), Resample())
        decoder = DecoderDlm(
            denoiser,
            5,
            4,
            blk_len,
            stopping_criterion=None,
            final_sampler=final_sampler,
        )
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

    @pytest.mark.parametrize(
        "position_sampler",
        [
            ConfidenceProb(BalancedBlkLen()),
            Random(BalancedBlkLen()),
        ],
        ids=["low_confidence", "random"],
    )
    @pytest.mark.parametrize(
        ("mask_first", "expected"),
        [(False, [5, 3, 1, 0]), (True, [5, 5, 3, 2])],
    )
    def test_decode_llada(
        self,
        model_llada: Llada,
        position_sampler: PositionSampler,
        mask_first: bool,
        expected: list[int],
    ) -> None:
        num_steps = 3
        mask_id = model_llada.mask_id
        blocked_ids = torch.tensor([mask_id, *model_llada.eos_ids])
        remaining: list[int] = []

        class RecordMasks:
            def __call__(
                self, input_ids: Tensor, scores: Tensor, cur_step: int
            ) -> Tensor:
                remaining.append(int((input_ids == mask_id).sum().item()))
                if mask_first and cur_step == num_steps:
                    logits = torch.full_like(scores, -torch.inf)
                    logits[..., mask_id] = 0
                    return logits
                return scores.index_fill(-1, blocked_ids, -torch.inf)

        denoiser = Denoiser(Argmax(), position_sampler, CommitUnmasked(mask_id))
        decoder = DecoderDlm(
            denoiser,
            max_new_tokens=5,
            num_steps=num_steps,
            blk_len=None,
            stopping_criterion=None,
        )
        inputs = [torch.tensor([4, 5])]
        rngs = [new_rng(0, torch.device("cpu"))]

        output = decoder.decode(
            inputs, model_llada, rngs, LogitsProcessorList([RecordMasks()])
        )[0]

        remaining.append(int((output == mask_id).sum().item()))
        assert remaining == expected

    def test_decode_llada_eos(self, model_llada: Llada) -> None:
        eos_id = model_llada.eos_ids[0]

        def force_eos(input_ids: Tensor, scores: Tensor) -> Tensor:
            logits = torch.full_like(scores, -torch.inf)
            logits[:, 0, 4] = 0
            logits[:, 1, eos_id] = 0
            logits[:, 2, 5] = 0
            return logits

        denoiser = Denoiser(
            Argmax(),
            ConfidenceProb(BalancedCeil()),
            CommitUnmasked(model_llada.mask_id),
        )
        decoder = DecoderDlm(
            denoiser,
            max_new_tokens=3,
            num_steps=1,
            blk_len=None,
            stopping_criterion=None,
        )
        inputs = [torch.tensor([6, 7])]
        rngs = [new_rng(0, torch.device("cpu"))]

        output = decoder.decode(
            inputs, model_llada, rngs, LogitsProcessorList([force_eos])
        )[0]

        torch.testing.assert_close(output, torch.tensor([4, eos_id]))

    def test_decode_llada_mask(self, model_llada: Llada) -> None:
        mask_id = model_llada.mask_id

        class ProposeTokens:
            def __call__(
                self, input_ids: Tensor, scores: Tensor, cur_step: int
            ) -> Tensor:
                logits = torch.full_like(scores, -torch.inf)
                logits[:, 0, mask_id if cur_step == 2 else 4] = 0
                logits[:, 1, 4:6] = 0
                return logits

        denoiser = Denoiser(Argmax(), ConfidenceProb(Fixed(1)), CommitUnmasked(mask_id))
        decoder = DecoderDlm(
            denoiser,
            max_new_tokens=2,
            num_steps=2,
            blk_len=None,
            stopping_criterion=None,
        )
        inputs = [torch.tensor([6, 7])]
        rngs = [new_rng(0, torch.device("cpu"))]

        output = decoder.decode(
            inputs, model_llada, rngs, LogitsProcessorList([ProposeTokens()])
        )[0]

        torch.testing.assert_close(output, torch.tensor([4, mask_id]))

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

    @pytest.mark.parametrize(
        ("final_sampler", "denoise_counts"),
        [(None, (4, 7)), (Argmax(), (2, 5))],
    )
    def test_decode_profile(
        self,
        model_sumi: Sumi,
        batch_setup: tuple[DecoderDlm, LogitsProcessorList],
        final_sampler: TokenSampler | None,
        denoise_counts: tuple[int, int],
    ) -> None:
        decoder, processor = batch_setup
        decoder = replace(decoder, num_steps=2, final_sampler=final_sampler)
        inputs = [
            torch.tensor([1, 4]),
            torch.tensor([1, 5, 6]),
            torch.tensor([1, 7, 8, 9]),
        ]
        rngs = [new_rng(i, torch.device("cpu")) for i in range(len(inputs))]

        with Profiler().profile() as profiler:
            decoder.decode(inputs, model_sumi, rngs, processor)

        assert {
            name: (stats.ncalls, stats.nitems)
            for name, stats in profiler.result().items()
        } == {
            "decode/total": (1, 3),
            "decode/model/new_state": (1, 3),
            "decode/block/total": (2, 5),
            "decode/block/denoise_step": denoise_counts,
            "decode/block/model/forward": (4, 7),
            "decode/block/model/commit": (2, 5),
        }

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

        denoiser = Denoiser(Argmax(), ConfidenceGainMax(Fixed(1)), Commit())
        decoder = DecoderDlm(
            denoiser, 3, 2, None, stopping_criterion=None, final_sampler=Argmax()
        )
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
        denoiser = Denoiser(Categorical(), All(), Resample())
        decoder = DecoderDlm(
            denoiser,
            3,
            num_steps,
            None,
            stopping_criterion=None,
            final_sampler=final_sampler,
        )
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
        denoiser = Denoiser(Argmax(), All(), Commit())
        decoder = DecoderDlm(
            denoiser, 3, 4, None, stopping_criterion=None, final_sampler=final_sampler
        )
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]

        decoder.decode(inputs, model_sumi, rngs)

        assert calls == 1

    def test_decode_commit_first(self, model_sumi: Sumi, mocker: MockerFixture) -> None:
        criterion = MeanEntropy(0.1)
        check = mocker.spy(criterion, "check")
        decoder = DecoderDlm(
            Denoiser(Argmax(), All(), Commit()),
            2,
            3,
            None,
            stopping_criterion=criterion,
            final_sampler=Argmax(),
        )
        rngs = [new_rng(0, torch.device("cpu"))]

        decoder.decode([torch.tensor([1, 4])], model_sumi, rngs)

        check.assert_not_called()

    def test_decode_stop(self, model_sumi: Sumi, mocker: MockerFixture) -> None:
        def force_logits(input_ids: Tensor, scores: Tensor) -> Tensor:
            logits = torch.zeros_like(scores)
            logits[:, 0, 3] = 10.0
            logits[:, 1, 4] = 1.0
            return logits

        denoiser = Denoiser(Argmax(), ConfidenceProb(Fixed(1)), Commit())
        final_sampler = Argmax()
        mocker.patch.object(
            final_sampler, "sample", return_value=torch.tensor([[5, 5]])
        )
        decoder = DecoderDlm(
            denoiser,
            2,
            3,
            None,
            stopping_criterion=MeanEntropy(float("inf")),
            final_sampler=final_sampler,
        )
        rngs = [new_rng(0, torch.device("cpu"))]
        processor = LogitsProcessorList([force_logits])

        actual = decoder.decode([torch.tensor([1, 4])], model_sumi, rngs, processor)

        torch.testing.assert_close(actual[0], torch.tensor([3, 5]))

    def test_decode_logits_processor_input_ids(self, model_llada: Llada) -> None:
        seen_ids: list[list[int]] = []
        mask_id = model_llada.mask_id

        def record_ids(input_ids: Tensor, scores: Tensor) -> Tensor:
            seen_ids.append(input_ids[0].tolist())
            logits = torch.zeros_like(scores)
            logits[..., 4] = 1
            logits[:, 0, 4] = 10
            return logits

        decoder = DecoderDlm(
            Denoiser(Argmax(), ConfidenceProb(Fixed(1)), Commit()),
            max_new_tokens=4,
            num_steps=2,
            blk_len=2,
            stopping_criterion=None,
        )
        decoder.decode(
            [torch.tensor([5, 6])],
            model_llada,
            [new_rng(0, torch.device("cpu"))],
            LogitsProcessorList([record_ids]),
        )

        assert seen_ids == [
            [mask_id, mask_id],
            [4, mask_id],
            [4, 4, mask_id, mask_id],
            [4, 4, 4, mask_id],
        ]

    def test_decode_diffusion_gemma(
        self, model_diffusion_gemma: DiffusionGemma
    ) -> None:
        class ForceLogits:
            def __call__(
                self, input_ids: Tensor, scores: Tensor, cur_step: int
            ) -> Tensor:
                logits = torch.full_like(scores, -torch.inf)
                logits[..., 3 if cur_step > 1 else 4] = 0.0
                return logits

        decoder = DecoderDlm(
            Denoiser(Categorical(), EntropyBound(0.1), RenoiseUniform()),
            max_new_tokens=8,
            num_steps=3,
            blk_len=4,
            stopping_criterion=And(Patience(1), MeanEntropy(0.005)),
            final_sampler=Argmax(),
        )
        rngs = [new_rng(0, torch.device("cpu"))]

        actual = decoder.decode(
            [torch.tensor([1, 4])],
            model_diffusion_gemma,
            rngs,
            LogitsProcessorList([ForceLogits()]),
        )

        torch.testing.assert_close(actual[0], torch.full((8,), 3))

    def test_decode_continue(
        self, model_sumi: Sumi, forward_calls: list[tuple[slice, list[int]]]
    ) -> None:
        decoder = DecoderDlm(
            Denoiser(Argmax(), All(), Resample()),
            2,
            3,
            None,
            stopping_criterion=MeanEntropy(0.0),
            final_sampler=Argmax(),
        )
        rngs = [new_rng(0, torch.device("cpu"))]

        decoder.decode([torch.tensor([1, 4])], model_sumi, rngs)

        assert len(forward_calls) == 3

    def test_decode_mixed(
        self,
        model_sumi: Sumi,
        forward_calls: list[tuple[slice, list[int]]],
        mocker: MockerFixture,
    ) -> None:
        def force_logits(input_ids: Tensor, scores: Tensor) -> Tensor:
            logits = torch.zeros_like(scores)
            if scores.shape[0] == 3:
                logits[0] = -torch.inf
                logits[0, :, 3] = 0.0
            return logits

        positions = All()
        mocker.patch.object(
            positions,
            "sample",
            return_value=torch.tensor([[True, False], [False, False], [True, True]]),
        )
        decoder = DecoderDlm(
            Denoiser(Argmax(), positions, Commit()),
            2,
            2,
            None,
            stopping_criterion=MeanEntropy(0.1),
            final_sampler=Argmax(),
        )
        inputs = [
            torch.tensor([1, 4]),
            torch.tensor([1, 5, 6]),
            torch.tensor([1, 7, 8, 9]),
        ]
        rngs = [new_rng(i, torch.device("cpu")) for i in range(len(inputs))]

        decoder.decode(inputs, model_sumi, rngs, LogitsProcessorList([force_logits]))

        assert [lengths for _, lengths in forward_calls] == [[2, 3, 4], [3]]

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

        denoiser = Denoiser(Argmax(), All(), Resample())
        decoder = DecoderDlm(denoiser, 3, 2, None, stopping_criterion=None)
        inputs = [torch.tensor([1, 4])]
        rngs = [new_rng(0, torch.device("cpu"))]

        with (
            model_sumi.model.base_model.register_forward_pre_hook(record_grad),
            torch.enable_grad(),
        ):
            decoder.decode(inputs, model_sumi, rngs)

        assert grad_modes and not any(grad_modes)
