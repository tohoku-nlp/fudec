import pytest
import torch
from transformers import DynamicCache

from .diffusion_gemma import DiffusionGemma, DiffusionGemmaState


class TestDiffusionGemmaState:
    @pytest.fixture
    def state(self) -> DiffusionGemmaState:
        keys = torch.arange(15, dtype=torch.float32).reshape(3, 1, 5, 1)
        values = keys + 100
        cache = DynamicCache(
            [(keys, values), (keys + 200, values + 200, torch.tensor(3))]
        )
        attention_mask = torch.arange(5) >= torch.arange(3).unsqueeze(-1)
        logits = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
        return DiffusionGemmaState(cache, attention_mask, logits)

    def test_select(self, state: DiffusionGemmaState) -> None:
        indices = torch.tensor([1])

        selected = state.select(indices)

        torch.testing.assert_close(selected.attention_mask, state.attention_mask[1:2])
        assert state.self_conditioning_logits is not None
        torch.testing.assert_close(
            selected.self_conditioning_logits, state.self_conditioning_logits[1:2]
        )
        for (keys, values, _), (selected_keys, selected_values, _) in zip(
            state.cache, selected.cache, strict=True
        ):
            torch.testing.assert_close(selected_keys, keys[1:2])
            torch.testing.assert_close(selected_values, values[1:2])

    def test_select_preserves_cache(self, state: DiffusionGemmaState) -> None:
        expected = [(keys.clone(), values.clone()) for keys, values, _ in state.cache]

        state.select(torch.tensor([1]))

        for (keys, values, _), (expected_keys, expected_values) in zip(
            state.cache, expected, strict=True
        ):
            torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)

    def test_select_cache_length(self, state: DiffusionGemmaState) -> None:
        selected = state.select(torch.tensor([1]))

        assert (
            selected.cache.get_seq_length(layer_idx=1) == state.attention_mask.shape[-1]
        )


class TestDiffusionGemma:
    @torch.no_grad()
    def test_new_state(self, model_diffusion_gemma: DiffusionGemma) -> None:
        inputs = [torch.tensor([2, 0, 4, 5]), torch.tensor([2, 6])]
        state = model_diffusion_gemma.new_state(inputs)

        tokens = torch.tensor([[2, 0, 4, 5], [0, 0, 2, 6]])
        attention_mask = torch.tensor(
            [[True, True, True, True], [False, False, True, True]]
        )
        position_ids = torch.arange(tokens.shape[1]).unsqueeze(0)
        expected = DynamicCache(
            config=model_diffusion_gemma.model.config.get_text_config()
        )
        encoder = model_diffusion_gemma.model.model.encoder
        mask_mapping = encoder.create_masks_for_generate(
            model_diffusion_gemma.model.config,
            torch.empty((*tokens.shape, 0), dtype=model_diffusion_gemma.model.dtype),
            attention_mask,
            expected,
            position_ids,
        )
        encoder(
            input_ids=tokens,
            attention_mask=mask_mapping,
            position_ids=position_ids,
            past_key_values=expected,
        )

        for (keys, values, _), (expected_keys, expected_values, _) in zip(
            state.cache, expected, strict=True
        ):
            torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)

    @torch.no_grad()
    def test_new_state_attention_mask(
        self, model_diffusion_gemma: DiffusionGemma
    ) -> None:
        state = model_diffusion_gemma.new_state(
            [torch.tensor([2, 0, 4]), torch.tensor([2])]
        )

        expected = torch.tensor([[True, True, True], [False, False, True]])
        torch.testing.assert_close(state.attention_mask, expected)

    @pytest.fixture
    @torch.no_grad()
    def state(self, model_diffusion_gemma: DiffusionGemma) -> DiffusionGemmaState:
        return model_diffusion_gemma.new_state(
            [torch.tensor([2, 3, 4, 5, 6]), torch.tensor([2, 7])]
        )

    @pytest.mark.parametrize(("self_conditioning",), [(False,), (True,)])
    @torch.no_grad()
    def test_forward(
        self,
        model_diffusion_gemma: DiffusionGemma,
        state: DiffusionGemmaState,
        self_conditioning: bool,
    ) -> None:
        tokens = torch.arange(8, 24).reshape(2, 8)
        span = slice(0, 4)
        if self_conditioning:
            state.self_conditioning_logits = (
                torch.arange(2 * 4 * 32, dtype=torch.float32).reshape(2, 4, 32) / 32
            )

        hf_model = model_diffusion_gemma.model
        blk_tokens = tokens[:, span]
        attention_mask = torch.nn.functional.pad(
            state.attention_mask, (0, 4), value=True
        )
        mask_mapping = hf_model.model.decoder.create_diffusion_decoder_attention_mask(
            config=hf_model.config,
            inputs_embeds=blk_tokens.unsqueeze(-1),
            past_key_values=state.cache,
            decoder_attention_mask=attention_mask,
        )
        expected = hf_model(
            decoder_input_ids=blk_tokens,
            decoder_attention_mask=mask_mapping,
            decoder_position_ids=torch.arange(5, 9, dtype=torch.int32).unsqueeze(0),
            past_key_values=state.cache,
            self_conditioning_logits=state.self_conditioning_logits,
        ).logits

        actual, _ = model_diffusion_gemma.forward(tokens, span, state)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_forward_cache(
        self, model_diffusion_gemma: DiffusionGemma, state: DiffusionGemmaState
    ) -> None:
        expected = [(keys.clone(), values.clone()) for keys, values, _ in state.cache]
        lengths = [
            state.cache.get_seq_length(i) for i in range(len(state.cache.layers))
        ]

        _, actual = model_diffusion_gemma.forward(
            torch.arange(8, 16).reshape(2, 4), slice(0, 4), state
        )

        assert actual.cache is state.cache
        assert [
            actual.cache.get_seq_length(i) for i in range(len(actual.cache.layers))
        ] == lengths
        for (keys, values, _), (expected_keys, expected_values) in zip(
            actual.cache, expected, strict=True
        ):
            torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)

    @torch.no_grad()
    def test_forward_attention_mask(
        self, model_diffusion_gemma: DiffusionGemma, state: DiffusionGemmaState
    ) -> None:
        expected = state.attention_mask.clone()

        _, actual = model_diffusion_gemma.forward(
            torch.arange(8, 16).reshape(2, 4), slice(0, 4), state
        )

        torch.testing.assert_close(actual.attention_mask, expected)
        torch.testing.assert_close(state.attention_mask, expected)

    def test_condition(
        self, model_diffusion_gemma: DiffusionGemma, state: DiffusionGemmaState
    ) -> None:
        logits = torch.arange(256, dtype=torch.float64).reshape(2, 4, 32) / 32

        conditioned = model_diffusion_gemma.condition(logits, state)

        torch.testing.assert_close(conditioned.self_conditioning_logits, logits.float())

    @torch.no_grad()
    def test_commit(self, model_diffusion_gemma: DiffusionGemma) -> None:
        inputs = [torch.tensor([2, 3, 4, 5, 6]), torch.tensor([2, 7])]
        state = model_diffusion_gemma.new_state(inputs)
        expected = model_diffusion_gemma.new_state(inputs)
        blk_tokens = torch.arange(8, 16).reshape(2, 4)

        hf = model_diffusion_gemma.model
        encoder = hf.model.encoder
        position_ids = torch.arange(5, 9, dtype=torch.int32).unsqueeze(0)
        mask = encoder.create_masks_for_generate(
            config=hf.config,
            inputs_embeds=torch.empty((2, 4, 0), dtype=hf.dtype),
            attention_mask=torch.nn.functional.pad(
                expected.attention_mask, (0, 4), value=True
            ),
            past_key_values=expected.cache,
            position_ids=position_ids,
        )
        encoder(
            input_ids=blk_tokens,
            attention_mask=mask,
            position_ids=position_ids,
            past_key_values=expected.cache,
        )

        actual = model_diffusion_gemma.commit(blk_tokens, state)

        for layer_idx, ((k, v, _), (expected_k, expected_v, _)) in enumerate(
            zip(actual.cache, expected.cache, strict=True)
        ):
            assert actual.cache.get_seq_length(layer_idx) == 9
            torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(v, expected_v, rtol=0, atol=0)

    @torch.no_grad()
    def test_commit_attention_mask(
        self, model_diffusion_gemma: DiffusionGemma, state: DiffusionGemmaState
    ) -> None:
        actual = model_diffusion_gemma.commit(torch.arange(8, 16).reshape(2, 4), state)

        expected = torch.nn.functional.pad(state.attention_mask, (0, 4), value=True)
        torch.testing.assert_close(actual.attention_mask, expected)

    @torch.no_grad()
    def test_commit_self_conditioning(
        self, model_diffusion_gemma: DiffusionGemma, state: DiffusionGemmaState
    ) -> None:
        conditioned = model_diffusion_gemma.condition(torch.zeros(2, 4, 32), state)

        actual = model_diffusion_gemma.commit(
            torch.arange(8, 16).reshape(2, 4), conditioned
        )

        assert actual.self_conditioning_logits is None
