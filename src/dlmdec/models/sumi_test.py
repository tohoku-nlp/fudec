import torch
from transformers import DynamicCache

from dlmdec.rng import new_rng

from .sumi import Sumi, SumiState


class TestSumiState:
    def test_select(self) -> None:
        keys = torch.arange(12, dtype=torch.float32).reshape(3, 1, 2, 2)
        values = keys + 100
        data = [(keys, values), (keys + 200, values + 200)]
        attention_mask = torch.tensor([[False, True], [True, False], [True, True]])
        state = SumiState(DynamicCache(data), attention_mask)

        selected = state.select(torch.tensor([2, 0]))

        expected_mask = torch.tensor([[True, True], [False, True]])
        torch.testing.assert_close(selected.attention_mask, expected_mask)

        for (actual_keys, actual_values, _), (keys, values) in zip(
            selected.cache, data, strict=True
        ):
            torch.testing.assert_close(actual_keys, keys[[2, 0]])
            torch.testing.assert_close(actual_values, values[[2, 0]])


class TestSumi:
    def test_sample_noise(self, model_sumi: Sumi) -> None:
        device = torch.device("cpu")
        rng = new_rng(0, device)

        actual = model_sumi.sample_noise(8, rng)

        rng = new_rng(0, device)
        expected = model_sumi.sample_noise(8, rng)
        torch.testing.assert_close(actual, expected)

    @torch.inference_mode()
    def test_new_state(self, model_sumi: Sumi) -> None:
        inputs = [torch.tensor([1, 3, 4]), torch.tensor([1, 5])]

        state = model_sumi.new_state(inputs)

        tokens = torch.tensor([[1, 3, 4], [0, 1, 5]])
        attention_mask = torch.tensor([[True, True, True], [False, True, True]])
        position_ids = torch.tensor([[0, 1, 2], [0, 0, 1]])
        expected_cache = DynamicCache(config=model_sumi.model.config)
        model_sumi.model(
            input_ids=tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=expected_cache,
            use_cache=True,
        )

        torch.testing.assert_close(state.attention_mask, attention_mask)
        for (actual_keys, actual_values, _), (expected_keys, expected_values, _) in zip(
            state.cache, expected_cache, strict=True
        ):
            torch.testing.assert_close(actual_keys, expected_keys)
            torch.testing.assert_close(actual_values, expected_values)

    @torch.inference_mode()
    def test_forward(self, model_sumi: Sumi) -> None:
        inputs = [torch.tensor([1, 3, 4]), torch.tensor([1, 5])]
        state = model_sumi.new_state(inputs)
        tokens = torch.tensor([[6, 7, 8, 9], [10, 11, 12, 13]])

        actual, _ = model_sumi.forward(tokens, slice(0, 2), state)

        expected_state = model_sumi.new_state(inputs)
        blk_tokens = torch.tensor([[6, 7], [10, 11]])
        attention_mask = torch.tensor(
            [[True, True, True, True, True], [False, True, True, True, True]]
        )
        position_ids = torch.tensor([[3, 4], [2, 3]])
        expected = model_sumi.model(
            input_ids=blk_tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=expected_state.cache,
            use_cache=True,
            return_dict=True,
        ).logits.float()

        torch.testing.assert_close(actual, expected)

    @torch.inference_mode()
    def test_forward_cache(self, model_sumi: Sumi) -> None:
        inputs = [torch.tensor([1, 3, 4]), torch.tensor([1, 5])]
        state = model_sumi.new_state(inputs)
        expected = [(keys.clone(), values.clone()) for keys, values, _ in state.cache]
        tokens = torch.tensor([[6, 7], [8, 9]])

        _, state = model_sumi.forward(tokens, slice(0, 2), state)

        for (actual_keys, actual_values, _), (expected_keys, expected_values) in zip(
            state.cache, expected, strict=True
        ):
            torch.testing.assert_close(actual_keys, expected_keys)
            torch.testing.assert_close(actual_values, expected_values)

    @torch.inference_mode()
    def test_commit(self, model_sumi: Sumi) -> None:
        inputs = [torch.tensor([1, 3, 4]), torch.tensor([1, 5])]
        state = model_sumi.new_state(inputs)
        tokens = torch.tensor([[6, 7], [8, 9]])

        actual = model_sumi.commit(tokens, state)

        expected_state = model_sumi.new_state(inputs)
        attention_mask = torch.tensor(
            [[True, True, True, True, True], [False, True, True, True, True]]
        )
        position_ids = torch.tensor([[3, 4], [2, 3]])
        model_sumi.model(
            input_ids=tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=expected_state.cache,
            use_cache=True,
        )

        torch.testing.assert_close(actual.attention_mask, attention_mask)
        for (actual_keys, actual_values, _), (expected_keys, expected_values, _) in zip(
            actual.cache, expected_state.cache, strict=True
        ):
            torch.testing.assert_close(actual_keys, expected_keys)
            torch.testing.assert_close(actual_values, expected_values)
