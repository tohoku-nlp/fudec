from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import Tensor

from .clover import Clover, CloverState


@dataclass
class _Cache:
    layers: list[dict[str, Tensor]]
    attention_mask: Tensor


@pytest.fixture
def cache() -> _Cache:
    rows = torch.arange(3)[:, None]
    return _Cache(
        [{"key": rows, "value": rows + 3}, {"conv": rows + 6, "ssm": rows + 9}],
        torch.tensor([[True, True], [False, True], [False, False]]),
    )


class TestCloverState:
    def test_select(self, cache: _Cache) -> None:
        selected = CloverState(cache).select(torch.tensor([2, 0]))

        assert selected.cache is not None
        for offset, (layer, name) in enumerate(
            [(0, "key"), (0, "value"), (1, "conv"), (1, "ssm")]
        ):
            expected = torch.tensor([[2], [0]]) + 3 * offset
            torch.testing.assert_close(selected.cache.layers[layer][name], expected)
        torch.testing.assert_close(
            selected.cache.attention_mask, torch.tensor([[False, False], [True, True]])
        )

    def test_select_preserves_cache_type(self, cache: _Cache) -> None:
        selected = CloverState(cache).select(torch.tensor([1]))

        assert type(selected.cache) is type(cache)

    def test_select_preserves_source(self, cache: _Cache) -> None:
        layers = cache.layers
        attention_mask = cache.attention_mask

        CloverState(cache).select(torch.tensor([1]))

        assert cache.layers is layers
        assert cache.attention_mask is attention_mask

    def test_select_without_context(self) -> None:
        selected = CloverState(None).select(torch.tensor([0]))

        assert selected.cache is None


@pytest.fixture
def hf_model() -> Mock:
    return Mock(
        device=torch.device("cpu"),
        config=SimpleNamespace(pad_token_id=None, eos_token_id=2, mask_token_id=3),
        generation_config=SimpleNamespace(pad_token_id=2, eos_token_id=[7, 2]),
    )


class TestClover:
    def test_pad_id(self, hf_model: Mock) -> None:
        assert Clover(hf_model).pad_id == 2

    def test_eos_ids(self, hf_model: Mock) -> None:
        assert Clover(hf_model).eos_ids == [7, 2]

    def test_sample_noise(self, hf_model: Mock) -> None:
        tokens = Clover(hf_model).sample_noise(4, torch.Generator())

        torch.testing.assert_close(tokens, torch.tensor([3, 3, 3, 3]))

    def test_new_state(self, hf_model: Mock, cache: _Cache) -> None:
        hf_model.base_model.return_value = SimpleNamespace(past_key_values=cache)

        state = Clover(hf_model).new_state([torch.tensor([2, 4]), torch.tensor([2])])

        assert state.cache is cache
        hf_model.base_model.assert_called_once()
        kwargs = hf_model.base_model.call_args.kwargs
        torch.testing.assert_close(kwargs["input_ids"], torch.tensor([[2, 4], [2, 2]]))
        torch.testing.assert_close(
            kwargs["attention_mask"], torch.tensor([[True, True], [False, True]])
        )
        assert kwargs["use_cache"] is True

    def test_forward(self, hf_model: Mock, cache: _Cache) -> None:
        state = CloverState(cache)
        logits = torch.arange(8, dtype=torch.bfloat16).view(1, 2, 4)
        hf_model.return_value = SimpleNamespace(logits=logits)

        actual, next_state = Clover(hf_model).forward(
            torch.tensor([[8, 3, 3, 9]]), slice(1, 3), state
        )

        torch.testing.assert_close(actual, logits.float())
        assert next_state is state
        hf_model.assert_called_once()
        kwargs = hf_model.call_args.kwargs
        torch.testing.assert_close(kwargs["input_ids"], torch.tensor([[3, 3]]))
        assert kwargs["past_key_values"] is cache
        assert kwargs["preview"] is True
        assert kwargs["use_cache"] is False

    def test_condition(self, hf_model: Mock, cache: _Cache) -> None:
        state = CloverState(cache)

        assert Clover(hf_model).condition(torch.empty(1, 2, 4), state) is state

    def test_commit(self, hf_model: Mock, cache: _Cache) -> None:
        state = CloverState(cache)
        next_cache = _Cache([], torch.ones(3, 4, dtype=torch.bool))
        hf_model.base_model.return_value = SimpleNamespace(past_key_values=next_cache)
        tokens = torch.tensor([[4, 5], [6, 7], [8, 9]])

        committed = Clover(hf_model).commit(tokens, state)

        assert committed.cache is next_cache
        assert state.cache is cache
        hf_model.base_model.assert_called_once_with(
            input_ids=tokens, past_key_values=cache, use_cache=True
        )
