import pytest
import torch

from .rng import new_rng


@pytest.mark.parametrize("seed", [0, 1])
def test_new_rng(seed: int) -> None:
    device = torch.device("cpu")

    actual = new_rng(seed, device)

    assert actual.initial_seed() == seed
    assert actual.device == device
