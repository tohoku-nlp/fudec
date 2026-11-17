import pytest
import torch
from transformers import AutoConfig, AutoModelForMaskGeneration

from dlmdec.models.sumi import Sumi


@pytest.fixture(scope="module")
def model_sumi() -> Sumi:
    repo = "tohoku-nlp/sumi-7b"
    config = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    config.vocab_size = 32
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.head_dim = 8
    config.max_position_embeddings = 64
    config.bos_token_id = 1
    config.eos_token_id = 2
    config.pad_token_id = 0

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = AutoModelForMaskGeneration.from_config(config, trust_remote_code=True)

    return Sumi(model.eval())
