import pytest
import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskGeneration,
    DiffusionGemmaConfig,
    DiffusionGemmaForBlockDiffusion,
    DiffusionGemmaTextConfig,
)

from dlmdec.models.diffusion_gemma import DiffusionGemma
from dlmdec.models.llada import Llada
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


@pytest.fixture(scope="module")
def model_llada() -> Llada:
    repo = "GSAI-ML/LLaDA-8B-Instruct"
    config = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    config.vocab_size = 128
    config.embedding_size = 128
    config.d_model = 32
    config.mlp_hidden_size = 64
    config.n_layers = 2
    config.n_heads = 4
    config.n_kv_heads = 4
    config.max_sequence_length = 64
    config.pad_token_id = 2
    config.eos_token_id = 2
    config.mask_token_id = 3

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = AutoModel.from_config(config, trust_remote_code=True)

    return Llada(model.eval())


@pytest.fixture(scope="module")
def model_diffusion_gemma() -> DiffusionGemma:
    text_config = DiffusionGemmaTextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=3,
        layer_types=["sliding_attention", "full_attention"],
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=16,
    )
    config = DiffusionGemmaConfig(text_config=text_config, canvas_length=4)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = DiffusionGemmaForBlockDiffusion(config)

    model.generation_config.pad_token_id = 0
    model.generation_config.eos_token_id = [2]
    return DiffusionGemma(model.eval())
