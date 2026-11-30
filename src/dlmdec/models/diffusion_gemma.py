from copy import copy
from dataclasses import dataclass
from typing import Self, override

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import DiffusionGemmaForBlockDiffusion, DynamicCache

from dlmdec.models.base import Model, ModelState


@dataclass(eq=False)
class DiffusionGemmaState(ModelState):
    """Stores DiffusionGemma runtime state.

    Attributes:
        cache (DynamicCache): KV cache for the completed context.
        attention_mask (Tensor): Boolean mask of valid context positions,
            with shape `(bsz, ctx_len)`.
        self_conditioning_logits (Tensor | None): Logits from the previous
            denoising step, with shape `(bsz, blk_len, vsz)`.
    """

    cache: DynamicCache
    attention_mask: Tensor
    self_conditioning_logits: Tensor | None

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """
        # HF row selection replaces each layer's K/V references.
        # Copy the layers to keep the source cache intact and preserve sliding-window offsets.
        cache = copy(self.cache)
        cache.layers = [copy(layer) for layer in self.cache.layers]
        cache.batch_select_indices(indices)

        if self.self_conditioning_logits is None:
            self_conditioning_logits = self.self_conditioning_logits
        else:
            self_conditioning_logits = self.self_conditioning_logits.index_select(
                0, indices
            )

        return type(self)(
            cache,
            self.attention_mask.index_select(0, indices),
            self_conditioning_logits,
        )


@dataclass
class DiffusionGemma(Model[DiffusionGemmaState]):
    """DiffusionGemma diffusion language model.

    Attributes:
        model (DiffusionGemmaForBlockDiffusion): Hugging Face DiffusionGemma model.
    """

    model: DiffusionGemmaForBlockDiffusion

    @property
    @override
    def pad_id(self) -> int:
        """Returns the padding token ID.

        Returns:
            int: Padding token ID.

        Raises:
            ValueError: If the padding token ID is missing.
        """
        pad_id = self.model.generation_config.pad_token_id
        if pad_id is None:
            raise ValueError("DiffusionGemma requires a padding token ID.")
        return pad_id

    @property
    @override
    def eos_ids(self) -> list[int]:
        """Returns the end-of-sequence token IDs.

        Returns:
            list[int]: End-of-sequence token IDs.

        Raises:
            TypeError: If the end-of-sequence token IDs are missing or not a list.
        """
        eos_ids = self.model.generation_config.eos_token_id
        if not isinstance(eos_ids, list):
            raise TypeError(
                "DiffusionGemma requires a list of end-of-sequence token IDs."
            )
        return eos_ids

    @override
    def sample_noise(self, seq_len: int, rng: torch.Generator) -> Tensor:
        """Samples noise tokens uniformly from the vocabulary.

        Args:
            seq_len (int): Number of tokens.
            rng (torch.Generator): Random number generator.

        Returns:
            Tensor: Token IDs with shape `(seq_len,)`.
        """
        return torch.randint(
            self.model.lm_head.out_features,
            (seq_len,),
            device=self.model.device,
            generator=rng,
        )

    @override
    def new_state(self, inputs: list[Tensor]) -> DiffusionGemmaState:
        """Initializes model runtime state.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.

        Returns:
            DiffusionGemmaState: Initial model runtime state.
        """
        device = self.model.device
        inputs = [tokens.to(device) for tokens in inputs]
        seq_lens = torch.tensor([tokens.numel() for tokens in inputs], device=device)
        tokens = pad_sequence(
            inputs, batch_first=True, padding_value=self.pad_id, padding_side="left"
        )
        seq_len = tokens.shape[1]
        attention_mask = (
            torch.arange(seq_len, device=device) >= seq_len - seq_lens[:, None]
        )

        cache = DynamicCache(config=self.model.config.get_text_config())
        self.model.model.encoder.language_model(
            input_ids=tokens,
            attention_mask=attention_mask,
            past_key_values=cache,
        )
        return DiffusionGemmaState(cache, attention_mask, None)

    @override
    def forward(
        self, tokens: Tensor, span: slice, state: DiffusionGemmaState
    ) -> tuple[Tensor, DiffusionGemmaState]:
        """Computes logits for an output span.

        Args:
            tokens (Tensor): Output canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Output span to denoise.
            state (DiffusionGemmaState): Model runtime state.

        Returns:
            tuple[Tensor, DiffusionGemmaState]: Logits with shape
                `(bsz, blk_len, vsz)` and model runtime state.
        """
        blk_tokens = tokens[:, span]
        attention_mask = torch.cat(
            [state.attention_mask, torch.ones_like(blk_tokens, dtype=torch.bool)],
            dim=-1,
        )
        output = self.model(
            decoder_input_ids=blk_tokens,
            decoder_attention_mask=attention_mask,
            past_key_values=state.cache,
            self_conditioning_logits=state.self_conditioning_logits,
        )
        return output.logits, state

    @override
    def condition(
        self, logits: Tensor, state: DiffusionGemmaState
    ) -> DiffusionGemmaState:
        """Updates self-conditioning for the next denoising step.

        Args:
            logits (Tensor): Processed prediction logits with shape
                `(bsz, blk_len, vsz)`.
            state (DiffusionGemmaState): Model runtime state.

        Returns:
            DiffusionGemmaState: Updated model runtime state.
        """
        dtype = self.model.model.decoder.embed_tokens.weight.dtype
        return DiffusionGemmaState(state.cache, state.attention_mask, logits.to(dtype))

    @override
    def commit(
        self, blk_tokens: Tensor, state: DiffusionGemmaState
    ) -> DiffusionGemmaState:
        """Commits completed output tokens.

        Args:
            blk_tokens (Tensor): Completed block token IDs with shape `(bsz, blk_len)`.
            state (DiffusionGemmaState): Model runtime state.

        Returns:
            DiffusionGemmaState: Model runtime state for the next block.
        """
        attention_mask = torch.cat(
            [state.attention_mask, torch.ones_like(blk_tokens, dtype=torch.bool)],
            dim=-1,
        )
        self.model.model.encoder.language_model(
            input_ids=blk_tokens,
            attention_mask=attention_mask,
            past_key_values=state.cache,
        )
        return DiffusionGemmaState(state.cache, attention_mask, None)
