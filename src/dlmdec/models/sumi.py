from dataclasses import dataclass
from typing import Self, override

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache, PreTrainedModel

from dlmdec.models.base import Model, ModelState


@dataclass(eq=False)
class SumiState(ModelState):
    """Stores Sumi runtime state.

    Attributes:
        cache (DynamicCache): KV cache for the completed context.
        attention_mask (Tensor): Boolean mask of valid context positions,
            with shape `(bsz, ctx_len)`.
    """

    cache: DynamicCache
    attention_mask: Tensor

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """
        cache = DynamicCache(
            (keys.index_select(0, indices), values.index_select(0, indices))
            for keys, values, _ in self.cache
        )
        return type(self)(cache, self.attention_mask.index_select(0, indices))


@dataclass
class Sumi(Model[SumiState]):
    """Sumi diffusion language model.

    Attributes:
        model (PreTrainedModel): Hugging Face Sumi model.
    """

    model: PreTrainedModel

    @property
    @override
    def pad_id(self) -> int:
        """Returns the padding token ID.

        Returns:
            int: Padding token ID.
        """
        return self.model.config.pad_token_id

    @property
    @override
    def eos_ids(self) -> list[int]:
        """Returns the end-of-sequence token IDs.

        Returns:
            list[int]: End-of-sequence token IDs.
        """
        return [self.model.config.eos_token_id]

    @override
    def sample_noise(self, seq_len: int, rng: torch.Generator) -> Tensor:
        """Samples noise tokens.

        Args:
            seq_len (int): Number of tokens.
            rng (torch.Generator): Random number generator.

        Returns:
            Tensor: Token IDs with shape `(seq_len,)`.
        """
        return torch.randint(
            self.model.config.vocab_size,
            (seq_len,),
            device=self.model.device,
            generator=rng,
        )

    @override
    def new_state(self, inputs: list[Tensor]) -> SumiState:
        """Initializes model runtime state.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.

        Returns:
            SumiState: Initial model runtime state.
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
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        cache = DynamicCache(config=self.model.config)

        # Context encoding only needs the backbone, so skip the LM head.
        self.model.base_model(
            input_ids=tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )

        return SumiState(cache, attention_mask)

    @override
    def forward(
        self, tokens: Tensor, span: slice, state: SumiState
    ) -> tuple[Tensor, SumiState]:
        """Computes logits for an output span.

        Args:
            tokens (Tensor): Output canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Contiguous span indexed from the start of the output canvas.
            state (SumiState): Model runtime state.

        Returns:
            tuple[Tensor, SumiState]: Logits with shape `(bsz, blk_len, vsz)`
                and updated model runtime state.
        """
        blk_tokens = tokens[:, span]
        blk_len = blk_tokens.shape[1]
        attention_mask = torch.cat(
            [state.attention_mask, torch.ones_like(blk_tokens, dtype=torch.bool)],
            dim=-1,
        )
        position_ids = state.attention_mask.sum(-1, keepdim=True) + torch.arange(
            blk_len, device=blk_tokens.device
        )

        output = self.model(
            input_ids=blk_tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=state.cache,
            use_cache=True,
            return_dict=True,
        )

        # Noisy block KV must not become part of the completed context.
        state.cache.crop(-blk_len)

        return output.logits.float(), state

    @override
    def condition(self, logits: Tensor, state: SumiState) -> SumiState:
        """Returns model runtime state for the next denoising step.

        Args:
            logits (Tensor): Processed prediction logits with shape
                `(bsz, blk_len, vsz)`.
            state (SumiState): Model runtime state.

        Returns:
            SumiState: Model runtime state.
        """
        return state

    @override
    def commit(self, blk_tokens: Tensor, state: SumiState) -> SumiState:
        """Commits completed output tokens.

        Args:
            blk_tokens (Tensor): Completed block token IDs with shape `(bsz, blk_len)`.
            state (SumiState): Model runtime state.

        Returns:
            SumiState: Model runtime state for the next block.
        """
        blk_len = blk_tokens.shape[1]
        attention_mask = torch.cat(
            [state.attention_mask, torch.ones_like(blk_tokens, dtype=torch.bool)],
            dim=-1,
        )
        position_ids = state.attention_mask.sum(-1, keepdim=True) + torch.arange(
            blk_len, device=blk_tokens.device
        )

        # Context encoding only needs the backbone, so skip the LM head.
        self.model.base_model(
            input_ids=blk_tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=state.cache,
            use_cache=True,
        )

        return SumiState(state.cache, attention_mask)
