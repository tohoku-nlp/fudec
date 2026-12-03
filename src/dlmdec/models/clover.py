from copy import copy
from dataclasses import dataclass
from typing import Protocol, Self, cast, override

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedModel

from dlmdec.models.base import Model, ModelState


class _CloverCache(Protocol):
    """Protocol for Clover cache."""

    layers: list[dict[str, Tensor]]
    attention_mask: Tensor


@dataclass(frozen=True, slots=True, eq=False)
class CloverState(ModelState):
    """Stores Clover runtime state.

    Attributes:
        cache (_CloverCache | None): Official cache for the committed context,
            or `None` when there is no context.
    """

    cache: _CloverCache | None

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """
        if self.cache is None:
            return self

        # Shallow-copy the cache to preserve its runtime type and replace its row data.
        cache = copy(self.cache)
        cache.layers = [
            {
                name: tensor.index_select(0, indices.to(tensor.device))
                for name, tensor in layer.items()
            }
            for layer in self.cache.layers
        ]
        mask = self.cache.attention_mask
        cache.attention_mask = mask.index_select(0, indices.to(mask.device))
        return type(self)(cache)


@dataclass
class Clover(Model[CloverState]):
    """Clover diffusion language model.

    Attributes:
        model (PreTrainedModel): Hugging Face Clover model.
    """

    model: PreTrainedModel

    @property
    @override
    def pad_id(self) -> int:
        """Returns the padding token ID.

        Returns:
            int: Padding token ID.
        """
        return cast(int, self.model.generation_config.pad_token_id)

    @property
    @override
    def eos_ids(self) -> list[int]:
        """Returns the end-of-sequence token IDs.

        Returns:
            list[int]: End-of-sequence token IDs.
        """
        return cast(list[int], self.model.generation_config.eos_token_id)

    @override
    def sample_noise(self, seq_len: int, rng: torch.Generator) -> Tensor:
        """Returns a sequence of mask tokens.

        Args:
            seq_len (int): Number of tokens.
            rng (torch.Generator): Random number generator.

        Returns:
            Tensor: Token IDs with shape `(seq_len,)`.
        """
        return torch.full(
            (seq_len,),
            self.model.config.mask_token_id,
            dtype=torch.long,
            device=self.model.device,
        )

    @override
    def new_state(self, inputs: list[Tensor]) -> CloverState:
        """Initializes model runtime state.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.

        Returns:
            CloverState: Initial model runtime state.
        """
        device = self.model.device
        inputs = [tokens.to(device) for tokens in inputs]
        seq_lens = torch.tensor([tokens.numel() for tokens in inputs], device=device)
        prompt_ids = pad_sequence(
            inputs, batch_first=True, padding_value=self.pad_id, padding_side="left"
        )

        # Derive validity from lengths because padding and EOS can share an ID.
        prompt_len = prompt_ids.shape[-1]
        prompt_mask = (
            torch.arange(prompt_len, device=device) >= prompt_len - seq_lens[:, None]
        )
        output = self.model.base_model(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            use_cache=True,
        )
        return CloverState(cast(_CloverCache, output.past_key_values))

    @override
    def forward(
        self, tokens: Tensor, span: slice, state: CloverState
    ) -> tuple[Tensor, CloverState]:
        """Computes logits for an output span.

        Args:
            tokens (Tensor): Output canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Contiguous span indexed from the start of the output canvas.
                The span width must divide the configured block size.
            state (CloverState): Model runtime state.

        Returns:
            tuple[Tensor, CloverState]: Logits with shape `(bsz, blk_len, vsz)`
                and model runtime state.
        """
        output = self.model(
            input_ids=tokens[:, span],
            past_key_values=state.cache,
            preview=True,
            use_cache=False,
        )
        return output.logits.float(), state

    @override
    def condition(self, logits: Tensor, state: CloverState) -> CloverState:
        """Returns model runtime state for the next denoising step.

        Args:
            logits (Tensor): Processed prediction logits with shape
                `(bsz, blk_len, vsz)`.
            state (CloverState): Model runtime state.

        Returns:
            CloverState: Model runtime state.
        """
        return state

    @override
    def commit(self, blk_tokens: Tensor, state: CloverState) -> CloverState:
        """Commits completed output tokens.

        Args:
            blk_tokens (Tensor): Completed block token IDs with shape `(bsz, blk_len)`.
            state (CloverState): Model runtime state.

        Returns:
            CloverState: Model runtime state for the next block.
        """
        output = self.model.base_model(
            input_ids=blk_tokens,
            past_key_values=state.cache,
            use_cache=True,
        )
        return CloverState(cast(_CloverCache, output.past_key_values))
