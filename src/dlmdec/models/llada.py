from dataclasses import dataclass
from typing import Self, override

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedModel

from dlmdec.models.base import Model, ModelState


@dataclass(eq=False)
class LladaState(ModelState):
    """Stores LLaDA 1.x runtime state.

    Attributes:
        prompt_ids (Tensor): Left-padded prompt token IDs with shape
            `(bsz, prompt_len)`.
        prompt_mask (Tensor): Boolean mask of valid prompt positions with shape
            `(bsz, prompt_len)`.
    """

    prompt_ids: Tensor
    prompt_mask: Tensor

    @override
    def select(self, indices: Tensor) -> Self:
        """Selects sequences by batch index.

        Args:
            indices (Tensor): Integer batch indices with shape `(bsz,)`.

        Returns:
            Self: State for the selected sequences.
        """
        return type(self)(
            self.prompt_ids.index_select(0, indices),
            self.prompt_mask.index_select(0, indices),
        )


@dataclass
class Llada(Model[LladaState]):
    """LLaDA 1.x diffusion language model.

    Attributes:
        model (PreTrainedModel): Hugging Face LLaDA model.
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

    @property
    def mask_id(self) -> int:
        """Returns the mask token ID.

        Returns:
            int: Mask token ID.
        """
        return self.model.config.mask_token_id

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
            (seq_len,), self.mask_id, dtype=torch.long, device=self.model.device
        )

    @override
    def new_state(self, inputs: list[Tensor]) -> LladaState:
        """Initializes model runtime state.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.

        Returns:
            LladaState: Initial model runtime state.
        """
        device = self.model.device
        inputs = [tokens.to(device) for tokens in inputs]
        seq_lens = torch.tensor([tokens.numel() for tokens in inputs], device=device)
        prompt_ids = pad_sequence(
            inputs, batch_first=True, padding_value=self.pad_id, padding_side="left"
        )
        prompt_len = prompt_ids.shape[-1]
        prompt_mask = (
            torch.arange(prompt_len, device=device) >= prompt_len - seq_lens[:, None]
        )
        return LladaState(prompt_ids, prompt_mask)

    @override
    def forward(
        self, tokens: Tensor, span: slice, state: LladaState
    ) -> tuple[Tensor, LladaState]:
        """Computes logits for an output span.

        Args:
            tokens (Tensor): Output canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Contiguous span indexed from the start of the output canvas.
            state (LladaState): Model runtime state.

        Returns:
            tuple[Tensor, LladaState]: Logits with shape `(bsz, blk_len, vsz)`
                and model runtime state.
        """
        prompt_len = state.prompt_ids.shape[-1]
        input_ids = torch.cat([state.prompt_ids, tokens], dim=-1)
        attention_mask = torch.cat(
            [state.prompt_mask, torch.ones_like(tokens, dtype=torch.bool)], dim=-1
        )
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return output.logits[:, prompt_len:][:, span].float(), state

    @override
    def condition(self, logits: Tensor, state: LladaState) -> LladaState:
        """Returns model runtime state for the next denoising step.

        Args:
            logits (Tensor): Processed prediction logits with shape
                `(bsz, blk_len, vsz)`.
            state (LladaState): Model runtime state.

        Returns:
            LladaState: Model runtime state.
        """
        return state

    @override
    def commit(self, tokens: Tensor, state: LladaState) -> LladaState:
        """Returns model runtime state for the next block.

        Args:
            tokens (Tensor): Newly completed output token IDs with shape
                `(bsz, blk_len)`.
            state (LladaState): Model runtime state.

        Returns:
            LladaState: Model runtime state.
        """
        return state
