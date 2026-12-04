import abc
from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor
from transformers import LogitsProcessorList

from dlmdec.denoiser import Denoiser
from dlmdec.models.base import Model, ModelState
from dlmdec.profiler import Profiler
from dlmdec.samplers.tokens import TokenSampler
from dlmdec.state import DenoiseState, Step
from dlmdec.stopping import StoppingCriterion, StoppingHistory
from dlmdec.types.check import check_positive


class Decoder(metaclass=abc.ABCMeta):
    """Decodes token sequences."""

    @abc.abstractmethod
    def decode[S: ModelState](
        self,
        inputs: list[Tensor],
        model: Model[S],
        rngs: list[torch.Generator],
        logits_processor: LogitsProcessorList | None = None,
    ) -> list[Tensor]:
        """Decodes token sequences.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.
            model (Model[S]): Diffusion language model.
            rngs (list[torch.Generator]): Random number generators corresponding
                to `inputs`. Their states advance during decoding.
            logits_processor (LogitsProcessorList | None): Processors applied to
                model prediction logits. `None` leaves logits unchanged.

        Returns:
            list[Tensor]: Generated token IDs excluding the input tokens, in the
                same order as `inputs`, each with shape `(gen_len,)`.

        Note:
            Processors receive committed output tokens followed by the current
            block as `input_ids`, and block logits with shape `(bsz, blk_len, vsz)`
            as `scores`. The last `blk_len` input IDs align with the logits.
            They affect token sampling, position scores, stopping, and
            self-conditioning. `Categorical.temperature` applies an additional
            sampling temperature. To adjust only sampling temperature, use
            `Categorical.temperature` without a temperature processor.
        """


@dataclass
class DecoderDlm[H: StoppingHistory](Decoder):
    """Decodes token sequences.

    Attributes:
        denoiser (Denoiser): Denoiser.
        max_new_tokens (int): Maximum number of generated tokens to return
            per sequence.
        num_steps (int): Maximum number of denoising forward passes per block,
            including the pass used for final sampling.
        blk_len (int | None): Fixed denoising block length. `None` uses
            `max_new_tokens`.
        stopping_criterion (StoppingCriterion[H] | None): Criterion for early
            stopping within a denoising block. Requires `final_sampler`.
        final_sampler (TokenSampler | None): Final token sampler. `None` uses
            normal denoising updates only.
    """

    denoiser: Denoiser
    max_new_tokens: int
    num_steps: int
    blk_len: int | None
    stopping_criterion: StoppingCriterion[H] | None
    final_sampler: TokenSampler | None = None

    def __post_init__(self) -> None:
        """Checks settings.

        Raises:
            ValueError: If a setting has an invalid value.
        """
        check_positive(self.max_new_tokens)
        check_positive(self.num_steps)
        if self.blk_len is not None:
            check_positive(self.blk_len)
        if self.stopping_criterion is not None and self.final_sampler is None:
            raise ValueError("Early stopping requires a final sampler.")

    @override
    @torch.no_grad()
    def decode[S: ModelState](
        self,
        inputs: list[Tensor],
        model: Model[S],
        rngs: list[torch.Generator],
        logits_processor: LogitsProcessorList | None = None,
    ) -> list[Tensor]:
        """Decodes token sequences.

        Args:
            inputs (list[Tensor]): Input token IDs per sequence, each with shape
                `(seq_len,)`.
            model (Model[S]): Diffusion language model.
            rngs (list[torch.Generator]): Random number generators corresponding
                to `inputs`. Their states advance during decoding.
            logits_processor (LogitsProcessorList | None): Processors applied to
                model prediction logits. `None` leaves logits unchanged.

        Returns:
            list[Tensor]: Generated token IDs excluding the input tokens, in the
                same order as `inputs`, each with shape `(gen_len,)`.

        Note:
            Processors receive committed output tokens followed by the current
            block as `input_ids`, and block logits with shape `(bsz, blk_len, vsz)`
            as `scores`. The last `blk_len` input IDs align with the logits.
            They affect token sampling, position scores, stopping, and
            self-conditioning. `Categorical.temperature` applies an additional
            sampling temperature. To adjust only sampling temperature, use
            `Categorical.temperature` without a temperature processor.
        """
        profiler = Profiler.current()
        with profiler.scope("decode"), profiler.measure("total", nitems=len(inputs)):
            if len(inputs) == 0 and len(rngs) == 0:
                return []

            blk_len = self.max_new_tokens if self.blk_len is None else self.blk_len
            num_blks = (self.max_new_tokens + blk_len - 1) // blk_len
            seq_len = num_blks * blk_len

            canvas = torch.stack([model.sample_noise(seq_len, rng) for rng in rngs])
            output = torch.empty_like(canvas)
            rows = torch.arange(len(inputs), device=canvas.device)
            lengths = torch.full(
                (len(inputs),),
                self.max_new_tokens,
                dtype=torch.long,
                device=canvas.device,
            )
            eos_ids = torch.tensor(
                model.eos_ids, dtype=canvas.dtype, device=canvas.device
            )
            with (
                profiler.scope("model"),
                profiler.measure("new_state", nitems=len(inputs)),
            ):
                model_state = model.new_state(inputs)

            for start in range(0, seq_len, blk_len):
                with (
                    profiler.scope("block"),
                    profiler.measure("total", nitems=canvas.shape[0]),
                ):
                    span = slice(start, start + blk_len)
                    indices = torch.arange(canvas.shape[0], device=canvas.device)
                    blk_tokens = self._denoise(
                        canvas,
                        span,
                        model,
                        model_state.select(indices),
                        rngs,
                        logits_processor,
                    )

                    canvas[:, span] = blk_tokens
                    output[rows, span] = blk_tokens
                    with (
                        profiler.scope("model"),
                        profiler.measure("commit", nitems=blk_tokens.shape[0]),
                    ):
                        model_state = model.commit(blk_tokens, model_state)

                    end = min(start + blk_len, self.max_new_tokens)
                    eos_mask = torch.isin(blk_tokens[:, : end - start], eos_ids)
                    finished = eos_mask.any(dim=-1)

                    if finished.any():
                        lengths[rows[finished]] = (
                            start + eos_mask[finished].long().argmax(dim=-1) + 1
                        )
                        if finished.all():
                            break

                        indices = (~finished).nonzero(as_tuple=True)[0]
                        canvas = canvas.index_select(0, indices)
                        model_state = model_state.select(indices)
                        rows = rows.index_select(0, indices)
                        rngs = [rngs[i] for i in indices.tolist()]

            return [tokens[:length] for tokens, length in zip(output, lengths.tolist())]

    def _denoise[S: ModelState](
        self,
        tokens: Tensor,
        span: slice,
        model: Model[S],
        model_state: S,
        rngs: list[torch.Generator],
        logits_processor: LogitsProcessorList | None,
    ) -> Tensor:
        """Denoises one output block.

        Args:
            tokens (Tensor): Output canvas token IDs with shape `(bsz, seq_len)`.
            span (slice): Output span to denoise.
            model (Model[S]): Diffusion language model.
            model_state (S): Model runtime state.
            rngs (list[torch.Generator]): Random number generators per sequence.
            logits_processor (LogitsProcessorList | None): Prediction logits
                processors supporting shrinking batches.

        Returns:
            Tensor: Completed token IDs in the original batch order, with shape
                `(bsz, blk_len)`.
        """
        blk_tokens = tokens[:, span]
        state = DenoiseState(blk_tokens, torch.ones_like(blk_tokens, dtype=torch.bool))
        output = torch.empty_like(blk_tokens)
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        canvas = tokens.clone()

        criterion = self.stopping_criterion
        final_sampler = self.final_sampler
        history = criterion.new_history() if criterion is not None else None

        profiler = Profiler.current()
        for step in Step.iter(self.num_steps):
            with (
                profiler.scope("model"),
                profiler.measure("forward", nitems=canvas.shape[0]),
            ):
                logits, model_state = model.forward(canvas, span, model_state)
            if logits_processor is not None:
                logits = logits_processor(
                    # pyrefly: ignore [bad-argument-type]
                    canvas[:, : span.stop],
                    # pyrefly: ignore [bad-argument-type]
                    logits,
                    cur_step=step.remaining_steps(),
                )

            is_final = step.is_final()
            if not is_final or final_sampler is None:
                with profiler.measure("denoise_step", nitems=canvas.shape[0]):
                    state = self.denoiser.denoise(state, logits, step, rngs)

            if is_final:
                if final_sampler is None:
                    blk_tokens = state.tokens
                else:
                    sampled_tokens = final_sampler.sample(logits, rngs)
                    blk_tokens = torch.where(
                        state.noise_mask, sampled_tokens, state.tokens
                    )

                output[rows] = blk_tokens
                break

            commit_mask = ~state.noise_mask.any(dim=-1)
            if commit_mask.any():
                output[rows[commit_mask]] = state.tokens[commit_mask]

            if commit_mask.all():
                break

            finished_mask = commit_mask
            if (
                criterion is not None
                and history is not None
                and final_sampler is not None
            ):
                stop_mask, history = criterion.check(logits, history)
                early_stop_mask = stop_mask & ~commit_mask
                finished_mask = commit_mask | early_stop_mask

                if early_stop_mask.any():
                    stop_indices = early_stop_mask.nonzero(as_tuple=True)[0]
                    stopped = state.select(stop_indices)
                    stop_rngs = [rngs[i] for i in stop_indices.tolist()]
                    sampled_tokens = final_sampler.sample(
                        logits.index_select(0, stop_indices), stop_rngs
                    )
                    output[rows[stop_indices]] = torch.where(
                        stopped.noise_mask, sampled_tokens, stopped.tokens
                    )

            if finished_mask.all():
                break

            model_state = model.condition(logits, model_state)
            canvas[:, span] = state.tokens

            if finished_mask.any():
                indices = (~finished_mask).nonzero(as_tuple=True)[0]
                state = state.select(indices)
                model_state = model_state.select(indices)
                if history is not None:
                    history = history.select(indices)
                canvas = canvas.index_select(0, indices)
                rows = rows.index_select(0, indices)
                rngs = [rngs[i] for i in indices.tolist()]

        return output
