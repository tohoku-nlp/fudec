import math
from dataclasses import dataclass

import torch
from torch import Tensor

from dlmdec.samplers.schedules import Schedule
from dlmdec.state import DenoiseState, Step


def softplus(x: float) -> float:
    """Computes `log(1 + exp(x))` without overflow."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


@dataclass
class AncestralUniform:
    """Computes reverse transition logits for uniform diffusion.

    In forward uniform diffusion, the distribution at time `u` given the
    clean token `x_0` is a mixture of a point mass at `x_0` with weight
    `alpha_u` and the uniform distribution over `V` tokens with weight
    `1 - alpha_u`.

        alpha_u := sigmoid(log_snr_u) = 1 / (1 + exp(-log_snr_u))

    From `s` to `t` (`0 <= s < t`), the forward transition copies its
    input with probability `rho` and resamples uniformly with probability
    `1 - rho`. The copy weights compose as `alpha_s * rho = alpha_t`.
    For input token `v` and observed token `j`:

        rho := alpha_t / alpha_s
        q(x_t=j | x_s=v) = rho * 1[v == j] + (1 - rho) / V

    Given `x_0`, the forward and reverse conditionals factor the same
    joint distribution in opposite orders.

        q(x_s=v, x_t=j | x_0)
            = q(x_s=v | x_0) * q(x_t=j | x_s=v, x_0)
            = q(x_t=j | x_0) * q(x_s=v | x_t=j, x_0)

    The forward process is Markov, so `q(x_t=j | x_s=v, x_0)` equals
    `q(x_t=j | x_s=v)` above. Solving for the reverse conditional gives
    Bayes' rule.

        q(x_s=v | x_t=j, x_0)
            = q(x_t=j | x_s=v) * q(x_s=v | x_0) / q(x_t=j | x_0)

    At generation time, average the prior `q(x_s=v | x_0)` over the
    model's clean-token prediction `f` to obtain `a(v)`. The model's
    reverse transition probability is the normalized product of this
    prior and the forward likelihood.

        f(v) := softmax(model_logits)[v]
        a(v) := alpha_s * f(v) + (1 - alpha_s) / V
        p_theta(x_s=v | x_t)
            = a(v) * q(x_t=j | x_s=v) / sum_v' (a(v') * q(x_t=j | x_s=v'))

    This class computes the log of that product as a reverse transition
    logit. Softmax supplies the normalization over the vocabulary.

        reverse_logit(v) := log(a(v) * (rho * 1[v == j] + (1 - rho) / V))
                          = log(a(v)) + log(rho * 1[v == j] + (1 - rho) / V)
        p_theta(x_s=v | x_t)
            = exp(reverse_logit(v)) / sum_v' exp(reverse_logit(v'))

    If the noise level does not change in the next denoising step,
    the returned logits assign probability 1 to the current token,
    i.e., the step keeps the current token.

    Attributes:
        schedule (Schedule): Noise schedule.
    """

    schedule: Schedule

    def logits(self, state: DenoiseState, logits: Tensor, step: Step) -> Tensor:
        """Computes token logits for the next denoising step.

        Args:
            state (DenoiseState): Current denoising state.
            logits (Tensor): Clean token logits with shape `(bsz, blk_len, vsz)`.
            step (Step): Current denoising step.

        Returns:
            Tensor: Reverse transition logits with shape `(bsz, blk_len, vsz)`.
                Softmax over the vocabulary gives the reverse transition
                probabilities.
        """
        log_snr_t = self.schedule.log_snr(step.index, step.num_steps)
        log_snr_s = self.schedule.log_snr(step.index + 1, step.num_steps)

        if log_snr_t == log_snr_s:
            # At the same noise level, the transition copies the current token.
            return torch.full_like(logits, -math.inf, dtype=torch.float32).scatter_(
                -1, state.tokens[..., None], 0.0
            )

        log_vsz = math.log(logits.shape[-1])
        log_alpha_s = -softplus(-log_snr_s)
        log_alpha_t = -softplus(-log_snr_t)
        log_beta_s = -softplus(log_snr_s)
        log_beta_t = -softplus(log_snr_t)

        # At level s, mix the clean prediction with uniform noise:
        #
        # beta_s := 1 - alpha_s
        # a(v)   := alpha_s * f(v) + beta_s / V
        clean_lp = logits.log_softmax(dim=-1, dtype=torch.float32)
        scores = torch.logaddexp(
            clean_lp + log_alpha_s, clean_lp.new_tensor(log_beta_s - log_vsz)
        )

        # The forward step copies with probability rho and resamples uniformly
        # with probability 1 - rho.
        log_copy = log_alpha_t - log_alpha_s

        # From the definition, log_snr_s = log(alpha_s / beta_s), thus,
        #
        # alpha_s / beta_s = exp(log_snr_s)
        #
        # Here, since beta_s = 1 - alpha_s,
        #
        # alpha_s + beta_s           = 1
        # 1       + beta_s / alpha_s = 1 / alpha_s
        #           1 / alpha_s      = 1 + exp(-log_snr_s)
        #
        # Express the resampling probability 1 - rho in log-SNR:
        #
        # log(1 - rho) = log(1 - alpha_t / alpha_s)
        #              = log(1 - alpha_t * (1 + exp(-log_snr_s)))
        #              = log(1 - (alpha_t + alpha_t * exp(-log_snr_s)))
        #              = log(beta_t - alpha_t * exp(-log_snr_s))
        #              = log(beta_t - (beta_t * exp(log_snr_t)) * exp(-log_snr_s))
        #              = log(beta_t * (1 - exp(log_snr_t - log_snr_s)))
        log_resample = log_beta_t + math.log(-math.expm1(log_snr_t - log_snr_s))

        # The forward likelihood is rho + c for the current token and c
        # for all other candidates. Subtracting log(c) from every logit
        # leaves the normalized distribution unchanged.
        #
        # c := (1 - rho) / V
        # log(rho + c) - log(c) = log((rho + c) / c)
        #                       = log(1 + rho / c)
        #                       = softplus(log(rho) - log(c))
        log_c = log_resample - log_vsz
        log_keep_bias = softplus(log_copy - log_c)
        return scores.scatter_add_(
            -1,
            state.tokens[..., None],
            torch.full_like(state.tokens[..., None], log_keep_bias, dtype=scores.dtype),
        )
