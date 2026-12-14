import math
from dataclasses import dataclass

import torch
from torch import Tensor

from fudec import ops
from fudec.samplers.schedules import Schedule
from fudec.state import DenoiseState, Step


@dataclass
class AncestralUniform:
    r"""Computes reverse transition logits for uniform diffusion.

    In forward uniform diffusion, the distribution at time :math:`u` given
    the clean token :math:`x_0` is a mixture of a point mass at :math:`x_0`
    with weight :math:`\alpha_u` and the uniform distribution over
    :math:`V` tokens with weight :math:`1 - \alpha_u`.

    .. math::

        \alpha_u := \operatorname{sigmoid}(\log \mathrm{SNR}_u)
        = \frac{1}{1 + \exp(-\log \mathrm{SNR}_u)}

    From :math:`s` to :math:`t` (:math:`0 \leq s < t`), the forward
    transition copies its input with probability :math:`\rho` and
    resamples uniformly with probability :math:`1 - \rho`.
    The copy weights compose as :math:`\alpha_s \rho = \alpha_t`.
    For input token :math:`v` and observed token :math:`j`:

    .. math::

        \begin{aligned}
        \rho &:= \frac{\alpha_t}{\alpha_s} \\
        q(x_t = j \mid x_s = v)
            &= \rho \mathbf{1}[v = j] + \frac{1 - \rho}{V}
        \end{aligned}

    Given :math:`x_0`, the forward and reverse conditionals factor the
    same joint distribution in opposite orders.

    .. math::

        \begin{aligned}
        q(x_s = v, x_t = j \mid x_0)
            &= q(x_s = v \mid x_0) \, q(x_t = j \mid x_s = v, x_0) \\
            &= q(x_t = j \mid x_0) \, q(x_s = v \mid x_t = j, x_0)
        \end{aligned}

    The forward process is Markov, so :math:`q(x_t = j \mid x_s = v, x_0)`
    equals :math:`q(x_t = j \mid x_s = v)` above. Solving for the reverse
    conditional gives Bayes' rule.

    .. math::

        q(x_s = v \mid x_t = j, x_0)
        = \frac{
            q(x_t = j \mid x_s = v) \, q(x_s = v \mid x_0)
        }{
            q(x_t = j \mid x_0)
        }

    At generation time, average the prior :math:`q(x_s = v \mid x_0)`
    over the model's clean-token prediction :math:`f` to obtain
    :math:`a(v)`. The model's reverse transition probability is the
    normalized product of this prior and the forward likelihood.

    .. math::

        \begin{aligned}
        f(v) &:= \operatorname{softmax}(\mathrm{model\_logits})_v \\
        a(v) &:= \alpha_s f(v) + \frac{1 - \alpha_s}{V} \\
        p_\theta(x_s = v \mid x_t)
            &= \frac{
                a(v) \, q(x_t = j \mid x_s = v)
            }{
                \sum_{v'} a(v') \, q(x_t = j \mid x_s = v')
            }
        \end{aligned}

    This class computes the log of that product as a reverse transition
    logit. Softmax supplies the normalization over the vocabulary.

    .. math::

        \begin{aligned}
        \ell(v)
            &:= \log \left(
                a(v) \left(\rho \mathbf{1}[v = j] + \frac{1 - \rho}{V}\right)
            \right) \\
            &= \log a(v)
                + \log \left(\rho \mathbf{1}[v = j] + \frac{1 - \rho}{V}\right) \\
        p_\theta(x_s = v \mid x_t)
            &= \frac{\exp(\ell(v))}{\sum_{v'} \exp(\ell(v'))}
        \end{aligned}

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
        log_alpha_s = -ops.softplus(-log_snr_s)
        log_alpha_t = -ops.softplus(-log_snr_t)
        log_beta_s = -ops.softplus(log_snr_s)
        log_beta_t = -ops.softplus(log_snr_t)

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
        log_keep_bias = ops.softplus(log_copy - log_c)
        return scores.scatter_add_(
            -1,
            state.tokens[..., None],
            torch.full_like(state.tokens[..., None], log_keep_bias, dtype=scores.dtype),
        )
