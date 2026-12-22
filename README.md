<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tohoku-nlp/fudec/main/docs/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/tohoku-nlp/fudec/main/docs/banner-light.svg">
    <img src="https://raw.githubusercontent.com/tohoku-nlp/fudec/main/docs/banner-light.svg" alt="fudec" width="70%">
  </picture>
</p>

<p align="center">
A decoding library for diffusion language models.
</p>

<p align="center">
  <a href="https://github.com/tohoku-nlp/fudec/actions/workflows/ci.yml">
    <img src="https://github.com/tohoku-nlp/fudec/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://fudec.readthedocs.io/">
    <img src="https://app.readthedocs.org/projects/fudec/badge/?version=latest" alt="Documentation">
  </a>
  <a href="https://pypi.org/project/fudec/">
    <img src="https://img.shields.io/pypi/v/fudec" alt="PyPI">
  </a>
  <a href="https://github.com/tohoku-nlp/fudec/actions/workflows/ci.yml">
    <img src="https://img.shields.io/badge/python-3.14%20%7C%203.15-blue" alt="Tested Python versions">
  </a>
  <a href="https://github.com/tohoku-nlp/fudec/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
  </a>
</p>

> **Note**
>
> fudec is currently in beta. Future releases may introduce breaking changes to the API and decoding behavior.

## Features

- 🧩 **Composable**: A modular design lets you combine token samplers, position samplers, and update strategies.
- λ **Functional**: A stateless decoder makes it easy to debug, test, and compose components.
- 🎲 **Reproducible**: Independent random number generators let you fix the seed for each sequence.

<!-- name-origin -->
*fudec* comes from dif<ins>fu</ins>sion <ins>dec</ins>oding, with a nod to Japanese calligraphy.<br>
[Sumi](https://github.com/tohoku-nlp/sumi), a diffusion language model, is the ink (墨, *sumi*), and *fudec* is the brush (筆, *fude*) that turns ink into words.
<!-- /name-origin -->

## Installation

fudec requires Python 3.14 or later.

```bash
pip install fudec
```

### From source

Clone the repository and install the dependencies with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tohoku-nlp/fudec.git
cd fudec
uv sync
```

## Quick start

Entropy-bounded decoding with [DiffusionGemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it):

```python
from transformers import (
    AutoTokenizer,
    DiffusionGemmaForBlockDiffusion,
    LogitsProcessorList,
)
from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
    LinearTemperatureScheduleLogitsProcessor,
)

from fudec.decoder import DecoderDlm
from fudec.denoiser import Denoiser
from fudec.models.diffusion_gemma import DiffusionGemma
from fudec.rng import new_rng
from fudec.samplers.positions import EntropyBound
from fudec.samplers.tokens import Argmax, Categorical
from fudec.samplers.updates import RenoiseUniform
from fudec.stopping import And, MeanEntropy, Patience

repo = "google/diffusiongemma-26B-A4B-it"
tokenizer = AutoTokenizer.from_pretrained(repo)
hf_model = DiffusionGemmaForBlockDiffusion.from_pretrained(
    repo, dtype="bfloat16", device_map="cuda:0"
)
model = DiffusionGemma(hf_model)

prompt_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Why is the sky blue?"}],
    add_generation_prompt=True,
    return_tensors="pt",
)["input_ids"][0]

num_steps = 48
decoder = DecoderDlm(
    Denoiser(Categorical(), EntropyBound(0.1), RenoiseUniform()),
    max_new_tokens=hf_model.config.canvas_length * 2,
    num_steps=num_steps,
    blk_len=hf_model.config.canvas_length,
    stopping_criterion=And(Patience(1), MeanEntropy(0.005)),
    final_sampler=Argmax(),
)
temperature = LinearTemperatureScheduleLogitsProcessor(0.4, 0.8, num_steps)
processors = LogitsProcessorList([temperature])
outputs = decoder.decode([prompt_ids], model, [new_rng(0, hf_model.device)], processors)
print(tokenizer.decode(outputs[0].tolist(), skip_special_tokens=True))
```

## Implementations

### Models

- `Llada` ([Nie et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html))
- `DiffusionGemma` ([DiffusionGemma Team, 2026](https://arxiv.org/abs/2608.00146))
- `Sumi` ([Ye et al., 2026](https://arxiv.org/abs/2606.19005))
- `Clover` ([DiffuSpace Technical Team, 2026](https://arxiv.org/abs/2611.24636))

### Decoding methods

#### Token sampler

- `Argmax`: Selects the highest-scoring token.
- `Categorical`: Samples a token from the temperature-scaled distribution.

#### Position sampler

- `All`: Selects all positions available for update.
- `Random` ([Hoogeboom et al., 2022](https://openreview.net/pdf?id=Lm8T39vLDTE)): Selects positions uniformly without replacement.
- `ConfidenceProb` ([Chang et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.pdf)): Ranks positions by the probability of their proposed tokens.
- `ConfidenceGainMax` ([von Rütte et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3dd84aeae46ad92cdff18b3c9d68ab21-Abstract-Conference.html)): Ranks positions by the gap between the highest token probability and the current token's probability.
- `EntropyBound` ([Ben-Hamu et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html)): Selects low-entropy positions under a shared bound.
- `ScheduledBernoulli` ([Sahoo et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html)): Selects positions independently using the mask reveal probability from the noise schedule.

#### K policy

- `Fixed`: Requests a fixed number of positions per step.
- `BalancedBlkLen`: Divides the block length across steps, assigning any remainder to the earliest steps.
- `BalancedCeil`: Divides the remaining positions by the remaining steps and rounds up.
- `BalancedCeilThreshold`: Uses the same rounded-up share and includes positions whose scores equal or exceed the threshold.
- `Threshold`: Requests all updatable positions whose scores strictly exceed the threshold, with a fallback to the highest-scoring updatable position.

#### Update strategy

- `Resample`: Updates selected positions and keeps them available for later updates.
- `Commit`: Updates and freezes selected positions.
- `CommitUnmasked`: Freezes selected positions that receive a token other than MASK.
- `RenoiseUniform` ([DiffusionGemma Team, 2026](https://arxiv.org/abs/2608.00146)): Updates selected positions and replaces unselected noise positions with uniform noise.

#### Noise schedule

- `Linear`: Increases the clean-token mixture weight linearly from zero to one.
- `Cosine` ([Nichol and Dhariwal, 2021](https://proceedings.mlr.press/v139/nichol21a.html)): Increases the clean-token mixture weight along a cosine curve.

#### Reverse kernel

- `AncestralUniform` ([Hoogeboom et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html)): Computes reverse transition logits for uniform diffusion.

#### Logits processor

- `PenaltyFrequency`: Subtracts a penalty for each occurrence of a token in the committed output.
- `PenaltyPresence`: Subtracts a penalty from tokens seen in the committed output.
- `PenaltyRepetition`: Applies sign-dependent scaling to logits of tokens seen in the committed output.
- `PenaltyLength`: Increases designated stop-token logits as the output grows.
- `BiasThinkEnd`: Increases the end-of-thinking token's logit until that token appears in the committed output or the current block.

#### Stopping criterion

- `Patience` ([DiffusionGemma Team, 2026](https://arxiv.org/abs/2608.00146)): Stops after the argmax predictions match for the required number of consecutive steps.
- `MeanEntropy` ([DiffusionGemma Team, 2026](https://arxiv.org/abs/2608.00146)): Stops when mean token entropy falls below a threshold.
- `And`: Stops when both criteria are met.

## Decoding configuration

Each row shows how to configure a decoder.

### Masked diffusion

- Confidence top-k ([Chang et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.pdf))
- Confidence threshold ([Clover LowConfidence](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/d7fc9c15baa685238a559e8823621abd609c2593/modeling_clover_moe.py#L914-L935))
- Random-order ([Hoogeboom et al., 2022](https://openreview.net/pdf?id=Lm8T39vLDTE))
- Masked ancestral w/linear schedule ([Austin et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html), [Sahoo et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html))
- Entropy-bounded unmasking (EB-Sampler) ([Ben-Hamu et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html))

| Method                                 | Compatible with                                                                                 | Token sampler   | Position sampler               | K policy           | Update strategy           | Logits processor                                                                                                                                                                                                            |
|----------------------------------------|-------------------------------------------------------------------------------------------------|-----------------|--------------------------------|--------------------|---------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Confidence top-k                       | LLaDA `low_confidence` (temperature=0)                                                          | `Argmax()`      | `ConfidenceProb(k_policy)`     | `BalancedBlkLen()` | `CommitUnmasked(mask_id)` | —                                                                                                                                                                                                                           |
| Confidence threshold                   | Clover `low_confidence` (`do_sample=False`)<br>`blk_len=num_steps=32`<br>`max_new_tokens=24576` | `Argmax()`      | `ConfidenceProb(k_policy)`     | `Threshold(0.95)`  | `Commit()`                | `SuppressTokensLogitsProcessor([mask_id])`<br>`PenaltyPresence(0.9)`<br>`PenaltyRepetition(1.05)`<br>`PenaltyLength(list({*eos_ids, pad_id}), 10.0, 8192, 8192)`<br>`BiasThinkEnd(think_end_id, mask_id, 10.0, 4096, 4096)` |
| Random-order                           | LLaDA `random` (temperature=0)                                                                  | `Argmax()`      | `Random(k_policy)`             | `BalancedBlkLen()` | `CommitUnmasked(mask_id)` | —                                                                                                                                                                                                                           |
| Masked ancestral w/linear schedule     | —                                                                                               | `Categorical()` | `ScheduledBernoulli(Linear())` | —                  | `Commit()`                | —                                                                                                                                                                                                                           |
| Entropy-bounded unmasking (EB-Sampler) | —                                                                                               | `Categorical()` | `EntropyBound(entropy_bound)`  | —                  | `Commit()`                | —                                                                                                                                                                                                                           |


### Uniform diffusion

- Greedy
- Adaptive ([von Rütte et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3dd84aeae46ad92cdff18b3c9d68ab21-Abstract-Conference.html))
- Confidence ([von Rütte et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3dd84aeae46ad92cdff18b3c9d68ab21-Abstract-Conference.html))
- Uniform ancestral ([Hoogeboom et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html))
- Entropy-bounded denoising ([Ben-Hamu et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html), [DiffusionGemma Team, 2026](https://arxiv.org/abs/2608.00146))

| Method                              | Compatible with   | Token sampler                    | Position sampler              | K policy                           | Update strategy    | Reverse kernel                     | Logits processor                                                            | Final sampler | Stopping criterion                     |
|-------------------------------------|-------------------|----------------------------------|-------------------------------|------------------------------------|--------------------|------------------------------------|-----------------------------------------------------------------------------|---------------|----------------------------------------|
| Greedy                              | Sumi `greedy`     | `Argmax()`                       | `All()`                       | —                                  | `Resample()`       | —                                  | —                                                                           | —             | —                                      |
| Adaptive                            | Sumi `adaptive`   | `Argmax()`                       | `ConfidenceGainMax(k_policy)` | `Fixed(ceil(blk_len / num_steps))` | `Resample()`       | —                                  | —                                                                           | `Argmax()`    | —                                      |
| Adaptive                            | Sumi `adaptive`   | `Categorical(`<br>`temperature)` | `ConfidenceGainMax(k_policy)` | `Fixed(ceil(blk_len / num_steps))` | `Resample()`       | —                                  | —                                                                           | `Argmax()`    | —                                      |
| Confidence                          | Sumi `confidence` | `Argmax()`                       | `ConfidenceGainMax(k_policy)` | `BalancedCeilThreshold(threshold)` | `Commit()`         | —                                  | —                                                                           | —             | —                                      |
| Confidence                          | Sumi `confidence` | `Argmax()`                       | `ConfidenceGainMax(k_policy)` | `BalancedCeil()`                   | `Commit()`         | —                                  | —                                                                           | —             | —                                      |
| Confidence                          | Sumi `confidence` | `Categorical(`<br>`temperature)` | `ConfidenceGainMax(k_policy)` | `BalancedCeilThreshold(threshold)` | `Commit()`         | —                                  | —                                                                           | —             | —                                      |
| Confidence                          | Sumi `confidence` | `Categorical(`<br>`temperature)` | `ConfidenceGainMax(k_policy)` | `BalancedCeil()`                   | `Commit()`         | —                                  | —                                                                           | —             | —                                      |
| Uniform ancestral w/linear schedule | Sumi `ancestral`  | `Categorical()`                  | `All()`                       | —                                  | `Resample()`       | `AncestralUniform(`<br>`Linear())` | —                                                                           | —             | —                                      |
| Entropy-bounded denoising           | DiffusionGemma    | `Categorical()`                  | `EntropyBound(0.1)`           | —                                  | `RenoiseUniform()` | —                                  | `LinearTemperature`<br>`ScheduleLogitsProcessor(`<br>`0.4, 0.8, num_steps)` | `Argmax()`    | `And(Patience(1), MeanEntropy(0.005))` |

## License

This library is mainly developed by [Hiroyuki Deguchi](https://sites.google.com/view/hdeguchi) and licensed under the [MIT License](https://github.com/tohoku-nlp/fudec/blob/main/LICENSE).
