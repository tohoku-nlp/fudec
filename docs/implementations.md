# Implementations

## Models

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.models.llada.Llada Nie et al., 2025 <https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html>
   ~fudec.models.diffusion_gemma.DiffusionGemma DiffusionGemma Team, 2026 <https://arxiv.org/abs/2608.00146>
   ~fudec.models.sumi.Sumi Ye et al., 2026 <https://arxiv.org/abs/2606.19005>
   ~fudec.models.clover.Clover DiffuSpace Technical Team, 2026 <https://arxiv.org/abs/2611.24636>
```

## Token samplers

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.tokens.Argmax
   ~fudec.samplers.tokens.Categorical
```

## Position samplers

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.positions.All
   ~fudec.samplers.positions.Random Hoogeboom et al., 2022 <https://openreview.net/pdf?id=Lm8T39vLDTE>
   ~fudec.samplers.positions.ConfidenceProb Chang et al., 2022 <https://openaccess.thecvf.com/content/CVPR2022/papers/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.pdf>
   ~fudec.samplers.positions.ConfidenceGainMax von Rütte et al., 2026 <https://proceedings.iclr.cc/paper_files/paper/2026/hash/3dd84aeae46ad92cdff18b3c9d68ab21-Abstract-Conference.html>
   ~fudec.samplers.positions.EntropyBound Ben-Hamu et al., 2025 <https://proceedings.neurips.cc/paper_files/paper/2025/hash/510e22f4a2da5212a64f1591736e2eaf-Abstract-Conference.html>
   ~fudec.samplers.positions.ScheduledBernoulli Sahoo et al., 2024 <https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html>
```

## K policies

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.topk.Fixed
   ~fudec.samplers.topk.BalancedBlkLen
   ~fudec.samplers.topk.BalancedCeil
   ~fudec.samplers.topk.BalancedCeilThreshold
   ~fudec.samplers.topk.Threshold
```

## Update strategies

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.updates.Resample
   ~fudec.samplers.updates.Commit
   ~fudec.samplers.updates.CommitUnmasked
   ~fudec.samplers.updates.RenoiseUniform DiffusionGemma Team, 2026 <https://arxiv.org/abs/2608.00146>
```

## Noise schedules

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.schedules.Linear
   ~fudec.samplers.schedules.Cosine Nichol and Dhariwal, 2021 <https://proceedings.mlr.press/v139/nichol21a.html>
```

## Reverse kernels

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.samplers.kernels.AncestralUniform Hoogeboom et al., 2021 <https://proceedings.neurips.cc/paper_files/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html>
```

## Logits processors

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.logits_processors.PenaltyFrequency
   ~fudec.logits_processors.PenaltyPresence
   ~fudec.logits_processors.PenaltyRepetition
   ~fudec.logits_processors.PenaltyLength
   ~fudec.logits_processors.BiasThinkEnd
```

## Stopping criteria

```{eval-rst}
.. autosummary-with-references::
   :signatures: none

   ~fudec.stopping.Patience DiffusionGemma Team, 2026 <https://arxiv.org/abs/2608.00146>
   ~fudec.stopping.MeanEntropy DiffusionGemma Team, 2026 <https://arxiv.org/abs/2608.00146>
   ~fudec.stopping.And
```
