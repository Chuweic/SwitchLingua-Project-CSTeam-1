# Final performance (v3)

Test split, 3729 utterances from 14 English-pivot pairs; mean ± sd over model seeds [42, 43, 44]. The weight was selected on validation only and each model was scored on test once.

| Model | λ_dur | Anticipatory F1 | Precision | Recall | Macro acc. (inter/intra) | Duration acc. | Balanced dur. acc. | σ_universality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive current-token baseline | – | 0.4943 | 0.4650 | 0.5275 | – | 62.16% | – | 0.0405 |
| XLM-R: multitask, selected on validation | 0.125 | 0.6391 ± 0.0013 | 0.6393 ± 0.0036 | 0.6390 ± 0.0042 | 0.7548 ± 0.0027 | 65.51% ± 0.07 | 0.5758 ± 0.0120 | 0.0631 ± 0.0022 |
| XLM-R: multitask, equal-weight control | 1 | 0.6065 ± 0.0066 | 0.6073 ± 0.0064 | 0.6059 ± 0.0161 | 0.7395 ± 0.0107 | 63.52% ± 0.39 | 0.5719 ± 0.0069 | 0.0701 ± 0.0034 |
| XLM-R: switch-only reference | 0 | 0.6356 ± 0.0015 | 0.6355 ± 0.0156 | 0.6361 ± 0.0129 | 0.7550 ± 0.0078 | – | – | 0.0630 ± 0.0010 |
| XLM-R: duration-only reference | 1 | – | – | – | – | 64.26% ± 0.45 | 0.5388 ± 0.0207 | – |
| mBERT: multitask, selected on validation | 0.125 | 0.6372 ± 0.0027 | 0.6525 ± 0.0070 | 0.6227 ± 0.0091 | 0.7434 ± 0.0063 | 64.96% ± 0.50 | 0.5809 ± 0.0126 | 0.0629 ± 0.0011 |
| mBERT: multitask, equal-weight control | 1 | 0.6093 ± 0.0037 | 0.6294 ± 0.0050 | 0.5906 ± 0.0109 | 0.7293 ± 0.0071 | 62.77% ± 0.42 | 0.5725 ± 0.0078 | 0.0674 ± 0.0027 |
| mBERT: switch-only reference | 0 | 0.6352 ± 0.0065 | 0.6341 ± 0.0113 | 0.6365 ± 0.0098 | 0.7534 ± 0.0080 | – | – | 0.0607 ± 0.0046 |
| mBERT: duration-only reference | 1 | – | – | – | – | 65.22% ± 0.20 | 0.5577 ± 0.0114 | – |

## Paired comparisons (per-seed differences)

| Backbone | Comparison | F1 | Duration acc. | σ_universality | Verdict |
|---|---|---:|---:|---:|---|
| XLM-R | selected − 1.0 control | 0.0326 ± 0.0053 | 1.99% ± 0.45 | -0.0070 ± 0.0045 | |
| XLM-R | switch-only − selected | -0.0035 ± 0.0006 | – | -0.0001 ± 0.0030 | reference worse |
| mBERT | selected − 1.0 control | 0.0279 ± 0.0038 | 2.19% ± 0.85 | -0.0044 ± 0.0038 | |
| mBERT | switch-only − selected | -0.0020 ± 0.0070 | – | -0.0023 ± 0.0042 | tie |

## Universality

Lowest σ: **naive current-token baseline** (0.0405). Tied with it (means differ by less than the larger seed sd): none.

Lowest σ among learned models: **mBERT, switch-only reference (λ_dur = 0)** (0.0607 ± 0.0046). Tied with it: mBERT, multitask, selected on validation (λ_dur = 0.125), XLM-R, switch-only reference (λ_dur = 0), XLM-R, multitask, selected on validation (λ_dur = 0.125).

*The naive baseline is the most uniform only because it is uniformly weak: every learned model beats it on the number of pairs given in per_pair.pairs_above_naive, and a low sigma is only meaningful alongside a high F1. Compare learned models with lowest_among_learned_models.*

| Model | Worst-pair F1 | Best-pair F1 | Mean pair F1 | σ / mean | Pairs above naive |
|---|---:|---:|---:|---:|---:|
| naive current-token baseline | 0.402 | 0.568 | 0.496 | 0.082 | – |
| XLM-R, multitask, selected on validation (λ_dur = 0.125) | 0.566 | 0.767 | 0.652 | 0.097 | 14 |
| XLM-R, multitask, equal-weight control (λ_dur = 1) | 0.522 | 0.741 | 0.621 | 0.113 | 14 |
| XLM-R, switch-only reference (λ_dur = 0) | 0.562 | 0.761 | 0.649 | 0.097 | 14 |
| mBERT, multitask, selected on validation (λ_dur = 0.125) | 0.555 | 0.767 | 0.649 | 0.097 | 14 |
| mBERT, multitask, equal-weight control (λ_dur = 1) | 0.534 | 0.749 | 0.624 | 0.108 | 14 |
| mBERT, switch-only reference (λ_dur = 0) | 0.564 | 0.766 | 0.648 | 0.094 | 14 |

## Burstiness (duration head)

Naive baseline duration accuracy: 62.16%.

| Backbone | Selected λ_dur | Duration acc. | − naive (pp) | − majority class (pp) | Balanced acc. | Recall short / medium / long |
|---|---:|---:|---:|---:|---:|---|
| XLM-R | 0.125 | 65.51% ± 0.07 | +3.35 | +13.06 | 0.5758 ± 0.0120 | 0.85 / 0.32 / 0.56 |
| mBERT | 0.125 | 64.96% ± 0.50 | +2.80 | +12.52 | 0.5809 ± 0.0126 | 0.82 / 0.34 / 0.59 |

### Multitask vs duration-only reference (paired per-seed test differences)

| Backbone | Comparison | Duration acc. | Balanced acc. | Verdict |
|---|---|---:|---:|---|
| XLM-R | selected multitask − duration-only | 1.24% ± 0.46 | 0.0370 ± 0.0106 | multitask better |
| XLM-R | 1.0 control − duration-only | -0.74% ± 0.75 | 0.0331 ± 0.0231 | tie |
| mBERT | selected multitask − duration-only | -0.26% ± 0.48 | 0.0232 ± 0.0185 | tie |
| mBERT | 1.0 control − duration-only | -2.45% ± 0.37 | 0.0148 ± 0.0138 | multitask worse |

Claim about multitask learning as a whole: **none: the backbones disagree (pre-registered rule)**.

Rule: A multitask model counts as clearly better (or worse) at burst-length prediction than the duration-only reference (lambda_sw = 0, lambda_dur = 1) only if the mean of the paired per-seed test duration-accuracy differences (multitask minus duration-only) is larger in magnitude than their sd; otherwise it is a tie within seed noise. A claim about multitask learning as a whole requires the same verdict on both backbones. The duration-only reference was added after the main test results were seen; this rule was fixed before its own results.

## Progress since Update 2 (test)

| Stage | Model | λ_dur | Seeds | Duration unit | F1 | Duration acc. | σ_universality |
|---|---|---:|---:|---|---:|---:|---:|
| Update 2 (Colab, FP32) | XLM-R | 0.2 | 1 | XLM-R sub-word | 0.6318 | 62.49% | 0.0700 |
| Final | XLM-R | 0.125 | 3 | word | 0.6391 ± 0.0013 | 65.51% ± 0.07 | 0.0631 ± 0.0022 |
| Final | mBERT | 0.125 | 3 | word | 0.6372 ± 0.0027 | 64.96% ± 0.50 | 0.0629 ± 0.0011 |

## Qualitative: recall by switch type (selected weight)

| Backbone | Inter-sentential | Intra-sentential | Tag | Macro (inter + intra) | Macro (all three) |
|---|---:|---:|---:|---:|---:|
| XLM-R | 0.975 ± 0.002 | 0.535 ± 0.006 | 0.929 ± 0.007 | 0.755 ± 0.003 | 0.813 ± 0.001 |
| mBERT | 0.973 ± 0.013 | 0.514 ± 0.010 | 0.929 ± 0.022 | 0.743 ± 0.006 | 0.805 ± 0.011 |

Details: `results/qualitative_analysis_v3/summary.json`.
