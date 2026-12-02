# mBERT duration loss-weight ablation v3 (validation selection)

NVIDIA GeForce RTX 5090, bf16 autocast, batch 32, max length 128, 8 epochs, model seeds 42, 43, 44 (data seed 42), duration labels counted in words. Mean ± sd across seeds, each run at its best validation-F1 epoch. **Validation only; the test split was not used to select the weight.**

| λ_sw | λ_dur | Val switch F1 | Val duration acc. | F1 − control | Best epochs | Guard |
|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | 0.6035 ± 0.0012 | 61.83 ± 0.30% | +0.0000 ± 0.0000 | 4 5 4 | pass |
| 1 | 0.5 | 0.6219 ± 0.0030 | 63.07 ± 1.40% | +0.0184 ± 0.0034 | 3 4 4 | pass |
| 1 | 0.3 | 0.6287 ± 0.0033 | 62.89 ± 0.65% | +0.0252 ± 0.0025 | 4 4 3 | pass |
| 1 | 0.2 | 0.6319 ± 0.0010 | 63.61 ± 0.63% | +0.0284 ± 0.0004 | 3 4 3 | pass |
| 1 | **0.125** | 0.6334 ± 0.0022 | 63.47 ± 0.88% | +0.0299 ± 0.0016 | 4 4 3 | pass |
| 1 | 0 | 0.6308 ± 0.0040 | 33.56 ± 7.80% | +0.0273 ± 0.0036 | 3 3 3 | reference only |

Duration guard: mean validation duration accuracy ≥ 60.83% (1.0 control mean minus 1 pp). F1 − control is the paired difference per seed.

Selected: **λ_dur = 0.125**.
Not a clear winner: 0.2 (gap 0.0015) is within one seed sd of the selected weight's mean validation F1.

Switch-only reference (λ_dur = 0, never selected): paired F1 difference vs the selected weight -0.0025 ± 0.0020 → **reference worse**. Its duration head is untrained, so its duration accuracy is not meaningful.

Rule: The lambda_dur = 0 switch-only reference is never selected or used for later training. It counts as clearly better (or worse) than the selected weight only if the mean of the paired per-seed switch-F1 differences (reference minus selected) is larger in magnitude than their sd; otherwise it is a tie within seed noise. A claim about the duration task as a whole requires the same verdict on both backbones.
