# XLM-R duration loss-weight ablation v3 (validation selection)

NVIDIA GeForce RTX 5090, bf16 autocast, batch 32, max length 128, 8 epochs, model seeds 42, 43, 44 (data seed 42), duration labels counted in words. Mean ± sd across seeds, each run at its best validation-F1 epoch. **Validation only; the test split was not used to select the weight.**

| λ_sw | λ_dur | Val switch F1 | Val duration acc. | F1 − control | Best epochs | Guard |
|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | 0.6050 ± 0.0061 | 62.73 ± 0.55% | +0.0000 ± 0.0000 | 8 7 6 | pass |
| 1 | 0.5 | 0.6272 ± 0.0023 | 63.20 ± 1.24% | +0.0221 ± 0.0071 | 6 7 5 | pass |
| 1 | 0.3 | 0.6326 ± 0.0014 | 64.11 ± 0.47% | +0.0276 ± 0.0053 | 4 5 5 | pass |
| 1 | 0.2 | 0.6364 ± 0.0013 | 64.63 ± 0.27% | +0.0314 ± 0.0068 | 5 5 5 | pass |
| 1 | **0.125** | 0.6387 ± 0.0021 | 64.78 ± 0.17% | +0.0337 ± 0.0063 | 4 5 5 | pass |
| 1 | 0 | 0.6362 ± 0.0020 | 27.01 ± 3.21% | +0.0311 ± 0.0053 | 4 4 5 | reference only |

Duration guard: mean validation duration accuracy ≥ 61.73% (1.0 control mean minus 1 pp). F1 − control is the paired difference per seed.

Selected: **λ_dur = 0.125**.
Every other eligible weight is more than one seed sd below the selected weight's mean F1.

Switch-only reference (λ_dur = 0, never selected): paired F1 difference vs the selected weight -0.0025 ± 0.0010 → **reference worse**. Its duration head is untrained, so its duration accuracy is not meaningful.

Rule: The lambda_dur = 0 switch-only reference is never selected or used for later training. It counts as clearly better (or worse) than the selected weight only if the mean of the paired per-seed switch-F1 differences (reference minus selected) is larger in magnitude than their sd; otherwise it is a tie within seed noise. A claim about the duration task as a whole requires the same verdict on both backbones.
