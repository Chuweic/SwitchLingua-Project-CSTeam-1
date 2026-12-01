# Handoff: rerun the duration loss-weight ablation on an RTX 5090

This brief is for a Claude Code session on a Linux/Windows machine with an NVIDIA RTX 5090. It picks up work started on the user's Mac. Read all of it before running anything.

## Ground rules from the user

- **Never `git commit`, `git push`, or otherwise write to the repo history or GitHub.** Edit files in the working tree only, and give the user the git commands to run themselves. (They explicitly revoked commit rights after an earlier session pushed without asking.)
- Ask the user before starting the long training runs. Confirm the open decisions in [Decisions to confirm](#decisions-to-confirm-with-the-user-before-the-full-run) first.
- Do not overwrite existing results. Earlier results, including `results/loss_weight_ablation_colab_fp32/`, stay as the historical Update 2 record. Write new results to new folders.

## Goal

Find the best duration-loss weight λ_dur (switch weight λ_sw fixed at 1.0) for the causal dual-head model. The candidates are **{1.0, 0.5, 0.3, 0.2, 0.125}**, with 1.0 as the equal-weight control. The rerun must use the **new word-based duration labels** and **several seeds**.

Why rerun: the Update 2 ablation (`results/loss_weight_ablation_colab_fp32/`, XLM-R, T4, FP32, one seed) selected 0.2 on validation F1 0.6299. But 0.3, 0.2 and 0.125 were within 0.001 F1 of each other, which is below single-seed run-to-run noise. Its duration labels also used the old sub-word definition, which has since changed (next section).

## What changed before this handoff (uncommitted on the Mac)

### Duration labels now count words, not sub-words

The duration class of an upcoming burst used to count backbone-specific sub-word tokens. XLM-R and mBERT therefore got different "correct" duration labels for the same text. Pre-split CJK words were the worst case, because XLM-R emits a standalone `▁` before every word. Example: in "I feel 好累 today" the Chinese burst is 2 jieba words, but XLM-R pieces it as `▁ 好 ▁ 累` (4, so medium) and mBERT as `好 累` (2, so short).

The classes now count **lexical words**: 1–2 short, 3–6 medium, 7+ long. Neutral punctuation is still skipped. Bursts are measured on the full word sequence, so truncation can't shorten them.

- `src/switchlingua_labels.py`:
  - adds `DURATION_UNIT = "word"` and `word_burst_lengths()`;
  - `build_predictive_labels()` takes optional `burst_lengths` (when omitted it keeps the old position counting, which `examples/compare_punctuation_policies.py` relies on for word-level sequences);
  - `encode_and_label()` passes word counts and adds `"duration_unit": "word"` to each record.
- Switch labels are **unchanged**.
- Tests: `tests/test_token_labels.py` has 3 new tests (multi-piece burst counted in words, truncation doesn't shorten a burst, burst-length helper). In `tests/test_german_french.py` one expectation moves from medium to short ("bonjour merci" is 2 words in 4 pieces). The suite passed on the Mac: **74 passed**.

### Measured effect

Measured on Approach C validation data (14 pairs, 150 rows per pair, 2 utterances per row, seed 42) with `examples/duration_label_agreement.py`; output in `results/duration_label_agreement.csv`:

| | XLM-R vs mBERT disagreement |
|---|---|
| Old sub-word labels | 770 of 9,239 shared switch events (**8.3%**); worst Hindi–English 18.8%, Cantonese–English 12.6% |
| New word labels | **0 (0%)**, as intended |

- The switch events themselves line up exactly between the two tokenizers (0 events found by only one of them).
- 13.6% of XLM-R duration labels changed class, 31.9% for Cantonese–English.
- Class balance shifts toward short: old XLM-R was 45.9 / 24.7 / 29.5% (short / medium / long), new is 53.1 / 23.9 / 23.1%. **Every duration accuracy reported before this change is outdated**, including the naive baseline's.

## Getting the code and data onto the 5090 machine

1. **Code.** The label change is uncommitted on the Mac. The user brings it over themselves, either by committing and pushing from the Mac and pulling here, or by copying the changed files. Check that the label change is present before doing anything else:

   ```bash
   python -c "from src.switchlingua_labels import DURATION_UNIT; assert DURATION_UNIT == 'word'"
   ```

   Files involved: `src/switchlingua_labels.py`, `tests/test_token_labels.py`, `tests/test_german_french.py`, `examples/duration_label_agreement.py`, `results/duration_label_agreement.csv`, and this doc.

2. **Python environment.** The RTX 5090 is Blackwell (compute capability 12.0) and needs a PyTorch build with CUDA 12.8 or newer; older wheels fail with "no kernel image is available". Install torch from the cu128 (or newer) index first, then the rest of `requirements.txt` (note `transformers>=4.38,<5`). Verify:

   ```bash
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.is_bf16_supported())"
   ```

3. **Data.** `data/processed/*.parquet` is gitignored. Copy the three files from the user, or download the team's public Drive folder with `gdown --folder https://drive.google.com/drive/folders/1W4y0YEtRhuCIa31Y591JgslPQya9AR5o -O data/processed`. Check the SHA-256 hashes:

   | File | SHA-256 |
   |---|---|
   | train.parquet | `51f50db2ebd48fae5fc30a0f7212fb7118c5255e317a2ef1bbe66318999991a4` |
   | validation.parquet | `0b89560665339b1b1b949e75ded89e09394d74424c181697b4d822ce8e9ca073` |
   | test.parquet | `a0e823191a6a2d54291d9bbe31f13ca52657f2a2f1561c10727763e2f3574ccb` |

4. Run `PYTHONPATH=. python -m pytest -q` (expect 74 passed).

5. Add `checkpoints/` and `*.pt` to `.gitignore`. They are **not** ignored today, and an XLM-R checkpoint is about 1.1 GB. This is a working-tree edit only; the user commits it.

## Task 1: write a local runner, `examples/loss_weight_ablation.py`

There's no Colab this time. Write a plain CLI script that runs on the 5090. Port the logic from the helper and sweep cells of `notebooks/loss_weight_ablation_colab.ipynb`, which is tested; that's where the BF16 autocast wrapper, record and loader builders, selection rule and metadata come from. Reuse `src/train.py` (`train_model`, `collect_predictions`, `summarize`, `tune_threshold`, `set_seed`) and `src/switchlingua_labels.py` (`records_from_parquet`, `load_fast_tokenizer`). **Don't** copy the notebook's Colab, Drive or "download zip" parts.

**Fixed settings**, identical for every run and matching all earlier experiments:
- Approach C (`punctuation_mode="neutral"`), the 14 pairs in `SELECTED_LANGUAGE_PAIRS`;
- 500 / 150 / 150 rows per pair, 2 utterances per row;
- 8 epochs, lr 5e-5, AdamW (weight decay 0.01), 10% warmup then linear decay, gradient clip 1.0, dropout 0.1;
- batch 32, max length 128;
- BF16 autocast (native on the 5090) with FP32 weights. Record the precision; don't mix precisions across runs.

**Seeds, which matter here:**
- `records_from_parquet(..., seed=...)` also decides **which rows are sampled** (`random_state=seed + offset`). Always build records with `data_seed = 42`, so every run sees the same train, validation and test rows.
- Vary only the model seed (default 42, 43, 44): call `set_seed(model_seed)` and reset the train loader's generator with `manual_seed(model_seed)` right before building each model.
- GPU kernels are not bitwise deterministic, so identical settings can still differ slightly. That's why several seeds are used.

**Per run** (one backbone × one model seed × one weight):
- `train_model(...)` restores the best validation-F1 epoch and returns its threshold.
- Write `results/loss_weight_ablation_v2/<backbone>/seed_<n>/duration_<w>.json` (weights written as `1p0`, `0p5`, `0p3`, `0p2`, `0p125`, as in the notebook). It holds the history, the best epoch, the threshold, validation F1 and duration accuracy at the best epoch, GPU name, minutes taken, and the metadata the notebook records (code commit, source and data hashes, versions, settings, `duration_unit`).
- Save the best-epoch weights to `checkpoints/loss_weight_ablation_v2/<backbone>/seed_<n>/duration_<w>.pt`. Disk is persistent here, so keep them all until the test stage finishes; delete unselected ones afterwards only if the user agrees.
- **Resume:** skip a run whose JSON already exists. Refuse to continue if the settings differ from `experiment_config.json` in that folder (same check as the notebook).
- **Don't read the test split in this stage.**

**Selection across seeds** (validation only, rule fixed before any results come in):
- For each weight, take the mean ± sd across seeds of validation F1 and duration accuracy, each at that run's best epoch.
- **Guard:** a weight is eligible only if its mean validation duration accuracy is no more than **1 percentage point** below the 1.0 control's mean.
- **Selected weight:** the eligible weight with the highest mean validation F1; ties go to higher mean duration accuracy.
- Also report, for each weight, the F1 difference from the control with its sd across seeds. If the top weights are within one sd of each other, say so; don't present the winner as clearly better.
- Write `selection.json`, `validation_summary.csv` and `validation_summary.md` per backbone.

**Test stage** (run once per backbone, after selection is written; separate command, e.g. `--stage test`):
- Load each seed's checkpoint for the selected weight, plus the 1.0 control if the user confirms that (see the decisions below). Use that run's own threshold.
- Score the test split with `collect_predictions` and `summarize`. Report overall F1, precision, recall, duration accuracy and σ_universality (std of per-pair F1), as mean ± sd across seeds, plus the per-pair table.
- Write `selected_test.json`. Refuse to run if it already exists.

**Extras the final report needs** (cheap to add while writing the runner):
- **Duration confusion matrix:** short/medium/long, from `collect_predictions(...)["duration_predictions"/"duration_targets"]`, plus per-class accuracy. This answers the final checklist's "did multitask help burstiness" question.
- **Figures** (matplotlib PNGs under `results/loss_weight_ablation_v2/<backbone>/figures/`): mean ± sd validation F1 and duration accuracy for each weight, as two separate panels rather than one dual-axis chart; and per-epoch validation curves.

Before the full run, do a **smoke run**: 2 weights, 1 epoch, about 10 rows per pair, written to a `*_smoke` folder. Run the whole pipeline end to end, including the test stage, then delete the smoke folder.

## Task 2: run it (after the user says go)

Suggested order:
1. Naive baseline with the new labels. It's CPU-fast, and the report needs an updated baseline row because duration labels changed. Write to a new file:

   ```bash
   PYTHONPATH=. python -m src.naive_baseline --punctuation-mode neutral --output results/naive_baseline_14pairs_neutral_wordduration.json
   ```

2. XLM-R: 3 seeds × 5 weights = 15 runs.
3. mBERT: 3 seeds × 5 weights = 15 runs, if the user wants both backbones.

**Time estimates:** on a Colab T4 (FP32), one 8-epoch run took about 32 min for XLM-R and about 24 min for mBERT. The 5090 with BF16 should be several times faster, but that's **unmeasured**. Time the smoke run and the first full run, then tell the user the projected total before continuing. Log progress to a file so the user can check on it.

## Decisions to confirm with the user before the full run

1. **Backbones:** XLM-R only (like the Update 2 ablation), or XLM-R and mBERT? The final paper compares backbones under one weight setting, so both is recommended.
2. **Seeds:** 3 seeds (42, 43, 44) is the default. More only if time allows.
3. **Which test runs:** test the selected weight only (strict protocol), or the selected weight **and** the 1.0 control? The control's test score lets the paper claim that the lower weight helps on held-out data. If yes, record that it was decided before seeing any test numbers.
4. **Grid:** keep {1.0, 0.5, 0.3, 0.2, 0.125}, or extend? The Update 2 F1 was still flat at 0.125, so the user might want, for example, 0.05.

## Where the results go

- Results go under `results/loss_weight_ablation_v2/`. Report them as **separate from** the Update 2 table, since the labels, seeds and hardware all changed.
- They feed these parts of the final report (due Dec 7):
  - the loss-weight section (mean ± sd table);
  - the final performance synthesis (test F1 and duration accuracy);
  - the σ_universality comparison;
  - a "changes since Update 2" note: word-based duration labels, multi-seed selection, and the 8.3% → 0% label agreement.
- When finished, give the user the exact `git add` file list and commit and push commands **without running them**. Leave out checkpoints and smoke outputs.
