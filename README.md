# SwitchLingua Project — CS Team 1

This project studies whether code-switching can be predicted in a real-time, prefix-only setting. At token `t`, the system uses only the observed prefix `x₁, ..., xₜ` to predict whether token `t+1` changes language and how long the upcoming language segment will be.

## Goal

The goal is to evaluate whether multilingual models can anticipate code-switching consistently across diverse language pairs (*universality*).

The project includes two tasks:

1. **Switch prediction:** predict whether `LID(t+1) != LID(t)`.
2. **Duration prediction:** when a switch occurs, predict whether the upcoming segment is short (1–2 words), medium (3–6), or long (7+).

## Final results

Test split, 3,729 utterances from 14 English-pivot pairs, mean ± sd over model seeds 42, 43, 44. The duration-loss weight λ_dur was selected on validation only, and every model was scored on the test split once. Source: [`results/final_performance_v3.md`](results/final_performance_v3.md) (machine-readable: [`results/final_performance_v3.json`](results/final_performance_v3.json)).

| Model | λ_sw | λ_dur | Anticipatory F1 | Macro acc. (inter/intra) | Duration acc. | Balanced duration acc. | σ_universality |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive current-token baseline | – | – | 0.494 | – | 62.2% | – | 0.041 |
| **XLM-R, multitask (selected)** | 1 | **0.125** | **0.639 ± 0.001** | 0.755 ± 0.003 | **65.5 ± 0.1%** | 0.576 ± 0.012 | 0.063 ± 0.002 |
| XLM-R, multitask (equal-weight control) | 1 | 1 | 0.607 ± 0.007 | 0.740 ± 0.011 | 63.5 ± 0.4% | 0.572 ± 0.007 | 0.070 ± 0.003 |
| XLM-R, switch-only reference | 1 | 0 | 0.636 ± 0.002 | 0.755 ± 0.008 | – | – | 0.063 ± 0.001 |
| XLM-R, duration-only reference | 0 | 1 | – | – | 64.3 ± 0.5% | 0.539 ± 0.021 | – |
| **mBERT, multitask (selected)** | 1 | **0.125** | **0.637 ± 0.003** | 0.743 ± 0.006 | **65.0 ± 0.5%** | 0.581 ± 0.013 | 0.063 ± 0.001 |
| mBERT, multitask (equal-weight control) | 1 | 1 | 0.609 ± 0.004 | 0.729 ± 0.007 | 62.8 ± 0.4% | 0.573 ± 0.008 | 0.067 ± 0.003 |
| mBERT, switch-only reference | 1 | 0 | 0.635 ± 0.007 | 0.753 ± 0.008 | – | – | 0.061 ± 0.005 |
| mBERT, duration-only reference | 0 | 1 | – | – | 65.2 ± 0.2% | 0.558 ± 0.011 | – |

A reference's untrained head is not scored: the switch-only model has no duration numbers and the duration-only model has no switch numbers. *Macro acc.* is the switch recall averaged equally over inter- and intra-sentential switches (see [Qualitative Analysis](#qualitative-analysis)); it needs per-switch types, so the naive baseline has none.

**Main findings.**

1. **A small duration weight works best.** Validation switch F1 rises steadily as λ_dur falls from 1.0 to 0.125 and is flat between 0 and 0.2 (differences within 1–2 seed sd). Both backbones select λ_dur = 0.125. Against the equal-weight control it gains +0.033 ± 0.005 (XLM-R) and +0.028 ± 0.004 (mBERT) test F1 and +2.0 / +2.2 points of duration accuracy.
2. **The duration task costs nothing in switch F1.** The switch-only reference is worse than the selected model on XLM-R (−0.0035 ± 0.0006) and tied on mBERT (−0.0020 ± 0.0070). Under the pre-registered rule the backbones disagree, so we make no claim that the duration loss *improves* switch prediction.
3. **Burstiness is only partly learned.** The selected models beat the naive baseline by about 3 points and the majority class ("short") by about 13 points of duration accuracy, but balanced accuracy is only about 0.58. Against the duration-only reference, multitask learning is better on XLM-R (+1.24 ± 0.46 points) and tied on mBERT (−0.26 ± 0.48), so there is no overall claim on accuracy. Exploratory: the duration-only model defaults to "short" (medium-burst recall 0.18–0.19), while the multitask model finds medium bursts more often (0.32–0.34) and has higher balanced accuracy on both backbones.
4. **Universality.** The naive baseline has the lowest σ only because it is uniformly weak: both selected models beat it on all 14 pairs, and their worst pair (about 0.56) roughly equals the baseline's best (0.57). Among learned models, the selected and switch-only models tie for the lowest σ (0.061–0.063), and the λ_dur = 1.0 control is the least uniform. Cross-script pairs reach F1 0.69 and same-script pairs 0.61.
5. **Inter- vs intra-sentential.** The model catches almost every inter-sentential switch (recall 0.97) and tag switch (0.93) but only about half of the intra-sentential ones (0.51–0.54; 0.59–0.60 after removing suspect label errors). Averaged equally over the two types, accuracy is 0.743–0.755 (0.805–0.813 with tag switches). Most false alarms come at sentence ends. Details: [`results/qualitative_analysis_v3/summary.md`](results/qualitative_analysis_v3/summary.md).

![Recall by switch type and precision by location](results/qualitative_analysis_v3/figures/switch_type_and_location.png)

### Changes since Update 2

| Change | Why |
|---|---|
| Duration is counted in **words**, not model sub-words | XLM-R and mBERT now share identical duration targets (sub-word labels disagreed on 8.3% of switch events). |
| Language-specific word segmentation (see [Word segmentation](#word-segmentation)) | Japanese was split into single characters, Cantonese words were broken by a Mandarin dictionary, Vietnamese spaces mark syllables, and Korean particles were split from English words. |
| The model reads the **original text**; sub-words are mapped to words by character offsets | Pre-split input made XLM-R insert a word-start marker before every Chinese/Japanese word (Japanese input was 2.3× longer and 15 test utterances were truncated). |
| Hindi–English keeps only rows written in Devanagari | Romanized Hindi was labelled English, so 59% of Hindi–English test utterances had no labelled switch. |
| Utterances repeated across splits are dropped | 3 train/validation and 3 validation/test duplicates. |
| 3 model seeds, both backbones, a pre-registered selection rule, test scored once | Update 2 was one seed on one backbone. |
| Switch-only and duration-only references | Separate the effect of each task on the other. |
| Qualitative analysis, live demo, consolidated Performance JSON | Final-project checklist. |

| Stage (test) | Model | λ_dur | Seeds | Duration unit | F1 | Duration acc. | σ |
|---|---|---:|---:|---|---:|---:|---:|
| Update 2 (Colab, FP32) | XLM-R | 0.2 | 1 | XLM-R sub-word | 0.632 | 62.5% | 0.070 |
| **Final** | XLM-R | 0.125 | 3 | word | **0.639 ± 0.001** | **65.5 ± 0.1%** | **0.063 ± 0.002** |
| **Final** | mBERT | 0.125 | 3 | word | **0.637 ± 0.003** | 65.0 ± 0.5% | **0.063 ± 0.001** |

The two stages use different labels, so this comparison is indicative only; the clean comparisons are the ones within the final runs.

## Setup and Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest -q
```

Expected result:

```text
102 passed
```

The final runs used Python 3.13, PyTorch 2.14.1 (CUDA 13.0), Transformers 4.57.6, and one NVIDIA RTX 5090 with BF16 autocast. The word-segmentation and language-ID packages define the labels, so `requirements.txt` pins them to the exact versions used (each results folder also records them in `experiment_config.json`).

**Data.** The project uses `Shelton1013/SwitchLingua_text` from Hugging Face. The processed splits are gitignored; download them from the team's Drive folder and check the hashes (the runner refuses other files unless `--allow-other-data` is passed):

```bash
gdown --folder https://drive.google.com/drive/folders/1W4y0YEtRhuCIa31Y591JgslPQya9AR5o -O data/processed
sha256sum data/processed/*.parquet
```

| File | SHA-256 |
|---|---|
| `train.parquet` | `51f50db2ebd48fae5fc30a0f7212fb7118c5255e317a2ef1bbe66318999991a4` |
| `validation.parquet` | `0b89560665339b1b1b949e75ded89e09394d74424c181697b4d822ce8e9ca073` |
| `test.parquet` | `a0e823191a6a2d54291d9bbe31f13ca52657f2a2f1561c10727763e2f3574ccb` |

**Checkpoints** (`checkpoints/`, about 0.7 GB per mBERT run and 1.1 GB per XLM-R run) are not in git. On the training machine they are symlinks to external storage.

## Reproducing the final results

Run from the repository root. The sweep trains 6 weights × 3 seeds = 18 models per backbone (about 3 minutes each on an RTX 5090). Both backbones can train at the same time; set `OMP_NUM_THREADS=4` so the two processes do not compete for CPU threads.

```bash
# 1. Naive baseline (CPU, seconds)
PYTHONPATH=. python -m src.naive_baseline --punctuation-mode neutral --preprocessing v3 \
  --output results/naive_baseline_14pairs_neutral_v3.json

# 2. Loss-weight sweep: trains on train, picks each run's epoch and threshold on validation, then
#    selects λ_dur on validation. The test split is not read.
for b in xlmr mbert; do
  OMP_NUM_THREADS=4 PYTHONPATH=. python examples/loss_weight_ablation.py \
    --stage sweep --backbone $b --weights 1.0 0.5 0.3 0.2 0.125 0.0
done

# 3. Score the selected weight, the 1.0 control and the switch-only reference on test, once
for b in xlmr mbert; do
  PYTHONPATH=. python examples/loss_weight_ablation.py --stage test --backbone $b --test-control --test-reference
done

# 4. Duration-only reference (λ_sw = 0, λ_dur = 1; epoch chosen by validation duration accuracy)
for b in xlmr mbert; do
  PYTHONPATH=. python examples/loss_weight_ablation.py --stage sweep --backbone $b --switch-weight 0
  PYTHONPATH=. python examples/loss_weight_ablation.py --stage test  --backbone $b --switch-weight 0
done

# 5. Qualitative analysis and the consolidated Performance JSON (read saved files only)
PYTHONPATH=. python examples/qualitative_analysis.py --preprocessing v3
PYTHONPATH=. python examples/build_performance_json.py --preprocessing v3
```

The test stage refuses to run twice for the same results folder. `--stage figures` redraws every figure from the saved JSON files without training or scoring, and `--smoke` runs a tiny end-to-end check in `*_smoke` folders.

**Selection rule (fixed before any results).** For each λ_dur, average validation switch F1 and duration accuracy over the seeds, each at that run's best validation-F1 epoch. A weight is eligible if its mean duration accuracy is at most 1 point below the λ_dur = 1.0 control. The eligible weight with the highest mean F1 is selected. λ_dur = 0 is a reference only and is never selected or used for later training.

**Reference rules.** A reference counts as clearly better or worse than the selected model only if the mean paired per-seed difference is larger than its sd; otherwise it is a tie. A claim about a task as a whole needs the same verdict on both backbones. The duration-only reference was added after the main test results were seen; its rule (`DURATION_REFERENCE_RULE` in `examples/build_performance_json.py`) was fixed before its own results.

### Live demo

The demo loads the λ_dur = 0.125 checkpoint (never the switch-only reference) and the switch threshold tuned on validation. It runs on CPU when no GPU is present.

```bash
# One prefix
PYTHONPATH=. python examples/demo.py --text "我今天好开心，因为我的"
# Replay a sentence as if it were being typed; each prefix is tokenized on its own
PYTHONPATH=. python examples/demo.py --stream --language Chinese \
  --text "春天终于来了，北京的气温变得很舒服。 I can really feel the difference, 真的很好。"
# Type prefixes interactively (empty line quits)
PYTHONPATH=. python examples/demo.py --backbone mbert
```

For each prefix the demo prints the next-token switch probability, the switch decision at the validation threshold, and the anticipated duration of the new-language burst (short / medium / long).

With neutral punctuation, the model announces a switch at the punctuation mark before it: in the stream above it predicts a switch at `。` (p = 0.99, "long") and misses the intra-sentential one at `difference, ‖ 真的`.

## Language Pairs

The evaluation covers 14 English-pivot language pairs from the processed SwitchLingua data:

| Category | Language pairs | Why they matter |
|---|---|---|
| Cross-script | Arabic–English, Cantonese–English, Chinese–English, Hindi–English, Japanese–English, Korean–English, Russian–English | Tests whether script differences provide reliable switch cues while introducing segmentation challenges. |
| Same-script | French–English, German–English, Italian–English, Malay–English, Philippines–English, Spanish–English, Vietnamese–English | Tests harder cases where Unicode script alone cannot distinguish the two languages. |

German–French is excluded. Keeping a shared English pivot makes the preprocessing rules and cross-pair comparison consistent.

## Data Pipeline

Every split is sampled with data seed 42: at most 500 training, 150 validation, and 150 test rows per pair, and the first two utterances of each row (12,290 / 3,731 / 3,729 utterances). Each utterance then goes through four steps in `src/switchlingua_labels.py`.

### Word segmentation

Duration is counted in words, so each language uses its own word convention:

| Language | Word unit | Tool |
|---|---|---|
| Chinese | dictionary words (particles such as 了 and 的 are separate words) | `jieba` |
| Cantonese | Cantonese words (佢哋, 關於 stay whole) | PyCantonese (boundary F1 0.971 vs jieba's 0.876 on the HKCanCor gold corpus, which PyCantonese was trained on) |
| Japanese | MeCab/UniDic short-unit words (particles are separate words) | `fugashi` + `unidic-lite` |
| Vietnamese | words, not syllables (`chia sẻ`, `trận đấu`) | `pyvi`; a join is kept only if the joined word or all its syllables are labelled Vietnamese, so English names and phrases (`Cody Rhodes`, `The article`) stay split |
| Korean | space-separated eojeol; a Latin word or number keeps an attached particle or counter (`streets가`, `2024년`) | whitespace rule |
| Other languages | whitespace, punctuation and script boundaries | whitespace rule |

### Weak language labels

SwitchLingua has no gold word-level language IDs. `PairRestrictedWordLID` labels each word by Unicode script when the script decides it (Han → zh/yue/ja, Hangul → ko, Arabic, Devanagari, Cyrillic), and otherwise with the Lingua detector restricted to the pair's two languages. Words without letters inherit a neighbour's label. See [LID Validation Audit](#lid-validation-audit) for the measured quality.

### Punctuation policy

- `keep` (Approach A): punctuation inherits a nearby lexical LID.
- `drop` (Approach B): punctuation is removed before tokenization. Used only in the Update 1 punctuation ablation; the final model reads the original text, so punctuation cannot be removed.
- `neutral` (Approach C, **used for all final runs**): punctuation stays in the input with the language-independent LID `neutral` and is excluded from switch and duration targets.

Under Approach C, a target immediately before neutral punctuation is ignored, and the final neutral token before the next lexical token compares the nearest lexical languages on both sides. Thus `en , ar` produces one switch target at the comma rather than artificial `en → neutral` and `neutral → ar` switches. Neutral punctuation does not count towards duration.

### Model input

The tokenizer reads the original text, and each sub-word is mapped to the word it overlaps through its character offsets (`encode_text_and_label`). A sub-word that covers two words of the same language (XLM-R's `来了` for 来 and 了) takes the first one, where an upcoming burst starts. No sub-word covers two languages in practice (0–3 per split), and switch events are identical for XLM-R and mBERT in all 3,729 test utterances.

## Predictive Labels

For each valid token position `t`:

```text
switch_label[t] = 1 if LID(t+1) != LID(t), otherwise 0
```

Duration classes describe the language segment beginning at `t+1`, counted in lexical words until the next switch or the end of the utterance:

| Class | Upcoming segment length |
|---:|---:|
| 0 (short) | 1–2 words |
| 1 (medium) | 3–6 words |
| 2 (long) | 7 or more words |

`duration_label = -1` means no switch occurs. The value `-100` is used for padding, special tokens, and positions without a valid next-token target. The duration loss uses only labels ≥ 0, so it skips both, the same as `ignore_index = -1`. Because duration is counted in words before model tokenization, both backbones receive identical targets.

## Model and Training

`src/multitask_model.py` puts two linear heads on a pretrained multilingual encoder (`xlm-roberta-base` or `bert-base-multilingual-cased`): a switch head (2 classes) and a duration head (3 classes) at every token. The loss is

```text
L = λ_sw · L_switch + λ_dur · L_duration
```

Fixed settings for every final run: Approach C, 8 epochs, learning rate 5e-5 (AdamW, weight decay 0.01), 10% warmup then linear decay, gradient clipping 1.0, dropout 0.1, batch 32, maximum length 128, BF16 autocast with FP32 weights. Each run keeps its best validation epoch, and the switch threshold is tuned on validation.

**Multitask loss logs.** Every run logs the switch loss and the duration loss separately (unweighted), so convergence can be checked for each task:

- `results/loss_weight_ablation_v3/<backbone>/seed_<n>/duration_<λ>.json`: `history.steps` (training losses every 100 steps) and `history.epochs` (training and validation losses, F1 and duration accuracy per epoch).
- `results/loss_weight_ablation_v3/<backbone>/validation_curves.csv`: the per-epoch rows for every seed and weight in one table, plotted in `figures/validation_curves.png`.
- The duration-only runs have the same files under `results/loss_weight_ablation_v3_duration_only/`.

### Streaming DataLoader and causal constraint

`src/streaming_dataloader.py` produces batches with `input_ids`, `attention_mask`, `current_lid`, `switch_labels`, `duration_labels`, `language_pair` and `causal_mask`. The lower-triangular mask lets position `t` attend only to positions `0…t`; future tokens and padded keys are blocked. `causal_mask_for_backbone()` converts it from `[batch, 1, length, length]` to `[batch, length, length]` for Hugging Face backbones.

```python
loader = create_streaming_dataloader(records, batch_size=2, pad_token_id=tokenizer.pad_token_id)
```

The tests verify that changing future tokens does not change earlier outputs, that the same check fails with a bidirectional mask, and that a small XLM-R model cannot access future tokens through the causal mask. Demonstration: `PYTHONPATH=. python examples/streaming_dataloader_example.py`.

## Qualitative Analysis

`examples/qualitative_analysis.py` rebuilds the test records, reads the saved per-position test predictions, and assigns each true switch a type from where it happens: **tag** (1–2 words set off by punctuation on both sides, e.g. `…特别自豪, ‖ you know?`), **inter-sentential** (a sentence-ending mark lies between the two words), or **intra-sentential** (everything else). SwitchLingua's `cs_type` tag describes a whole row, not each switch: even in rows tagged *Intersentential*, only 32% of the switches are inter-sentential by this rule, so the per-switch types are the primary analysis and the row tags are reported as a secondary table.

False alarms have no switch type, so precision and false-alarm rate are reported by location (sentence boundary, comma/other punctuation, inside a sentence, inside a word). As a robustness check for the weak labels, one-word switches in same-script pairs that switch straight back (`It felt like ‖ a ‖ David`) are flagged *suspect* and every recall is also reported without them.

| Switch type (selected models, test) | Switches | Recall | Recall without suspect | Duration acc. |
|---|---:|---:|---:|---:|
| Inter-sentential | 1,290 | 0.973–0.975 | 0.977 | 0.76–0.77 |
| Intra-sentential | 6,864–6,870 | 0.514–0.535 | 0.589–0.602 | 0.60 |
| Tag | 970–976 | 0.929 | 0.938–0.941 | 0.87–0.89 |
| *Macro-average, inter + intra* | | 0.743–0.755 | 0.783–0.790 | 0.68–0.69 |
| *Macro-average, all three types* | | 0.805–0.813 | 0.836–0.839 | 0.74–0.76 |

The macro-average weights each switch type equally, so the 1,290 inter-sentential switches count as much as the ~6,900 intra-sentential ones. At a true switch, switch accuracy is the same as recall.

`results/qualitative_analysis_v3/` also holds example successful predictions, false alarms and missed switches, and `hand_check_template.csv`: 140 sampled switches (10 per pair) for a manual check of whether each is a real switch and whether its type is right.

## LID Validation Audit

The audit samples three validation utterances from each of the 14 language pairs. Manual gold labels were added for 849 pre-token rows and compared with the automatic weak labels.

| Audit metric | Result |
|---|---:|
| Token LID accuracy | **0.9423** (800/849) |
| Switch-boundary F1 | **0.6102** |
| Switch-boundary precision | 0.5047 |
| Switch-boundary recall | 0.7714 |

Token accuracy is high, but one wrong word inside a sentence creates two false switch boundaries, so boundary precision is much lower. Same-script pairs and romanized Hindi were the main failure modes; romanized Hindi rows are excluded from the final runs. The annotations and per-pair metrics are in `results/lid_audit_14pairs.csv` and `results/lid_audit_14pairs_metrics.json`. (The audit was annotated on the word boundaries used before the final segmentation changes.)

### Expanded French–English audit

Because the initial French–English result used only three utterances, a follow-up audit labels all 364 lexical tokens of 20 validation utterances (seed 42).

| French–English audit metric | 3-utterance audit | Expanded 20-utterance audit |
|---|---:|---:|
| Audited lexical tokens | 64 | 364 |
| Token LID accuracy | 0.9219 | **0.9176** |
| Switch-boundary F1 | 0.2857 | **0.4898** |
| Switch-boundary precision | 0.1818 | 0.3333 |
| Switch-boundary recall | 0.6667 | **0.9231** |

Same-script homographs, borrowings and names create extra boundaries; French–English is kept and its low boundary precision is reported as a limitation. Recreate the template and score it with:

```bash
PYTHONPATH=. python -m src.lid_audit prepare --data data/processed/validation.parquet \
  --pairs French-English --utterances-per-pair 20 --seed 42 --output results/lid_audit_french_english_20.csv
PYTHONPATH=. python -m src.lid_audit score --audit results/lid_audit_french_english_20.csv \
  --output results/lid_audit_french_english_20_metrics.json
```

## Repository Map

| Path | Contents |
|---|---|
| `src/switchlingua_labels.py` | Word segmentation, weak LIDs, label construction, parquet adapter |
| `src/streaming_dataloader.py` | Batching, causal mask, prefix windows |
| `src/multitask_model.py` | Causal dual-head model and multitask loss |
| `src/train.py` | Training loop, metrics, threshold tuning; CLI for single runs |
| `src/naive_baseline.py` | Current-token baseline |
| `src/lid_audit.py` | LID audit templates and scoring |
| `examples/loss_weight_ablation.py` | Final experiment runner (sweep, select, test, figures; duration-only mode) |
| `examples/qualitative_analysis.py` | Switch-type and false-alarm analysis |
| `examples/build_performance_json.py` | Consolidated Performance JSON and summary |
| `examples/demo.py` | Live demo |
| `results/final_performance_v3.*` | Performance JSON (deliverable) |
| `results/loss_weight_ablation_v3/`, `results/loss_weight_ablation_v3_duration_only/` | Final runs: per-run JSONs, validation selection, test results, figures, test predictions |
| `results/qualitative_analysis_v3/` | Qualitative tables, examples, hand-check template, figure |
| `results/loss_weight_ablation_colab_fp32/` | Update 2 loss-weight ablation (historical) |
| `notebooks/`, `docs/` | Update 1/2 notebooks, report and slide drafts, figures |
| `tests/` | Unit and integration tests |

## Development History (Updates 1 and 2)

These experiments chose the punctuation policy, learning rate, backbones and epochs used above. They were run before the word-based duration labels and the final segmentation, so their duration accuracies use sub-word counting and none of their numbers are comparable with the final results. `src/train.py` and `src/naive_baseline.py` now use the final preprocessing by default; check out commit `6d0fb7a` or earlier to reproduce these tables exactly.

### Punctuation ablation (naive baseline)

The baseline estimates `P(switch at t+1 | current token ID at t)` from the training split, selects its threshold on validation, and evaluates once on test.

| Metric | A: Keep/inherit | B: Drop | C: Keep/neutral |
|---|---:|---:|---:|
| Anticipatory F1 | 0.4763 | 0.3403 | **0.4883** |
| Duration accuracy (sub-words) | 0.5003 | 0.4952 | **0.5748** |
| Universality σ | 0.0894 | 0.0822 | 0.0901 |

Removing punctuation lowers F1 by 0.136. Approach C keeps punctuation as an input cue while removing targets that predict a switch *into* punctuation; the 849-token audit gives the same boundary F1 for A and C (0.6102). Outputs: `results/punctuation_ablation_summary.csv`, `results/punctuation_ac_label_comparison.*`, `docs/figures/punctuation_ablation.png` (`examples/compare_punctuation_policies.py`, `examples/plot_punctuation_ablation.py`).

### Backbones, policy and convergence (one seed)

All runs use the 14 pairs, the same row caps, seed 42, batch 32 and maximum length 128. The learning rate 5e-5 was selected from {2e-5, 3e-5, 5e-5} by validation F1 on XLM-R with Approach A (`results/learning_rate_search.csv`).

| Backbone | Approach | Epochs (best) | Anticipatory F1 | Duration accuracy (sub-words) | Universality σ |
|---|---|---:|---:|---:|---:|
| XLM-R | A: keep | 3 (3) | 0.5385 | 0.5691 | 0.0853 |
| mBERT | A: keep | 3 (3) | 0.5813 | 0.5874 | 0.0762 |
| XLM-R | C: neutral | 3 (3) | 0.5715 | 0.6180 | 0.0814 |
| mBERT | C: neutral | 3 (3) | 0.6079 | 0.6111 | 0.0683 |
| XLM-R | C: neutral | 8 (7) | 0.6018 | 0.6102 | 0.0747 |
| mBERT | C: neutral | 8 (5) | 0.6008 | 0.5806 | 0.0677 |

Models trained with Approach C matched or beat Approach A when both were scored on the same labels (`results/punctuation_ac_model_comparison.csv`), so C became the declared policy. After 8 epochs XLM-R and mBERT were tied near 0.60 F1; mBERT converged faster. Validation loss rose after epoch 2–3, driven by the duration head, which motivated the loss-weight ablation. Comparison table and convergence figures: `examples/compare_training_runs.py`, `results/training_comparison.csv`, `docs/figures/training_convergence*.png`. Pair-level analysis: `examples/run_person4_analysis.py`, `docs/person4_report_section.md`.

### Update 2 loss-weight ablation

Duration weights {1.0, 0.5, 0.3, 0.2, 0.125} with XLM-R, Approach C, 8 epochs and one seed (Colab, FP32): λ_dur = 0.2 had the highest validation F1 (0.6299) and scored test F1 0.6318, duration accuracy 62.49%, σ 0.0700. [Notebook](notebooks/loss_weight_ablation_colab.ipynb) · [results](results/loss_weight_ablation_colab_fp32/validation_summary.md).

## Limitations

- **Weak language labels.** LIDs are automatic: 94% of audited words are right, but only about half of the labelled switch boundaries are real. In same-script pairs, one-word "switches" that switch straight back are 28–42% of all switches, against 7–12% in most cross-script pairs; many are label errors on short words. Every model is trained and scored against these labels; the qualitative analysis reports results with and without the suspect switches.
- **Romanized text.** Romanized Hindi is excluded, so Hindi–English covers Devanagari text only. Names in Latin script count as switches.
- **Automatic segmentation.** Word boundaries come from jieba, PyCantonese, UniDic and pyvi, not gold annotation. UniDic short-unit words make particles and endings separate words, so Japanese bursts are the longest (median 9 words) and most often "long".
- **Duration.** Bursts are counted until the next switch or the end of the utterance, so a burst that continues into the next utterance is cut short. The duration head is evaluated at true switch positions.
- **Scale.** 500 / 150 / 150 rows per pair and three model seeds; differences within one or two seed sd are treated as ties.
- **Test reuse.** The test split was also scored once before the final label fixes; the rerun was triggered by labelling bugs, not by test scores. The duration-only reference was added after the main test results (its comparison rule was fixed before its own results).
- **Audit coverage.** The 849-token audit and the 20-utterance French–English audit are targeted checks, not a gold benchmark, and were annotated on the word boundaries used before the final segmentation changes.

## Next Steps

1. Context-aware language identification for same-script pairs and named entities, and support for romanized text.
2. A duration head that is not dominated by the "short" class (class-balanced or ordinal loss), evaluated jointly with predicted rather than true switches.
3. Complete the 140-switch hand check (`results/qualitative_analysis_v3/hand_check_template.csv`) to measure label noise per pair.
4. More rows per pair and more seeds to separate the near-tied settings.
