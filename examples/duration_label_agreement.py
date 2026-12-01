"""XLM-R vs mBERT duration-label agreement: old sub-word counts vs new word counts.

Read-only label diagnostic (no model). Builds Approach C validation records
(150 rows per pair, 2 utterances per row, seed 42) with each tokenizer, matches
switch events by (row_id, utterance_index, next word), and compares the duration
class each tokenizer assigns under the old sub-word count and the new word count.

From the repo root:
    PYTHONPATH=. python examples/duration_label_agreement.py results/duration_label_agreement.csv
"""
import collections
import csv
import sys

from src import switchlingua_labels as labels

PAIRS = list(labels.SELECTED_LANGUAGE_PAIRS)
TOKENIZERS = {"xlmr": "xlm-roberta-base", "mbert": "bert-base-multilingual-cased"}
NAMES = ("short", "medium", "long")


def events(model_name):
    tokenizer = labels.load_fast_tokenizer(model_name)
    records = labels.records_from_parquet(
        "data/processed/validation.parquet", tokenizer, language_pairs=PAIRS,
        max_rows_per_pair=150, max_utterances_per_row=2, seed=42, punctuation_mode="neutral",
    )
    found = {}
    for record in records:
        valid = [p for p, lid in enumerate(record["subword_language_ids"]) if lid is not None]
        _, old_duration = labels.build_predictive_labels([record["subword_language_ids"][p] for p in valid])
        old_at = {p: old_duration[i] for i, p in enumerate(valid)}
        for p in valid[:-1]:
            if record["switch_labels"][p] != 1:
                continue
            key = (record["row_id"], record["utterance_index"], record["word_ids"][p + 1])
            found[key] = (record["language_pair"], old_at[p], record["duration_labels"][p])
    return found


by_model = {name: events(model) for name, model in TOKENIZERS.items()}
shared = sorted(set(by_model["xlmr"]) & set(by_model["mbert"]))
only = {name: len(set(found) - set(shared)) for name, found in by_model.items()}

rows = collections.defaultdict(lambda: collections.Counter())
distribution = {key: collections.Counter() for key in ("old_xlmr", "old_mbert", "new")}
for key in shared:
    pair, old_x, new_x = by_model["xlmr"][key]
    _, old_m, new_m = by_model["mbert"][key]
    for bucket in (pair, "OVERALL"):
        rows[bucket]["events"] += 1
        rows[bucket]["old_disagree"] += old_x != old_m
        rows[bucket]["new_disagree"] += new_x != new_m
        rows[bucket]["new_vs_old_xlmr_changed"] += new_x != old_x
    distribution["old_xlmr"][old_x] += 1
    distribution["old_mbert"][old_m] += 1
    distribution["new"][new_x] += 1

print(f"shared switch events: {len(shared)}; only in one tokenizer: {only}")
print(f"{'pair':<22}{'events':>7}{'old disagree':>15}{'new disagree':>14}{'XLM-R label changed':>21}")
out = []
for bucket in PAIRS + ["OVERALL"]:
    r = rows[bucket]
    n = r["events"]
    pct = lambda v: f"{v} ({100 * v / n:.1f}%)" if n else "-"
    print(f"{bucket:<22}{n:>7}{pct(r['old_disagree']):>15}{pct(r['new_disagree']):>14}{pct(r['new_vs_old_xlmr_changed']):>21}")
    out.append({"language_pair": bucket, "events": n, "old_disagreements": r["old_disagree"],
                "new_disagreements": r["new_disagree"], "xlmr_label_changed": r["new_vs_old_xlmr_changed"]})
print("\nclass distribution at shared events:")
for key, counter in distribution.items():
    total = sum(counter.values())
    print(f"  {key:<10}" + "  ".join(f"{NAMES[c]} {100 * counter[c] / total:.1f}%" for c in range(3)))
if len(sys.argv) > 1:
    with open(sys.argv[1], "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
