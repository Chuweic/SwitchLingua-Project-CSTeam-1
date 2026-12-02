"""Successful predictions vs false alarms in the saved test predictions, by switch type and location.

Each true switch is typed by where it happens (see SWITCH_TYPE_RULES); false alarms are grouped by location.
One-word switches in same-script pairs that switch straight back are flagged as suspect label errors.

    PYTHONPATH=. python examples/qualitative_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.switchlingua_labels import NEUTRAL_LID, is_punctuation_or_symbol_token, load_fast_tokenizer, word_burst_lengths

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "examples" / "loss_weight_ablation.py"
SENTENCE_END = set(".!?。！？…؟।")
SAME_SCRIPT_PAIRS = {
    "French-English", "German-English", "Italian-English", "Malay-English",
    "Philippines-English", "Spanish-English", "Vietnamese-English",
}
SWITCH_TYPES = ("inter-sentential", "intra-sentential", "tag")
SWITCH_TYPE_RULES = {
    "tag": "the new-language part is 1-2 words, set off by punctuation or the utterance edge on both sides",
    "inter-sentential": "otherwise, a sentence-ending mark lies between the two words",
    "intra-sentential": "everything else",
}
MACRO_GROUPS = {"inter_vs_intra": ("inter-sentential", "intra-sentential"), "all_types": SWITCH_TYPES}
MACRO_DEFINITION = (
    "unweighted mean over switch types (inter_vs_intra: inter- and intra-sentential; all_types: also tag) of switch "
    "recall (the switch head's accuracy at true switches of that type) and duration accuracy"
)
LOCATIONS = ("sentence boundary", "comma / other punctuation", "inside a sentence", "inside a word")
DURATION_CLASSES = ("short", "medium", "long")


def load_runner():
    spec = importlib.util.spec_from_file_location("loss_weight_ablation", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean_sd(values: Sequence[float]) -> Dict[str, float]:
    values = [float(value) for value in values]
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)}


def divide(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator else None


# --- per-position context ---------------------------------------------------------------------------


def _ends_sentence(words: Sequence[str]) -> bool:
    return any(char in SENTENCE_END for word in words for char in word)


class RecordContext:
    """Words, languages and boundaries of one test utterance, indexed by sub-word position."""

    def __init__(self, record: Mapping[str, Any]):
        self.record = record
        self.words: List[str] = record["words"]
        self.lids: List[str] = record["word_language_ids"]
        self.word_ids: List[Optional[int]] = record["word_ids"]
        self.bursts = word_burst_lengths(self.lids)
        lexical = [index for index, lid in enumerate(self.lids) if lid != NEUTRAL_LID]
        self.prev_lex = [None] * len(self.words)
        self.next_lex = [None] * len(self.words)
        last = None
        for index in range(len(self.words)):
            if self.lids[index] != NEUTRAL_LID:
                last = index
            self.prev_lex[index] = last
        following = None
        for index in range(len(self.words) - 1, -1, -1):
            if self.lids[index] != NEUTRAL_LID:
                following = index
            self.next_lex[index] = following
        self.lexical = lexical

    def next_word(self, position: int) -> Optional[int]:
        for word_id in self.word_ids[position + 1:]:
            if word_id is not None:
                return word_id
        return None

    def boundary(self, position: int) -> Dict[str, Any]:
        """Where the decision at ``position`` sits, and (for a switch) its type and noise flag."""

        current = self.word_ids[position]
        following = self.next_word(position)
        if following is None or following == current:
            return {"location": "inside a word", "before": current, "after": following}
        before = self.prev_lex[current]
        after = self.next_lex[following]
        between = self.words[(before if before is not None else -1) + 1:after if after is not None else len(self.words)]
        if _ends_sentence(between):
            location = "sentence boundary"
        elif between:
            location = "comma / other punctuation"
        else:
            location = "inside a sentence"
        info = {"location": location, "before": before, "after": after}
        if after is None or before is None:
            return info

        # burst starting at `after`
        language = self.lids[after]
        end = after
        for index in self.lexical:
            if index <= after:
                continue
            if self.lids[index] != language:
                break
            end = index
        burst = self.bursts[after]
        trailing = self.words[end + 1:]
        resumes = self.next_lex[end + 1] if end + 1 < len(self.words) else None
        set_off_before = bool(between) or before is None
        set_off_after = not trailing or is_punctuation_or_symbol_token(trailing[0])
        if burst <= 2 and set_off_before and set_off_after:
            switch_type = "tag"
        elif location == "sentence boundary":
            switch_type = "inter-sentential"
        else:
            switch_type = "intra-sentential"
        island = burst == 1 and resumes is not None and self.lids[resumes] == self.lids[before]
        info.update({
            "switch_type": switch_type,
            "burst_words": burst,
            "suspect": island and self.record["language_pair"] in SAME_SCRIPT_PAIRS,
        })
        return info

    def context(self, position: int, left: int = 8, right: int = 6) -> str:
        current = self.word_ids[position]
        following = self.next_word(position)
        stop = current + 1 if following is None else following
        prefix = self.words[max(0, stop - left):stop]
        continuation = self.words[stop:stop + right]
        joiner = lambda words: " ".join(words)
        return f"{'… ' if stop - left > 0 else ''}{joiner(prefix)} ‖ {joiner(continuation)}{' …' if stop + right < len(self.words) else ''}"


# --- loading ----------------------------------------------------------------------------------------


def read_dump(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["row_id"] = int(row["row_id"])
        row["utterance_index"] = int(row["utterance_index"])
        row["position"] = int(row["position"])
        row["switch_probability"] = float(row["switch_probability"])
        row["switch_target"] = int(row["switch_target"])
        row["switch_prediction"] = int(row["switch_prediction"])
        row["duration_target"] = int(row["duration_target"]) if row["duration_target"] not in ("", None) else None
        row["duration_prediction"] = int(row["duration_prediction"]) if row["duration_prediction"] not in ("", None) else None
    return rows


def row_cs_types(data_dir: Path) -> Dict[Tuple[str, int], str]:
    import pandas as pd

    table = pd.read_parquet(data_dir / "test.parquet", columns=["row_id", "language_pair", "cs_type"])
    return {(pair, int(row_id)): cs_type for row_id, pair, cs_type in table.itertuples(index=False)}


def annotate_rows(rows: List[Dict[str, Any]], contexts: Mapping[Tuple[str, int, int], RecordContext],
                  cs_types: Mapping[Tuple[str, int], str]) -> None:
    cache: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
    for row in rows:
        key = (row["language_pair"], row["row_id"], row["utterance_index"])
        info_key = key + (row["position"],)
        if info_key not in cache:
            cache[info_key] = contexts[key].boundary(row["position"])
        info = cache[info_key]
        row["location"] = info["location"]
        row["row_cs_type"] = cs_types.get((row["language_pair"], row["row_id"]), "unknown")
        row["script_group"] = "same-script" if row["language_pair"] in SAME_SCRIPT_PAIRS else "cross-script"
        if row["switch_target"] == 1:
            row["switch_type"] = info.get("switch_type", "intra-sentential")
            row["suspect"] = bool(info.get("suspect", False))


# --- metrics ----------------------------------------------------------------------------------------


def binary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    tp = sum(r["switch_target"] == 1 and r["switch_prediction"] == 1 for r in rows)
    fp = sum(r["switch_target"] == 0 and r["switch_prediction"] == 1 for r in rows)
    fn = sum(r["switch_target"] == 1 and r["switch_prediction"] == 0 for r in rows)
    negatives = sum(r["switch_target"] == 0 for r in rows)
    precision, recall = divide(tp, tp + fp), divide(tp, tp + fn)
    f1 = divide(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    return {"positions": len(rows), "switches": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "false_alarm_rate": divide(fp, negatives)}


def switch_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    switches = [r for r in rows if r["switch_target"] == 1]
    durations = [r for r in switches if r["duration_target"] is not None and r["duration_target"] >= 0]
    return {
        "switches": len(switches),
        "recall": divide(sum(r["switch_prediction"] for r in switches), len(switches)),
        "duration_accuracy": divide(sum(r["duration_prediction"] == r["duration_target"] for r in durations), len(durations)),
    }


def macro_average(by_type: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    result = {}
    for name, types in MACRO_GROUPS.items():
        result[name] = {}
        for metric in ("recall", "duration_accuracy"):
            values = [by_type[t][metric] for t in types]
            result[name][metric] = None if None in values else statistics.fmean(values)
    return result


def seed_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    switches = [r for r in rows if r["switch_target"] == 1]
    clean = [r for r in rows if not r.get("suspect")]
    by_type = {t: switch_metrics([r for r in switches if r["switch_type"] == t]) for t in SWITCH_TYPES}
    by_type_clean = {t: switch_metrics([r for r in switches if r["switch_type"] == t and not r["suspect"]]) for t in SWITCH_TYPES}
    result = {
        "overall": binary(rows),
        "overall_without_suspect": binary(clean),
        "by_switch_type": by_type,
        "by_switch_type_without_suspect": by_type_clean,
        "macro_average": macro_average(by_type),
        "macro_average_without_suspect": macro_average(by_type_clean),
        "by_location": {loc: binary([r for r in rows if r["location"] == loc]) for loc in LOCATIONS},
        "by_row_cs_type": {c: binary([r for r in rows if r["row_cs_type"] == c]) for c in sorted({r["row_cs_type"] for r in rows})},
        "by_script_group": {g: binary([r for r in rows if r["script_group"] == g]) for g in ("cross-script", "same-script")},
        "by_script_group_without_suspect": {
            g: binary([r for r in clean if r["script_group"] == g]) for g in ("cross-script", "same-script")
        },
    }
    return result


def aggregate(per_seed: Mapping[int, Mapping[str, Any]]) -> Any:
    """Mean ± sd over seeds for every numeric leaf."""

    first = next(iter(per_seed.values()))

    def walk(path: Tuple[str, ...], template: Any) -> Any:
        if isinstance(template, dict):
            return {key: walk(path + (key,), value) for key, value in template.items()}
        values = []
        for result in per_seed.values():
            node = result
            for key in path:
                node = node[key]
            values.append(node)
        if any(value is None for value in values):
            return None
        return mean_sd(values)

    return walk((), first)


# --- outputs ----------------------------------------------------------------------------------------


def fmt(stat: Optional[Mapping[str, float]], digits: int = 3) -> str:
    if stat is None:
        return "–"
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}"


def examples(rows: List[Dict[str, Any]], contexts, *, kind: str, group_key: str, groups: Sequence[str],
             per_group: int) -> List[Dict[str, Any]]:
    if kind == "successful prediction":
        pool = [r for r in rows if r["switch_target"] == 1 and r["switch_prediction"] == 1 and not r["suspect"]]
        order = lambda r: -r["switch_probability"]
    elif kind == "false alarm":
        pool = [r for r in rows if r["switch_target"] == 0 and r["switch_prediction"] == 1]
        order = lambda r: -r["switch_probability"]
    else:  # missed switch
        pool = [r for r in rows if r["switch_target"] == 1 and r["switch_prediction"] == 0 and not r["suspect"]]
        order = lambda r: r["switch_probability"]
    chosen = []
    for group in groups:
        seen_pairs = set()
        for row in sorted((r for r in pool if r[group_key] == group), key=order):
            if row["language_pair"] in seen_pairs:
                continue  # one example per pair
            seen_pairs.add(row["language_pair"])
            context = contexts[(row["language_pair"], row["row_id"], row["utterance_index"])]
            duration = lambda value: DURATION_CLASSES[value] if value is not None and value >= 0 else "–"
            chosen.append({
                "kind": kind, group_key: group, "language_pair": row["language_pair"], "row_id": row["row_id"],
                "utterance_index": row["utterance_index"], "position": row["position"],
                "switch_probability": round(row["switch_probability"], 3),
                "true_burst": duration(row["duration_target"]), "predicted_burst": duration(row["duration_prediction"]),
                "context": context.context(row["position"]),
            })
            if len(seen_pairs) >= per_group:
                break
    return chosen


def hand_check_template(rows: List[Dict[str, Any]], contexts, path: Path, per_pair: int, seed: int) -> None:
    """Random true switches per pair for the manual check."""

    rng = random.Random(seed)
    by_pair = defaultdict(list)
    for row in rows:
        if row["switch_target"] == 1:
            by_pair[row["language_pair"]].append(row)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "language_pair", "row_id", "utterance_index", "position", "row_cs_type", "context",
                         "auto_switch_type", "auto_suspect_one_word_island", "real_switch (yes/no)",
                         "correct_type (inter/intra/tag)", "annotator", "notes"])
        for pair in sorted(by_pair):
            sample = rng.sample(by_pair[pair], min(per_pair, len(by_pair[pair])))
            for index, row in enumerate(sorted(sample, key=lambda r: (r["row_id"], r["utterance_index"], r["position"]))):
                context = contexts[(row["language_pair"], row["row_id"], row["utterance_index"])]
                writer.writerow([f"{pair.split('-')[0][:3].lower()}-{index + 1:02d}", pair, row["row_id"],
                                 row["utterance_index"], row["position"], row["row_cs_type"],
                                 context.context(row["position"]), row["switch_type"], row["suspect"], "", "", "", ""])


def plot(summary: Mapping[str, Any], weight_label: str, path: Path, runner) -> None:
    plt = runner._pyplot()
    import numpy as np

    backbones = list(summary)
    names = {"xlmr": "XLM-R", "mbert": "mBERT"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    width = 0.8 / (2 * len(backbones))
    panels = (
        (axes[0], "by_switch_type", "by_switch_type_without_suspect", SWITCH_TYPES, "recall",
         "Successful predictions: recall by switch type"),
        (axes[1], "by_location", None, LOCATIONS[:3], "precision", "False alarms: precision by location"),
    )
    for axis, key, clean_key, groups, metric, title in panels:
        x = np.arange(len(groups))
        slot = 0
        for b_index, backbone in enumerate(backbones):
            variants = [(key, "all switches")] + ([(clean_key, "without suspect")] if clean_key else [])
            for v_index, (variant, variant_name) in enumerate(variants):
                stats = [summary[backbone][variant][g][metric] for g in groups]
                means = [s["mean"] if s else 0 for s in stats]
                sds = [s["sd"] if s else 0 for s in stats]
                color = runner.SERIES[b_index]
                offset = (slot - (len(backbones) * len(variants) - 1) / 2) * width
                axis.bar(x + offset, means, width * 0.92, yerr=sds, color=color,
                         alpha=1.0 if v_index == 0 else 0.45, error_kw={"elinewidth": 1, "ecolor": runner.INK_MUTED},
                         label=f"{names.get(backbone, backbone)}{'' if not clean_key else ' — ' + variant_name}")
                slot += 1
        axis.set_xticks(x, [g.replace(" / ", "/\n").replace("inside a ", "inside a\n") for g in groups])
        axis.set_ylim(0, 1)
        axis.set_title(title, fontsize=10.5, color=runner.INK, loc="left")
        axis.set_ylabel(metric, color=runner.INK_MUTED)
        axis.grid(axis="y", color=runner.GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=8.5)
    fig.suptitle(f"Test predictions at λ_dur = {weight_label} (mean ± sd over seeds; pale = without suspect "
                 "one-word switches)", fontsize=10.5, color=runner.INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_markdown(path: Path, summary, by_weight, crosstab, weight_label, example_rows, preset) -> None:
    names = {"xlmr": "XLM-R", "mbert": "mBERT"}
    lines = [f"# Qualitative analysis of the test predictions ({preset})", "",
             f"Selected weight λ_dur = {weight_label}; mean ± sd over model seeds. Switch types and locations are "
             "assigned per position (see `examples/qualitative_analysis.py`). *Suspect* = one-word switch in a "
             "same-script pair that switches straight back (likely a language-label error).", ""]
    lines += ["## Successful predictions: recall by switch type", "",
              "| Backbone | Switch type | Switches | Recall | Recall without suspect | Duration acc. |",
              "|---|---|---:|---:|---:|---:|"]
    for backbone, result in summary.items():
        for t in SWITCH_TYPES:
            s, c = result["by_switch_type"][t], result["by_switch_type_without_suspect"][t]
            lines.append(f"| {names.get(backbone, backbone)} | {t} | {s['switches']['mean']:.0f} | {fmt(s['recall'])} | "
                         f"{fmt(c['recall'])} | {fmt(s['duration_accuracy'])} |")
    lines += ["", "## Macro-average accuracy across switch types", "",
              "Unweighted mean over switch types, so each type counts equally whatever its size. Switch accuracy at a "
              "true switch is its recall.", "",
              "| Backbone | Types averaged | Switch recall | Switch recall without suspect | Duration acc. |",
              "|---|---|---:|---:|---:|"]
    for backbone, result in summary.items():
        for group, group_name in (("inter_vs_intra", "inter + intra"), ("all_types", "inter + intra + tag")):
            m, c = result["macro_average"][group], result["macro_average_without_suspect"][group]
            lines.append(f"| {names.get(backbone, backbone)} | {group_name} | {fmt(m['recall'])} | {fmt(c['recall'])} | "
                         f"{fmt(m['duration_accuracy'])} |")
    lines += ["", "## False alarms: precision and false-alarm rate by location", "",
              "| Backbone | Location | Switches | Precision | Recall | False-alarm rate |", "|---|---|---:|---:|---:|---:|"]
    for backbone, result in summary.items():
        for loc in LOCATIONS:
            s = result["by_location"][loc]
            lines.append(f"| {names.get(backbone, backbone)} | {loc} | {s['switches']['mean']:.0f} | {fmt(s['precision'])} | "
                         f"{fmt(s['recall'])} | {fmt(s['false_alarm_rate'], 4)} |")
    lines += ["", "## Same-script vs cross-script pairs (F1)", "", "| Backbone | Group | F1 | F1 without suspect |",
              "|---|---|---:|---:|"]
    for backbone, result in summary.items():
        for g in ("cross-script", "same-script"):
            lines.append(f"| {names.get(backbone, backbone)} | {g} | {fmt(result['by_script_group'][g]['f1'])} | "
                         f"{fmt(result['by_script_group_without_suspect'][g]['f1'])} |")
    lines += ["", "## Row tag (SwitchLingua `cs_type`) vs per-switch type", "",
              "Share of each row tag's switches by per-switch type (test targets).", "",
              "| Row tag | Switches | " + " | ".join(SWITCH_TYPES) + " | Suspect |", "|---|---:|" + "---:|" * (len(SWITCH_TYPES) + 1)]
    for tag, counts in crosstab.items():
        total = sum(counts[t] for t in SWITCH_TYPES)
        lines.append(f"| {tag} | {total} | " + " | ".join(f"{counts[t] / total:.0%}" for t in SWITCH_TYPES) +
                     f" | {counts['suspect'] / total:.0%} |")
    lines += ["", "## F1 by row tag", "", "| Backbone | Row tag | F1 |", "|---|---|---:|"]
    for backbone, result in summary.items():
        for tag, s in result["by_row_cs_type"].items():
            lines.append(f"| {names.get(backbone, backbone)} | {tag} | {fmt(s['f1'])} |")
    if by_weight:
        lines += ["", "## Other tested weights (recall by switch type, all switches)", "",
                  "| Backbone | λ_dur | " + " | ".join(SWITCH_TYPES) + " | macro (inter + intra) |",
                  "|---|---:|" + "---:|" * (len(SWITCH_TYPES) + 1)]
        for (backbone, weight), result in by_weight.items():
            lines.append(f"| {names.get(backbone, backbone)} | {weight:g} | " +
                         " | ".join(fmt(result["by_switch_type"][t]["recall"]) for t in SWITCH_TYPES) +
                         f" | {fmt(result['macro_average']['inter_vs_intra']['recall'])} |")
    for kind in ("successful prediction", "false alarm", "missed switch"):
        chosen = [e for e in example_rows if e["kind"] == kind]
        if not chosen:
            continue
        lines += ["", f"## Examples: {kind}s (seed 42, highest-confidence, one per pair and group)", "",
                  "| Backbone | Group | Pair | p(switch) | True / predicted burst | Context (‖ = decision point) |",
                  "|---|---|---|---:|---|---|"]
        for e in chosen:
            group = e.get("switch_type") or e.get("location")
            context = e["context"].replace("|", "\\|")
            lines.append(f"| {names.get(e['backbone'], e['backbone'])} | {group} | {e['language_pair']} | "
                         f"{e['switch_probability']:.2f} | {e['true_burst']} / {e['predicted_burst']} | {context} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- main -------------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preprocessing", default="v3", help="which loss_weight_ablation_<preset> results to read")
    parser.add_argument("--backbones", nargs="+", default=["xlmr", "mbert"])
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=None, help="default results/qualitative_analysis_<preset>")
    parser.add_argument("--examples-per-group", type=int, default=6)
    parser.add_argument("--hand-check-per-pair", type=int, default=10)
    args = parser.parse_args(argv)

    runner = load_runner()
    results_root = REPO_ROOT / "results" / f"loss_weight_ablation_{args.preprocessing}"
    output = Path(args.output_dir or REPO_ROOT / "results" / f"qualitative_analysis_{args.preprocessing}")
    output.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cs_types = row_cs_types(data_dir)

    summary, by_weight, example_rows, metadata = {}, {}, [], {}
    crosstab: Dict[str, Counter] = defaultdict(Counter)
    selected_label = None
    for backbone in args.backbones:
        folder = results_root / backbone
        config = runner.read_json(folder / "experiment_config.json")
        tested = runner.read_json(folder / "selected_test.json")
        selected = float(tested["selected_weight"])
        weights = [float(w) for w in tested["test_plan"]["weights"]]
        seeds = tested["test_plan"]["seeds"]
        selected_label = f"{selected:g}"
        print(f"{backbone}: rebuilding {len(seeds)}-seed test records to read words around each position ...", flush=True)
        records = runner.build_records(config, "test", load_fast_tokenizer(config["model"]), data_dir)
        contexts = {(r["language_pair"], r["row_id"], r["utterance_index"]): RecordContext(r) for r in records}
        metadata[backbone] = {"selected_weight": selected, "weights_tested": weights, "seeds": seeds,
                              "test_records": len(records), "preprocessing": runner.preprocessing_name(config)}
        for weight in weights:
            per_seed = {}
            for seed in seeds:
                rows = read_dump(folder / "test_predictions" / f"seed_{seed}_{runner.label_for(weight)}.csv.gz")
                annotate_rows(rows, contexts, cs_types)
                per_seed[seed] = seed_metrics(rows)
                if weight == selected and seed == seeds[0]:
                    if backbone == args.backbones[0]:  # targets are the same for every backbone and seed
                        for row in rows:
                            if row["switch_target"] == 1:
                                crosstab[row["row_cs_type"]][row["switch_type"]] += 1
                                crosstab[row["row_cs_type"]]["suspect"] += int(row["suspect"])
                    for kind, key, groups in (("successful prediction", "switch_type", SWITCH_TYPES),
                                              ("false alarm", "location", LOCATIONS[:3]),
                                              ("missed switch", "switch_type", SWITCH_TYPES)):
                        for example in examples(rows, contexts, kind=kind, group_key=key, groups=groups,
                                                per_group=args.examples_per_group):
                            example_rows.append({"backbone": backbone, **example})
                    if backbone == args.backbones[0]:
                        hand_check_template(rows, contexts, output / "hand_check_template.csv",
                                            args.hand_check_per_pair, seed=42)
            result = aggregate(per_seed)
            if weight == selected:
                summary[backbone] = result
            else:
                by_weight[(backbone, weight)] = result

    (output / "summary.json").write_text(json.dumps({
        "metadata": metadata,
        "definitions": {
            "switch_types": SWITCH_TYPE_RULES,
            "macro_average": MACRO_DEFINITION,
            "suspect": "one-word switch in a same-script pair that switches straight back to the previous language",
            "same_script_pairs": sorted(SAME_SCRIPT_PAIRS),
        },
        "selected_weight": summary,
        "other_weights": {f"{b}/{w:g}": r for (b, w), r in by_weight.items()},
        "row_tag_by_switch_type": {tag: dict(counts) for tag, counts in crosstab.items()},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(output / "examples.csv", "w", newline="", encoding="utf-8") as handle:
        fields = ["backbone", "kind", "switch_type", "location", "language_pair", "row_id", "utterance_index",
                  "position", "switch_probability", "true_burst", "predicted_burst", "context"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(example_rows)
    write_markdown(output / "summary.md", summary, by_weight, crosstab, selected_label, example_rows, args.preprocessing)
    plot(summary, selected_label, output / "figures" / "switch_type_and_location.png", runner)
    print(f"Wrote {output}/summary.md, summary.json, examples.csv, hand_check_template.csv, figures/")


if __name__ == "__main__":
    main()
