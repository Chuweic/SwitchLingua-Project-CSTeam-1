"""Consolidate the saved test results into one Performance JSON and a markdown summary.

    PYTHONPATH=. python examples/build_performance_json.py
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = {"xlmr": "XLM-R", "mbert": "mBERT"}
# Fixed before the duration-only reference was trained.
DURATION_REFERENCE_RULE = (
    "A multitask model counts as clearly better (or worse) at burst-length prediction than the duration-only "
    "reference (lambda_sw = 0, lambda_dur = 1) only if the mean of the paired per-seed test duration-accuracy "
    "differences (multitask minus duration-only) is larger in magnitude than their sd; otherwise it is a tie within "
    "seed noise. A claim about multitask learning as a whole requires the same verdict on both backbones. The "
    "duration-only reference was added after the main test results were seen; this rule was fixed before its own "
    "results."
)


def duration_verdict(difference: Mapping[str, float]) -> str:
    if difference["mean"] > difference["sd"]:
        return "multitask better"
    if -difference["mean"] > difference["sd"]:
        return "multitask worse"
    return "tie"


def paired_duration_difference(multitask_runs: Mapping[str, Any], reference_runs: Mapping[str, Any]) -> Dict[str, Any]:
    seeds = sorted(set(multitask_runs) & set(reference_runs))
    accuracy = [multitask_runs[s]["overall"]["duration_accuracy"] - reference_runs[s]["overall"]["duration_accuracy"] for s in seeds]
    balanced = [multitask_runs[s]["duration_confusion"]["balanced_accuracy"] - reference_runs[s]["duration_confusion"]["balanced_accuracy"]
                for s in seeds]
    mean_sd = lambda values: {"mean": sum(values) / len(values),
                              "sd": (sum((v - sum(values) / len(values)) ** 2 for v in values) / (len(values) - 1)) ** 0.5
                              if len(values) > 1 else 0.0, "n": len(values)}
    result = {"seeds": [int(s) for s in seeds], "duration_accuracy": mean_sd(accuracy), "duration_balanced_accuracy": mean_sd(balanced)}
    result["verdict"] = duration_verdict(result["duration_accuracy"])
    return result


METRICS =("anticipatory_f1", "precision", "recall", "duration_accuracy", "duration_balanced_accuracy", "universality_std")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def stat(value: Any) -> Optional[Dict[str, float]]:
    """Normalise a metric to {"mean", "sd", "n"}."""

    if value is None:
        return None
    if isinstance(value, Mapping):
        return {"mean": float(value["mean"]), "sd": float(value["sd"]), "n": int(value["n"])}
    return {"mean": float(value), "sd": 0.0, "n": 1}


def model_entry(backbone: str, weight: float, block: Mapping[str, Any], role: str) -> Dict[str, Any]:
    overall = block["overall"]
    confusion = block["duration_confusion_summed"]
    entry = {
        "paradigm": role,
        "backbone": backbone,
        "duration_weight": weight,
        "seeds": block["seeds"],
        "test": {metric: stat(overall.get(metric)) for metric in METRICS},
        "duration": {
            "majority_class_accuracy": confusion["majority_class_accuracy"],
            "per_class_recall": {name: values["recall"] for name, values in confusion["per_class"].items()},
            "target_share": {name: values["target_share"] for name, values in confusion["per_class"].items()},
        },
        "by_language_pair_f1": {pair: stat(values["anticipatory_f1"]) for pair, values in block["by_language_pair"].items()},
    }
    if weight == 0:
        entry["note"] = "Switch-only reference: the duration head is untrained, so its duration numbers are not meaningful."
        entry["test"]["duration_accuracy"] = entry["test"]["duration_balanced_accuracy"] = None
        entry["duration"] = None
    return entry


def naive_entry(naive: Mapping[str, Any]) -> Dict[str, Any]:
    overall = naive["overall"]
    return {
        "paradigm": "naive current-token baseline",
        "backbone": None,
        "duration_weight": None,
        "seeds": None,
        "test": {
            "anticipatory_f1": stat(overall["anticipatory_f1"]),
            "precision": stat(overall["precision"]),
            "recall": stat(overall["recall"]),
            "duration_accuracy": stat(overall["duration_accuracy"]),
            "duration_balanced_accuracy": None,
            "universality_std": stat(naive["universality_std"]),
        },
        "by_language_pair_f1": {pair: stat(values["anticipatory_f1"]) for pair, values in naive["by_language_pair"].items()},
        "definition": naive.get("definition"),
    }


def tied(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    """Two mean ± sd values are tied when their means differ by less than the larger sd."""

    return abs(a["mean"] - b["mean"]) < max(a["sd"], b["sd"])


def label(entry: Mapping[str, Any]) -> str:
    if entry["backbone"] is None:
        return entry["paradigm"]
    return f"{NAMES.get(entry['backbone'], entry['backbone'])}, {entry['paradigm']} (λ_dur = {entry['duration_weight']:g})"


def universality_answer(models: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    models = [m for m in models if m["test"]["universality_std"] is not None]  # not the duration-only reference
    ranked = sorted(models, key=lambda m: m["test"]["universality_std"]["mean"])
    lowest = ranked[0]
    learned = [m for m in ranked if m["backbone"] is not None]
    naive = next((m for m in models if m["backbone"] is None), None)
    per_pair = {}
    for model in models:
        values = [v["mean"] for v in model["by_language_pair_f1"].values()]
        mean = sum(values) / len(values)
        per_pair[label(model)] = {
            "worst_pair_f1": min(values),
            "best_pair_f1": max(values),
            "mean_pair_f1": mean,
            "coefficient_of_variation": model["test"]["universality_std"]["mean"] / mean,
        }
        if naive is not None and model is not naive:
            per_pair[label(model)]["pairs_above_naive"] = sum(
                model["by_language_pair_f1"][pair]["mean"] > naive["by_language_pair_f1"][pair]["mean"]
                for pair in naive["by_language_pair_f1"]
            )
    answer = {
        "question": "Which model paradigm achieved the lowest variance across language pairs?",
        "metric": "universality_std = population standard deviation of per-pair anticipatory F1 (lower is more uniform)",
        "lowest": {"model": label(lowest), "universality_std": lowest["test"]["universality_std"]},
        "tied_with_lowest": [label(m) for m in ranked[1:] if tied(m["test"]["universality_std"], lowest["test"]["universality_std"])],
        "lowest_among_learned_models": {"model": label(learned[0]), "universality_std": learned[0]["test"]["universality_std"]},
        "tied_with_lowest_learned": [
            label(m) for m in learned[1:] if tied(m["test"]["universality_std"], learned[0]["test"]["universality_std"])
        ],
        "tie_rule": "means differ by less than the larger seed sd",
        "per_pair": per_pair,
        "ranking": [{"model": label(m), "universality_std": m["test"]["universality_std"]} for m in ranked],
    }
    if naive is not None and lowest is naive:
        answer["caution"] = (
            "The naive baseline is the most uniform only because it is uniformly weak: every learned model beats it on "
            "the number of pairs given in per_pair.pairs_above_naive, and a low sigma is only meaningful alongside a "
            "high F1. Compare learned models with lowest_among_learned_models."
        )
    return answer


def burstiness_answer(naive: Mapping[str, Any], selected: Mapping[str, Mapping[str, Any]], controls, comparisons) -> Dict[str, Any]:
    out = {
        "question": "Did the multitask approach improve the model's understanding of switch burstiness?",
        "naive_duration_accuracy": naive["test"]["duration_accuracy"]["mean"],
        "by_backbone": {},
    }
    for backbone, entry in selected.items():
        control = controls.get(backbone)
        out["by_backbone"][backbone] = {
            "selected_duration_weight": entry["duration_weight"],
            "duration_accuracy": entry["test"]["duration_accuracy"],
            "duration_balanced_accuracy": entry["test"]["duration_balanced_accuracy"],
            "majority_class_accuracy": entry["duration"]["majority_class_accuracy"],
            "per_class_recall": entry["duration"]["per_class_recall"],
            "minus_naive_pp": 100 * (entry["test"]["duration_accuracy"]["mean"] - out["naive_duration_accuracy"]),
            "minus_majority_class_pp": 100 * (entry["test"]["duration_accuracy"]["mean"] - entry["duration"]["majority_class_accuracy"]),
            "control_duration_accuracy": control["test"]["duration_accuracy"] if control else None,
            "control_duration_balanced_accuracy": control["test"]["duration_balanced_accuracy"] if control else None,
            "selected_minus_control_duration_accuracy": comparisons.get(backbone, {}).get("selected_minus_control", {}).get("duration_accuracy"),
        }
        versus = comparisons.get(backbone, {}).get("vs_duration_only")
        if versus:
            out["by_backbone"][backbone]["selected_minus_duration_only"] = versus["selected_minus_duration_only"]
            out["by_backbone"][backbone]["control_minus_duration_only"] = versus["control_minus_duration_only"]
    verdicts = {values["selected_minus_duration_only"]["verdict"]
                for values in out["by_backbone"].values() if "selected_minus_duration_only" in values}
    if verdicts:
        out["multitask_vs_duration_only"] = {
            "rule": DURATION_REFERENCE_RULE,
            "verdict_by_backbone": {b: v["selected_minus_duration_only"]["verdict"]
                                    for b, v in out["by_backbone"].items() if "selected_minus_duration_only" in v},
            "claim_about_multitask_learning_as_a_whole": (
                next(iter(verdicts)) if len(verdicts) == 1 else "none: the backbones disagree (pre-registered rule)"
            ),
        }
    return out


def fmt(value: Optional[Mapping[str, float]], digits: int = 4, percent: bool = False) -> str:
    if value is None:
        return "–"
    scale, unit = (100, "%") if percent else (1, "")
    mean, sd = value["mean"] * scale, value["sd"] * scale
    shown_digits = 2 if percent else digits
    return f"{mean:.{shown_digits}f}{unit}" + (f" ± {sd:.{shown_digits}f}" if value.get("n", 1) > 1 else "")


def write_markdown(path: Path, result: Mapping[str, Any]) -> None:
    lines = [f"# Final performance ({result['preprocessing']['name']})", "",
             f"Test split, {result['setup']['test_records']} utterances from {len(result['setup']['language_pairs'])} "
             f"English-pivot pairs; mean ± sd over model seeds {result['setup']['seeds']}. The weight was selected on "
             "validation only and each model was scored on test once.", "",
             "| Model | λ_dur | Anticipatory F1 | Precision | Recall | Macro acc. (inter/intra) | Duration acc. | "
             "Balanced dur. acc. | σ_universality |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in result["models"]:
        test = entry["test"]
        weight = "–" if entry["duration_weight"] is None else f"{entry['duration_weight']:g}"
        name = entry["paradigm"] if entry["backbone"] is None else f"{NAMES.get(entry['backbone'])}: {entry['paradigm']}"
        lines.append(f"| {name} | {weight} | {fmt(test['anticipatory_f1'])} | {fmt(test['precision'])} | {fmt(test['recall'])} | "
                     f"{fmt(test.get('macro_average_accuracy'))} | {fmt(test['duration_accuracy'], percent=True)} | {fmt(test['duration_balanced_accuracy'])} | "
                     f"{fmt(test['universality_std'])} |")
    lines += ["", "## Paired comparisons (per-seed differences)", "",
              "| Backbone | Comparison | F1 | Duration acc. | σ_universality | Verdict |", "|---|---|---:|---:|---:|---|"]
    for backbone, comparison in result["comparisons"].items():
        sel = comparison.get("selected_minus_control")
        if sel:
            lines.append(f"| {NAMES.get(backbone)} | selected − 1.0 control | {fmt(sel['anticipatory_f1'])} | "
                         f"{fmt(sel['duration_accuracy'], percent=True)} | {fmt(sel['universality_std'])} | |")
        ref = comparison.get("reference_minus_selected")
        if ref:
            lines.append(f"| {NAMES.get(backbone)} | switch-only − selected | {fmt(ref['anticipatory_f1'])} | – | "
                         f"{fmt(ref.get('universality_std'))} | {comparison.get('reference_verdict', '')} |")
    uni = result["answers"]["universality"]
    lines += ["", "## Universality", "", f"Lowest σ: **{uni['lowest']['model']}** ({fmt(uni['lowest']['universality_std'])}). "
              f"Tied with it ({uni['tie_rule']}): {', '.join(uni['tied_with_lowest']) or 'none'}.", "",
              f"Lowest σ among learned models: **{uni['lowest_among_learned_models']['model']}** "
              f"({fmt(uni['lowest_among_learned_models']['universality_std'])}). Tied with it: "
              f"{', '.join(uni['tied_with_lowest_learned']) or 'none'}."]
    if uni.get("caution"):
        lines += ["", f"*{uni['caution']}*"]
    lines += ["", "| Model | Worst-pair F1 | Best-pair F1 | Mean pair F1 | σ / mean | Pairs above naive |", "|---|---:|---:|---:|---:|---:|"]
    for model, values in uni["per_pair"].items():
        lines.append(f"| {model} | {values['worst_pair_f1']:.3f} | {values['best_pair_f1']:.3f} | {values['mean_pair_f1']:.3f} | "
                     f"{values['coefficient_of_variation']:.3f} | {values.get('pairs_above_naive', '–')} |")
    burst = result["answers"]["burstiness"]
    lines += ["", "## Burstiness (duration head)", "", f"Naive baseline duration accuracy: {100 * burst['naive_duration_accuracy']:.2f}%.", "",
              "| Backbone | Selected λ_dur | Duration acc. | − naive (pp) | − majority class (pp) | Balanced acc. | Recall short / medium / long |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for backbone, values in burst["by_backbone"].items():
        recall = values["per_class_recall"]
        lines.append(f"| {NAMES.get(backbone)} | {values['selected_duration_weight']:g} | {fmt(values['duration_accuracy'], percent=True)} | "
                     f"{values['minus_naive_pp']:+.2f} | {values['minus_majority_class_pp']:+.2f} | "
                     f"{fmt(values['duration_balanced_accuracy'])} | "
                     f"{recall['short']:.2f} / {recall['medium']:.2f} / {recall['long']:.2f} |")
    versus = burst.get("multitask_vs_duration_only")
    if versus:
        lines += ["", "### Multitask vs duration-only reference (paired per-seed test differences)", "",
                  "| Backbone | Comparison | Duration acc. | Balanced acc. | Verdict |", "|---|---|---:|---:|---|"]
        for backbone, values in burst["by_backbone"].items():
            for key, name in (("selected_minus_duration_only", "selected multitask − duration-only"),
                              ("control_minus_duration_only", "1.0 control − duration-only")):
                if key in values:
                    diff = values[key]
                    lines.append(f"| {NAMES.get(backbone)} | {name} | {fmt(diff['duration_accuracy'], percent=True)} | "
                                 f"{fmt(diff['duration_balanced_accuracy'])} | {diff['verdict']} |")
        lines += ["", f"Claim about multitask learning as a whole: **{versus['claim_about_multitask_learning_as_a_whole']}**.",
                  "", f"Rule: {versus['rule']}"]
    if result.get("history"):
        lines += ["", "## Progress since Update 2 (test)", "",
                  "| Stage | Model | λ_dur | Seeds | Duration unit | F1 | Duration acc. | σ_universality |", "|---|---|---:|---:|---|---:|---:|---:|"]
        for row in result["history"]:
            lines.append(f"| {row['stage']} | {row['model']} | {row['duration_weight']:g} | {row['seeds']} | {row['duration_unit']} | "
                         f"{fmt(row['anticipatory_f1'])} | {fmt(row['duration_accuracy'], percent=True)} | {fmt(row['universality_std'])} |")
    qualitative = result["answers"].get("qualitative")
    if qualitative:
        lines += ["", "## Qualitative: recall by switch type (selected weight)", "",
                  "| Backbone | Inter-sentential | Intra-sentential | Tag | Macro (inter + intra) | Macro (all three) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for backbone, values in qualitative["recall_by_switch_type"].items():
            macro = qualitative["macro_average"][backbone]
            lines.append(f"| {NAMES.get(backbone)} | " +
                         " | ".join(fmt(values[t], 3) for t in ("inter-sentential", "intra-sentential", "tag")) +
                         f" | {fmt(macro['inter_vs_intra']['recall'], 3)} | {fmt(macro['all_types']['recall'], 3)} |")
        lines.append(f"\nDetails: `{qualitative['source']}`.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def history_rows(preset: str, backbones: Sequence[str]) -> List[Dict[str, Any]]:
    rows = []
    colab = REPO_ROOT / "results" / "loss_weight_ablation_colab_fp32" / "selected_test.json"
    if colab.exists():
        data = read(colab)
        config = data.get("experiment_config", {})
        rows.append({
            "stage": "Update 2 (Colab, FP32)", "model": NAMES.get(config.get("backbone", "xlmr"), "XLM-R"),
            "duration_weight": data["selected_candidate"]["duration_weight"], "seeds": 1,
            "duration_unit": "XLM-R sub-word", "anticipatory_f1": stat(data["overall"]["anticipatory_f1"]),
            "duration_accuracy": stat(data["overall"]["duration_accuracy"]), "universality_std": stat(data["universality_std"]),
            "source": str(colab.relative_to(REPO_ROOT)),
        })
    for backbone in backbones:
        path = REPO_ROOT / "results" / f"loss_weight_ablation_{preset}" / backbone / "selected_test.json"
        if not path.exists():
            continue
        data = read(path)
        block = data["per_weight"][_weight_key(data)]
        rows.append({
            "stage": "Final", "model": NAMES.get(backbone, backbone), "duration_weight": data["selected_weight"],
            "seeds": len(block["seeds"]), "duration_unit": "word",
            "anticipatory_f1": stat(block["overall"]["anticipatory_f1"]),
            "duration_accuracy": stat(block["overall"]["duration_accuracy"]),
            "universality_std": stat(block["overall"]["universality_std"]),
            "source": str(path.relative_to(REPO_ROOT)),
        })
    return rows


def _weight_key(data: Mapping[str, Any], weight: Optional[float] = None) -> str:
    weight = data["selected_weight"] if weight is None else weight
    for key in data["per_weight"]:
        if float(key) == float(weight):
            return key
    raise KeyError(f"weight {weight} not in {list(data['per_weight'])}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preprocessing", default="v3")
    parser.add_argument("--backbones", nargs="+", default=["xlmr", "mbert"])
    parser.add_argument("--naive", default=None, help="default results/naive_baseline_14pairs_neutral_<preset>.json")
    parser.add_argument("--output", default=None, help="default results/final_performance_<preset>.json")
    args = parser.parse_args(argv)

    preset = args.preprocessing
    results = REPO_ROOT / "results"
    naive_path = Path(args.naive or results / f"naive_baseline_14pairs_neutral_{preset}.json").resolve()
    output = Path(args.output or results / f"final_performance_{preset}.json")
    naive = naive_entry(read(naive_path))

    models: List[Dict[str, Any]] = [naive]
    selected, controls, comparisons, configs = {}, {}, {}, {}
    for backbone in args.backbones:
        data = read(results / f"loss_weight_ablation_{preset}" / backbone / "selected_test.json")
        configs[backbone] = data["experiment_config"]
        chosen = float(data["selected_weight"])
        roles = {chosen: "multitask, selected on validation", 1.0: "multitask, equal-weight control", 0.0: "switch-only reference"}
        for weight in data["test_plan"]["weights"]:
            entry = model_entry(backbone, float(weight), data["per_weight"][_weight_key(data, weight)], roles[float(weight)])
            models.append(entry)
            if float(weight) == chosen:
                selected[backbone] = entry
            elif float(weight) == 1.0:
                controls[backbone] = entry
        comparison = {}
        if "paired_difference_vs_control" in data:
            comparison["selected_minus_control"] = {k: stat(v) for k, v in data["paired_difference_vs_control"].items()}
        reference = data.get("switch_only_reference_vs_selected")
        if reference:
            comparison["reference_minus_selected"] = {k: stat(v) for k, v in reference["difference_reference_minus_selected"].items()}
            comparison["reference_verdict"] = reference["verdict"]
            comparison["reference_rule"] = reference["rule"]
        duration_path = results / f"loss_weight_ablation_{preset}_duration_only" / backbone / "selected_test.json"
        if duration_path.exists():
            duration_data = read(duration_path)
            block = duration_data["per_weight"][_weight_key(duration_data, 1.0)]
            entry = model_entry(backbone, 1.0, block, "duration-only reference")
            entry["switch_weight"] = 0.0
            entry["note"] = "Duration-only reference: the switch head is untrained, so its switch numbers are not meaningful."
            for metric in ("anticipatory_f1", "precision", "recall", "universality_std"):
                entry["test"][metric] = None
            entry["by_language_pair_f1"] = {}
            models.append(entry)
            duration_runs = block["runs"]
            comparison["vs_duration_only"] = {
                "source": str(duration_path.relative_to(REPO_ROOT)),
                "selected_minus_duration_only": paired_duration_difference(
                    data["per_weight"][_weight_key(data)]["runs"], duration_runs),
                "control_minus_duration_only": paired_duration_difference(
                    data["per_weight"][_weight_key(data, 1.0)]["runs"], duration_runs),
                "rule": DURATION_REFERENCE_RULE,
            }
        comparisons[backbone] = comparison

    config = configs[args.backbones[0]]
    verdicts = {c.get("reference_verdict") for c in comparisons.values() if c.get("reference_verdict")}
    qualitative_path = results / f"qualitative_analysis_{preset}" / "summary.json"
    answers: Dict[str, Any] = {
        "universality": universality_answer(models),
        "burstiness": burstiness_answer(naive, selected, controls, comparisons),
        "duration_loss_and_switch_prediction": {
            "question": "Does adding the duration loss help switch prediction (switch-only reference vs selected multitask)?",
            "verdict_by_backbone": {b: c.get("reference_verdict") for b, c in comparisons.items()},
            "claim_about_the_duration_task_as_a_whole": (
                next(iter(verdicts)) if len(verdicts) == 1 else "none: the backbones disagree (pre-registered rule)"
            ),
        },
    }
    if qualitative_path.exists():
        qualitative = read(qualitative_path)
        answers["qualitative"] = {
            "source": str(qualitative_path.relative_to(REPO_ROOT)),
            "recall_by_switch_type": {
                b: {t: v["recall"] for t, v in r["by_switch_type"].items()} for b, r in qualitative["selected_weight"].items()
            },
            "recall_by_switch_type_without_suspect": {
                b: {t: v["recall"] for t, v in r["by_switch_type_without_suspect"].items()}
                for b, r in qualitative["selected_weight"].items()
            },
            "macro_average": {b: r["macro_average"] for b, r in qualitative["selected_weight"].items()},
            "macro_average_without_suspect": {
                b: r["macro_average_without_suspect"] for b, r in qualitative["selected_weight"].items()
            },
        }
        macro_by_model = {(b, float(qualitative["metadata"][b]["selected_weight"])): r["macro_average"]
                          for b, r in qualitative["selected_weight"].items()}
        for key, r in qualitative["other_weights"].items():
            backbone, weight = key.split("/")
            macro_by_model[(backbone, float(weight))] = r["macro_average"]
        for entry in models:
            macro = None if entry.get("switch_weight") == 0.0 else macro_by_model.get((entry["backbone"], entry["duration_weight"]))
            entry["test"]["macro_average_accuracy"] = stat(macro["inter_vs_intra"]["recall"]) if macro else None
            entry["test"]["macro_average_accuracy_all_types"] = stat(macro["all_types"]["recall"]) if macro else None

    result = {
        "title": "SwitchLingua anticipatory code-switch prediction: final performance",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preprocessing": config.get("preprocessing", {"name": "v2"}),
        "segmenters": config.get("segmenters"),
        "setup": {
            "language_pairs": config["language_pairs"],
            "rows_per_pair": config["rows_per_pair"],
            "utterances_per_row": config["utterances_per_row"],
            "punctuation_mode": config["punctuation_mode"],
            "duration_unit": config["duration_unit"],
            "duration_classes": {"short": "1-2 words", "medium": "3-6 words", "long": "7+ words"},
            "epochs": config["epochs"], "learning_rate": config["learning_rate"], "batch_size": config["batch_size"],
            "max_length": config["max_length"], "precision": config["precision"], "gpu": config["gpu"],
            "seeds": selected[args.backbones[0]]["seeds"],
            "test_records": read(results / f"loss_weight_ablation_{preset}" / args.backbones[0] / "selected_test.json")["test_record_count"],
            "selection_rule": config["selection_rule"],
            "reference_rule": config["reference_rule"],
        },
        "metric_definitions": {
            "anticipatory_f1": "F1 of the switch class: at token t, predict whether token t+1 is in a different language, from the prefix only",
            "duration_accuracy": "accuracy of the short/medium/long class of the upcoming burst, at true switch positions",
            "duration_balanced_accuracy": "mean per-class recall of the duration head (insensitive to the majority class)",
            "macro_average_accuracy": "unweighted mean of switch recall (the switch head's accuracy at true switches) over "
                                      "inter- and intra-sentential switches; _all_types also includes tag switches. Switch "
                                      "types come from examples/qualitative_analysis.py, so learned models only",
            "universality_std": "population standard deviation of per-pair anticipatory F1 (lower = more uniform)",
        },
        "models": models,
        "comparisons": comparisons,
        "answers": answers,
        "history": history_rows(preset, args.backbones),
        "sources": {
            "naive": str(naive_path.relative_to(REPO_ROOT)),
            "ablation": f"results/loss_weight_ablation_{preset}/<backbone>/selected_test.json",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(output.with_suffix(".md"), result)
    print(f"Wrote {output} and {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
