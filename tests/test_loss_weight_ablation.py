"""Unit tests for examples/loss_weight_ablation.py (no GPU or real data)."""

import importlib.util
import gzip
from pathlib import Path

import pytest
import torch

from src.streaming_dataloader import create_streaming_dataloader
from src.train import collect_predictions
from tests.test_train import loader, make_records, tiny_model

RUNNER_PATH = Path(__file__).resolve().parents[1] / "examples" / "loss_weight_ablation.py"
spec = importlib.util.spec_from_file_location("loss_weight_ablation", RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def rows(values):
    """values: {weight: [(f1, duration_accuracy) per seed]} for seeds 42, 43, 44 ..."""
    return [
        {
            "duration_weight": weight,
            "model_seed": 42 + index,
            "validation_f1": f1,
            "validation_duration_accuracy": accuracy,
            "best_epoch": 5,
        }
        for weight, per_seed in values.items()
        for index, (f1, accuracy) in enumerate(per_seed)
    ]


def test_label_for_matches_notebook_names():
    assert runner.label_for(1.0) == "duration_1p0"
    assert runner.label_for(0.125) == "duration_0p125"
    assert runner.label_for(0.2) == "duration_0p2"
    assert runner.label_for(0) == "duration_0p0"


def test_selection_uses_seed_means_and_duration_guard():
    selection = runner.apply_selection_rule(rows({
        1.0: [(0.60, 0.62), (0.61, 0.62), (0.59, 0.62)],
        0.5: [(0.62, 0.62), (0.63, 0.62), (0.62, 0.62)],
        # best F1 but fails the 1 pp duration guard
        0.2: [(0.70, 0.605), (0.70, 0.605), (0.70, 0.605)],
    }), max_duration_drop_pp=1.0)
    assert selection["selected_weight"] == 0.5
    by_weight = {entry["duration_weight"]: entry for entry in selection["summary"]}
    assert not by_weight[0.2]["passes_duration_guard"]
    # Paired per-seed differences: 0.02, 0.02, 0.03.
    assert by_weight[0.5]["f1_minus_control"]["mean"] == pytest.approx(0.07 / 3)
    assert selection["seeds"] == [42, 43, 44]


def test_selection_breaks_f1_ties_by_duration_accuracy_and_flags_close_weights():
    selection = runner.apply_selection_rule(rows({
        1.0: [(0.60, 0.60), (0.60, 0.60)],
        0.3: [(0.63, 0.61), (0.63, 0.61)],
        0.2: [(0.63, 0.62), (0.63, 0.62)],
    }), max_duration_drop_pp=1.0)
    assert selection["selected_weight"] == 0.2
    assert [entry["duration_weight"] for entry in selection["within_one_sd_of_selected"]] == [0.3]
    assert not selection["clear_winner"]


def test_zero_weight_is_a_reference_and_never_selected():
    selection = runner.apply_selection_rule(rows({
        1.0: [(0.60, 0.60), (0.60, 0.60)],
        0.0: [(0.70, 0.60), (0.70, 0.60)],
    }), max_duration_drop_pp=1.0)
    assert selection["selected_weight"] == 1.0
    reference = next(entry for entry in selection["summary"] if entry["duration_weight"] == 0.0)
    assert reference["reference_only"] and not reference["eligible"]


def test_reference_is_judged_against_the_selected_weight_with_paired_seed_differences():
    better = runner.apply_selection_rule(rows({
        1.0: [(0.60, 0.60), (0.61, 0.60), (0.62, 0.60)],
        0.2: [(0.62, 0.61), (0.63, 0.61), (0.64, 0.61)],
        0.0: [(0.64, 0.30), (0.65, 0.30), (0.66, 0.30)],  # +0.02 on every seed
    }), max_duration_drop_pp=1.0)
    assert better["selected_weight"] == 0.2
    assert better["reference_vs_selected"]["verdict"] == "reference better"
    assert better["reference_vs_selected"]["f1_reference_minus_selected"]["mean"] == pytest.approx(0.02)

    noisy = runner.apply_selection_rule(rows({
        1.0: [(0.60, 0.60), (0.60, 0.60), (0.60, 0.60)],
        0.2: [(0.62, 0.61), (0.62, 0.61), (0.62, 0.61)],
        0.0: [(0.66, 0.30), (0.60, 0.30), (0.61, 0.30)],  # mean +0.0033, sd 0.032
    }), max_duration_drop_pp=1.0)
    assert noisy["reference_vs_selected"]["verdict"] == "tie"
    assert runner.reference_verdict({"mean": -0.02, "sd": 0.01}) == "reference worse"


def test_selection_requires_control_and_matching_seeds():
    with pytest.raises(ValueError, match="control"):
        runner.apply_selection_rule(rows({0.5: [(0.6, 0.6)]}), max_duration_drop_pp=1.0)
    unequal = rows({1.0: [(0.6, 0.6), (0.6, 0.6)], 0.5: [(0.6, 0.6)]})
    with pytest.raises(ValueError, match="same model seeds"):
        runner.apply_selection_rule(unequal, max_duration_drop_pp=1.0)


def test_confusion_summary_reports_per_class_and_majority_rates():
    summary = runner.confusion_summary([[8, 1, 1], [2, 2, 0], [1, 0, 5]])
    assert summary["accuracy"] == pytest.approx(15 / 20)
    assert summary["per_class"]["short"]["recall"] == pytest.approx(0.8)
    assert summary["per_class"]["long"]["precision"] == pytest.approx(5 / 6)
    assert summary["majority_class_accuracy"] == pytest.approx(10 / 20)
    assert summary["balanced_accuracy"] == pytest.approx((0.8 + 0.5 + 5 / 6) / 3)


def test_prediction_dump_is_aligned_with_collect_predictions(tmp_path):
    records = []
    for row_id, length in ((7, 9), (8, 6), (9, 12)):
        switch = [-100] + [0] * (length - 3) + [-100, -100]
        duration = [-100] + [-1] * (length - 3) + [-100, -100]
        switch[2], duration[2] = 1, 1  # one switch into a medium burst at position 2
        records.append({
            "input_ids": [2] + [10 + i for i in range(length - 2)] + [3],
            "attention_mask": [1] * length,
            "subword_language_ids": [None] + ["es"] * (length - 2) + [None],
            "switch_labels": switch,
            "duration_labels": duration,
            "word_ids": [None] + list(range(length - 2)) + [None],
            "language_pair": "Spanish-English",
            "row_id": row_id,
            "utterance_index": 0,
        })
    max_length = 8  # truncates the last record, like the real loaders
    loader = create_streaming_dataloader(records, batch_size=2, pad_token_id=0, max_length=max_length)
    predictions = collect_predictions(tiny_model(), loader, torch.device("cpu"))
    switch_index, duration_index = runner.prediction_index(records, max_length)
    assert len(switch_index) == predictions["switch_targets"].numel()
    assert len(duration_index) == predictions["duration_targets"].numel() == 3

    path = tmp_path / "dump.csv.gz"
    runner.write_prediction_dump(path, predictions, 0.5, switch_index, duration_index)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert len(lines) == 1 + len(switch_index)
    switch_rows = [line.split(",") for line in lines[1:] if line.split(",")[6] == "1"]
    assert [(row[1], row[3], row[8]) for row in switch_rows] == [("7", "2", "1"), ("8", "2", "1"), ("9", "2", "1")]


def test_duration_only_training_keeps_best_duration_epoch_and_leaves_switch_head_untrained():
    model = tiny_model()
    model.switch_weight, model.duration_weight = 0.0, 1.0
    switch_head_before = model.switch_head.weight.detach().clone()
    train = make_records("Spanish-English", 32)
    history = runner.train_keeping_best_duration_epoch(
        model, loader(train, shuffle=True), loader(train[:8]), device=torch.device("cpu"),
        epochs=3, learning_rate=5e-3, weight_decay=0.0, warmup_ratio=0.1, grad_clip=1.0, log_every=4,
    )
    accuracies = [entry["validation_duration_accuracy"] for entry in history["epochs"]]
    assert history["selected_by"] == "validation_duration_accuracy"
    assert history["best_epoch"] == 1 + accuracies.index(max(accuracies))
    assert history["best_validation_duration_accuracy"] == max(accuracies)
    assert torch.equal(model.switch_head.weight, switch_head_before)  # lambda_sw = 0: no gradient reaches it
