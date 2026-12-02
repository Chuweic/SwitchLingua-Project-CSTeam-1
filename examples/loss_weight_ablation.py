"""Duration loss-weight sweep for the causal dual-head model: L = L_switch + lambda_dur * L_duration.

    PYTHONPATH=. python examples/loss_weight_ablation.py --stage sweep --backbone xlmr
    PYTHONPATH=. python examples/loss_weight_ablation.py --stage test --backbone xlmr --test-control --test-reference
    PYTHONPATH=. python examples/loss_weight_ablation.py --stage figures --backbone xlmr

The sweep trains every (seed, weight), keeps each run's best validation epoch and selects the weight on
validation; the test stage scores the plan once. lambda_dur = 0 is a switch-only reference and is never
selected. ``--switch-weight 0`` trains the duration-only reference; ``--smoke`` runs a tiny end-to-end check.
"""

from __future__ import annotations

import argparse
import gzip
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from src import train as project_train
from src.multitask_model import CausalMultitaskModel
from src.streaming_dataloader import create_streaming_dataloader
from src.switchlingua_labels import (
    DEFAULT_PREPROCESSING,
    DURATION_UNIT,
    IGNORE_INDEX,
    PREPROCESSING,
    SELECTED_LANGUAGE_PAIRS,
    SPLIT_ORDER,
    cross_split_exclusions,
    get_preprocessing,
    load_fast_tokenizer,
    records_from_parquet,
    segmenter_versions,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = "examples/loss_weight_ablation.py"
SOURCE_FILES = (
    "src/train.py",
    "src/multitask_model.py",
    "src/streaming_dataloader.py",
    "src/switchlingua_labels.py",
)
EXPECTED_DATA_SHA256 = {
    "train": "51f50db2ebd48fae5fc30a0f7212fb7118c5255e317a2ef1bbe66318999991a4",
    "validation": "0b89560665339b1b1b949e75ded89e09394d74424c181697b4d822ce8e9ca073",
    "test": "a0e823191a6a2d54291d9bbe31f13ca52657f2a2f1561c10727763e2f3574ccb",
}
DURATION_CLASSES = ("short", "medium", "long")

# Settings shared by every run.
FIXED = {
    "punctuation_mode": "neutral",
    "language_pairs": list(SELECTED_LANGUAGE_PAIRS),
    "rows_per_pair": {"train": 500, "validation": 150, "test": 150},
    "utterances_per_row": 2,
    "data_seed": 42,
    "epochs": 8,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "gradient_clip": 1.0,
    "dropout": 0.1,
    "batch_size": 32,
    "max_length": 128,
    "switch_weight": 1.0,
}
SMOKE_OVERRIDES = {"epochs": 1, "rows_per_pair": {"train": 10, "validation": 10, "test": 10}}
REFERENCE_RULE = (
    "The lambda_dur = 0 switch-only reference is never selected or used for later training. It counts as clearly "
    "better (or worse) than the selected weight only if the mean of the paired per-seed switch-F1 differences "
    "(reference minus selected) is larger in magnitude than their sd; otherwise it is a tie within seed noise. A "
    "claim about the duration task as a whole requires the same verdict on both backbones."
)
DEFAULT_WEIGHTS = (1.0, 0.5, 0.3, 0.2, 0.125)
DEFAULT_SEEDS = (42, 43, 44)
SMOKE_WEIGHTS = (1.0, 0.5)
SMOKE_SEEDS = (42, 43)

# Strict keys must match to resume a results folder; soft keys are only logged.
STRICT_KEYS = (
    "backbone", "model", "tokenizer", "precision", "device", "duration_unit", "source_sha256",
    "dataset_sha256", "max_duration_drop_pp", "record_counts", "lid_vocab", "preprocessing", "segmenters",
    *FIXED.keys(),
)
SOFT_KEYS = ("gpu", "python", "pytorch", "transformers", "cuda", "code_commit", "git_dirty", "runner_sha256")

# Chart colours; slot 1 is the 1.0 control.
INK, INK_MUTED, GRID = "#191919", "#666666", "#e6e5e1"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


# --- small helpers -------------------------------------------------------------------------------


class Tee:
    """Send everything printed to stdout to a log file as well."""

    def __init__(self, stream, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = stream
        self.handle = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, text):
        self.stream.write(text)
        self.handle.write(text)

    def flush(self):
        self.stream.flush()
        self.handle.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def label_for(weight: float) -> str:
    return "duration_" + f"{float(weight)}".replace(".", "p")


def mean_sd(values: Sequence[float]) -> Dict[str, float]:
    values = [float(value) for value in values]
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def differences(current: Mapping[str, Any], saved: Mapping[str, Any], keys: Iterable[str]) -> Dict[str, Any]:
    normalise = lambda value: json.loads(json.dumps(value))
    return {
        key: (saved.get(key), normalise(current.get(key)))
        for key in keys
        if saved.get(key) != normalise(current.get(key))
    }


# --- model, data, paths ----------------------------------------------------------------------------


class AutocastMultitaskModel(CausalMultitaskModel):
    """The project's model with its forward pass under BF16 autocast."""

    def __init__(self, *args, autocast_dtype: Optional[torch.dtype] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.autocast_dtype = autocast_dtype

    def forward(self, *args, **kwargs):
        if self.autocast_dtype is None:
            return super().forward(*args, **kwargs)
        with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
            return super().forward(*args, **kwargs)


def make_model(settings: Mapping[str, Any], duration_weight: float) -> AutocastMultitaskModel:
    return AutocastMultitaskModel(
        model_name=settings["model"],
        switch_weight=settings["switch_weight"],
        duration_weight=duration_weight,
        dropout=settings["dropout"],
        autocast_dtype=torch.bfloat16 if settings["precision"] == "bf16" else None,
    )


def preprocessing_name(settings: Mapping[str, Any]) -> str:
    # configs written before presets existed have no "preprocessing" key
    return settings.get("preprocessing", {}).get("name", "v2")


def build_records(settings: Mapping[str, Any], split: str, tokenizer: Any, data_dir: Path) -> List[Dict[str, Any]]:
    # data_seed fixes the sampled rows; later splits skip utterances already sampled earlier
    preset = preprocessing_name(settings)
    common = {
        "language_pairs": settings["language_pairs"],
        "max_utterances_per_row": settings["utterances_per_row"],
        "seed": settings["data_seed"],
        "preprocessing": preset,
    }
    exclude = cross_split_exclusions(
        split,
        {name: str(data_dir / f"{name}.parquet") for name in SPLIT_ORDER},
        rows_per_pair=settings["rows_per_pair"],
        **common,
    )
    return records_from_parquet(
        str(data_dir / f"{split}.parquet"),
        tokenizer,
        max_rows_per_pair=settings["rows_per_pair"][split],
        punctuation_mode=settings["punctuation_mode"],
        exclude_texts=exclude,
        **common,
    )


def build_loader(records, tokenizer, settings, *, shuffle: bool, lid_vocab=None, generator_seed: int = 0):
    return create_streaming_dataloader(
        records,
        batch_size=settings["batch_size"],
        shuffle=shuffle,
        pad_token_id=tokenizer.pad_token_id,
        lid_vocab=lid_vocab,
        max_length=settings["max_length"],
        generator=torch.Generator().manual_seed(generator_seed) if shuffle else None,
    )


class Layout:
    def __init__(self, args: argparse.Namespace):
        suffix = "_smoke" if args.smoke else ""
        self.results = Path(args.results_root + suffix) / args.backbone
        self.checkpoints = Path(args.checkpoint_root + suffix) / args.backbone
        self.figures = self.results / "figures"
        self.config = self.results / "experiment_config.json"

    def run_json(self, seed: int, weight: float) -> Path:
        return self.results / f"seed_{seed}" / f"{label_for(weight)}.json"

    def checkpoint(self, seed: int, weight: float) -> Path:
        return self.checkpoints / f"seed_{seed}" / f"{label_for(weight)}.pt"


# --- environment and metadata ----------------------------------------------------------------------


def resolve_device(args: argparse.Namespace) -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. This runner is meant for the RTX 5090 machine.")
    device = torch.device("cuda")
    if args.precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("This GPU has no native BF16; rerun with --precision fp32.")
        probe = torch.randn(16, 16, device=device, requires_grad=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            product = probe @ probe
        assert product.dtype == torch.bfloat16, f"autocast produced {product.dtype}, not bfloat16"
        product.float().square().mean().backward()
    return device


def base_settings(args: argparse.Namespace, data_dir: Path) -> Dict[str, Any]:
    fixed = json.loads(json.dumps(FIXED))
    if args.smoke:
        fixed.update(json.loads(json.dumps(SMOKE_OVERRIDES)))
    model_name = project_train.BACKBONES[args.backbone]
    import transformers

    settings = {
        "runner": RUNNER,
        "backbone": args.backbone,
        "model": model_name,
        "tokenizer": model_name,
        "precision": args.precision,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "code_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", *SOURCE_FILES)),
        "runner_sha256": sha256(REPO_ROOT / RUNNER),
        "source_sha256": {name: sha256(REPO_ROOT / name) for name in SOURCE_FILES},
        "dataset_sha256": {split: sha256(data_dir / f"{split}.parquet") for split in ("train", "validation")},
        "duration_unit": DURATION_UNIT,
        "preprocessing": get_preprocessing(args.preprocessing).as_dict(),
        "segmenters": segmenter_versions(args.preprocessing),
        "max_duration_drop_pp": args.max_duration_drop_pp,
        "smoke": bool(args.smoke),
        "selection_rule": (
            "For each duration weight, average validation anticipatory F1 and validation duration accuracy across "
            "model seeds, each at that run's best validation-F1 epoch. Eligible: mean duration accuracy >= the 1.0 "
            f"control's mean minus {args.max_duration_drop_pp:g} percentage points. Selected: eligible weight with "
            "the highest mean F1 (ties: higher mean duration accuracy). Weight 0 is a single-task reference and is "
            "never selected. The test split is not read before selection."
        ),
        "reference_rule": REFERENCE_RULE,
        **fixed,
    }
    settings["switch_weight"] = args.switch_weight
    if duration_only(settings):
        settings["selection_rule"] = (
            "Duration-only reference (lambda_sw = 0, lambda_dur = 1): no weight is selected; each run keeps its best "
            "validation duration-accuracy epoch. The test split is not read before the single test evaluation."
        )
        settings["epoch_selection"] = "validation_duration_accuracy"
    return settings


def check_data(data_dir: Path, args: argparse.Namespace, splits: Sequence[str]) -> None:
    for split in splits:
        path = data_dir / f"{split}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing {path}. See the README for the data download.")
        if not args.allow_other_data and sha256(path) != EXPECTED_DATA_SHA256[split]:
            raise SystemExit(f"{path} is not the expected project file (SHA-256 mismatch).")


# --- stage 1: sweep --------------------------------------------------------------------------------


def run_sweep(args: argparse.Namespace, layout: Layout, weights: Sequence[float], seeds: Sequence[int]) -> None:
    data_dir = Path(args.data_dir)
    check_data(data_dir, args, ("train", "validation"))
    device = resolve_device(args)
    settings = base_settings(args, data_dir)

    saved = read_json(layout.config) if layout.config.exists() else None
    if saved is not None:
        changed = differences(settings, saved, [key for key in STRICT_KEYS if key not in ("record_counts", "lid_vocab")])
        if changed:
            details = "\n".join(f"  {key}: before={old!r} now={new!r}" for key, (old, new) in changed.items())
            raise SystemExit(
                f"Settings differ from the runs already in {layout.results}:\n{details}\n"
                "Restore them, or pass a different --results-root to start a separate sweep."
            )
        for key, (old, new) in differences(settings, saved, SOFT_KEYS).items():
            log(f"Note: {key} changed since the first session ({old} -> {new}); each run records its own value.")

    pending = [(seed, weight) for seed in seeds for weight in weights if not layout.run_json(seed, weight).exists()]
    log(f"{args.backbone}: {len(seeds)} seeds x {len(weights)} weights; still to train: "
        f"{[f'seed {s} / {w:g}' for s, w in pending] or 'none'}")

    if pending:
        tokenizer = load_fast_tokenizer(settings["model"])
        started = time.time()
        log("Building TRAIN and VALIDATION records (the test split is not read in this stage) ...")
        train_records = build_records(settings, "train", tokenizer, data_dir)
        validation_records = build_records(settings, "validation", tokenizer, data_dir)
        train_loader = build_loader(train_records, tokenizer, settings, shuffle=True)
        validation_loader = build_loader(
            validation_records, tokenizer, settings, shuffle=False, lid_vocab=train_loader.dataset.lid_vocab
        )
        data_meta = {
            "record_counts": {"train": len(train_records), "validation": len(validation_records)},
            "lid_vocab": train_loader.dataset.lid_vocab,
        }
        log(f"{len(train_records)} train / {len(validation_records)} validation records, "
            f"{len(train_loader)} steps per epoch ({(time.time() - started) / 60:.1f} min to build)")
        if saved is not None:
            changed = differences(data_meta, saved, data_meta)
            if changed:
                raise SystemExit(f"Loaded data differs from the first session: {changed}")
        else:
            write_json(layout.config, {**settings, **data_meta})
            saved = read_json(layout.config)

        for index, (seed, weight) in enumerate(pending, start=1):
            log(f"=== {args.backbone} | seed {seed} | switch {settings['switch_weight']:g} / duration {weight:g} "
                f"(run {index} of {len(pending)}) ===")
            project_train.set_seed(seed)              # head initialisation and dropout stream
            train_loader.generator.manual_seed(seed)  # batch order
            model = make_model(settings, weight)
            run_started = time.time()
            trainer = train_keeping_best_duration_epoch if duration_only(settings) else project_train.train_model
            history = trainer(
                model,
                train_loader,
                validation_loader,
                device=device,
                epochs=settings["epochs"],
                learning_rate=settings["learning_rate"],
                weight_decay=settings["weight_decay"],
                warmup_ratio=settings["warmup_ratio"],
                grad_clip=settings["gradient_clip"],
                log_every=args.log_every,
            )  # best validation epoch restored
            train_minutes = (time.time() - run_started) / 60
            best = next(entry for entry in history["epochs"] if entry["epoch"] == history["best_epoch"])

            validation_predictions = project_train.collect_predictions(model, validation_loader, device)
            validation_summary = project_train.summarize(validation_predictions, history["threshold"])
            validation_summary["duration_confusion"] = duration_confusion(validation_predictions)

            checkpoint = layout.checkpoint(seed, weight)
            save_checkpoint(model, checkpoint)
            candidate = {
                "name": label_for(weight),
                "backbone": args.backbone,
                "model_seed": seed,
                "switch_weight": settings["switch_weight"],
                "duration_weight": weight,
                "best_epoch": history["best_epoch"],
                "threshold": history["threshold"],
                "validation_f1": best["validation_anticipatory_f1"],
                "validation_duration_accuracy": best["validation_duration_accuracy"],
                "validation_universality_std": validation_summary["universality_std"],
                "checkpoint": str(checkpoint.relative_to(REPO_ROOT) if checkpoint.is_absolute() else checkpoint),
                "train_minutes": round(train_minutes, 2),
                "gpu": settings["gpu"],
                "epoch_selected_by": history.get("selected_by", "validation_anticipatory_f1"),
            }
            run_meta = {key: value for key, value in settings.items()}
            run_meta.update({"model_seed": seed, "duration_weight": weight, "finished_at": datetime.now(timezone.utc).isoformat()})
            write_json(layout.run_json(seed, weight), {
                "run": run_meta,
                "candidate": candidate,
                "validation_at_best_epoch": validation_summary,
                "history": history,
                "data_split_usage": "Trained on train; epoch and threshold tuned on validation; test not accessed.",
            })
            log(f"VALIDATION F1 {candidate['validation_f1']:.4f} | duration acc "
                f"{candidate['validation_duration_accuracy']:.2%} | best epoch {candidate['best_epoch']} | "
                f"threshold {candidate['threshold']:.2f} | {train_minutes:.1f} min")
            remaining = len(pending) - index
            if remaining:
                log(f"Projected time left for this sweep: ~{remaining * train_minutes:.0f} min "
                    f"({remaining} runs at the last run's pace)")
            del model
            torch.cuda.empty_cache()

    if all(layout.run_json(seed, weight).exists() for seed in seeds for weight in weights):
        run_select(args, layout, weights, seeds)
    else:
        log("Not every (seed, weight) run exists yet; selection skipped.")


def duration_only(settings: Mapping[str, Any]) -> bool:
    return float(settings["switch_weight"]) == 0.0


def train_keeping_best_duration_epoch(
    model: torch.nn.Module,
    train_loader,
    validation_loader,
    *,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    grad_clip: float,
    log_every: int,
) -> Dict[str, Any]:
    """``src.train.train_model``, but keeps the best validation duration-accuracy epoch (for lambda_sw = 0)."""

    import copy

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(warmup_ratio * total_steps)

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step_history: List[Dict[str, float]] = []
    epoch_history: List[Dict[str, Any]] = []
    best = {"duration_accuracy": -1.0, "f1": -1.0, "epoch": 0, "threshold": 0.5, "state": None}
    step = 0
    started = time.time()
    window = {"loss": 0.0, "switch_loss": 0.0, "duration_loss": 0.0}
    for epoch in range(1, epochs + 1):
        model.train()
        running = {key: 0.0 for key in window}
        for batch in train_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                causal_mask=batch["causal_mask"].to(device),
                switch_labels=batch["switch_labels"].to(device),
                duration_labels=batch["duration_labels"].to(device),
            )
            optimizer.zero_grad()
            outputs["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            for key in running:
                value = float(outputs[key].detach())
                running[key] += value
                window[key] += value
            if step % log_every == 0:
                entry = {"step": step, "epoch": epoch}
                entry.update({f"train_{key}": value / log_every for key, value in window.items()})
                step_history.append(entry)
                window = {key: 0.0 for key in window}
                print(f"epoch {epoch} step {step}/{total_steps} loss {entry['train_loss']:.4f} "
                      f"(switch {entry['train_switch_loss']:.4f}, duration {entry['train_duration_loss']:.4f})", flush=True)

        predictions = project_train.collect_predictions(model, validation_loader, device)
        threshold = project_train.tune_threshold(predictions["switch_probabilities"], predictions["switch_targets"])
        validation = project_train._metrics(predictions, threshold)
        entry = {
            "epoch": epoch,
            "step": step,
            "seconds": time.time() - started,
            "validation_threshold": threshold,
            "validation_anticipatory_f1": validation["anticipatory_f1"],
            "validation_duration_accuracy": validation["duration_accuracy"],
        }
        entry.update({f"train_{key}": project_train._divide(value, len(train_loader)) for key, value in running.items()})
        entry.update({f"validation_{key}": value for key, value in predictions["losses"].items()})
        epoch_history.append(entry)
        print(f"epoch {epoch} done: train loss {entry['train_loss']:.4f}, val loss {entry['validation_loss']:.4f}, "
              f"val duration acc {entry['validation_duration_accuracy']:.4f} (switch head untrained)", flush=True)
        if validation["duration_accuracy"] > best["duration_accuracy"]:
            best = {
                "duration_accuracy": validation["duration_accuracy"],
                "f1": validation["anticipatory_f1"],
                "epoch": epoch,
                "threshold": threshold,
                "state": copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()}),
            }

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {
        "best_epoch": best["epoch"],
        "threshold": best["threshold"],
        "best_validation_anticipatory_f1": best["f1"],
        "best_validation_duration_accuracy": best["duration_accuracy"],
        "selected_by": "validation_duration_accuracy",
        "epochs": epoch_history,
        "steps": step_history,
    }


def save_checkpoint(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    os.replace(temporary, path)


def duration_confusion(predictions: Mapping[str, Any]) -> Dict[str, Any]:
    """Duration confusion matrix (rows: true class) at true switch positions."""

    targets = predictions["duration_targets"].tolist()
    predicted = predictions["duration_predictions"].tolist()
    matrix = [[0] * len(DURATION_CLASSES) for _ in DURATION_CLASSES]
    for target, guess in zip(targets, predicted):
        matrix[int(target)][int(guess)] += 1
    return confusion_summary(matrix)


def confusion_summary(matrix: Sequence[Sequence[int]]) -> Dict[str, Any]:
    total = sum(sum(row) for row in matrix)
    per_class = {}
    for index, name in enumerate(DURATION_CLASSES):
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        per_class[name] = {
            "support": support,
            "recall": matrix[index][index] / support if support else 0.0,
            "precision": matrix[index][index] / predicted if predicted else 0.0,
            "target_share": support / total if total else 0.0,
        }
    recalls = [values["recall"] for values in per_class.values()]
    return {
        "classes": list(DURATION_CLASSES),
        "matrix": [list(map(int, row)) for row in matrix],
        "per_class": per_class,
        "accuracy": sum(matrix[i][i] for i in range(len(matrix))) / total if total else 0.0,
        "balanced_accuracy": statistics.fmean(recalls),
        "majority_class_accuracy": max(values["target_share"] for values in per_class.values()),
    }


# --- stage 2: selection ----------------------------------------------------------------------------


def apply_selection_rule(rows: Sequence[Mapping[str, Any]], max_duration_drop_pp: float) -> Dict[str, Any]:
    """Average each weight's validation rows over seeds and select one duration weight."""

    weights = sorted({float(row["duration_weight"]) for row in rows}, reverse=True)
    if 1.0 not in weights:
        raise ValueError("the 1.0 control must be part of the grid")
    seeds_by_weight = {w: sorted(int(r["model_seed"]) for r in rows if float(r["duration_weight"]) == w) for w in weights}
    seed_sets = {tuple(seeds) for seeds in seeds_by_weight.values()}
    if len(seed_sets) != 1:
        raise ValueError(f"every weight needs the same model seeds: {seeds_by_weight}")
    seeds = list(next(iter(seed_sets)))
    lookup = {(float(r["duration_weight"]), int(r["model_seed"])): r for r in rows}

    def values(weight, key):
        return [float(lookup[(weight, seed)][key]) for seed in seeds]

    control_f1 = values(1.0, "validation_f1")
    control_accuracy = mean_sd(values(1.0, "validation_duration_accuracy"))["mean"]
    floor = control_accuracy - max_duration_drop_pp / 100.0
    summary = []
    for weight in weights:
        f1 = values(weight, "validation_f1")
        accuracy = values(weight, "validation_duration_accuracy")
        reference_only = weight == 0.0
        entry = {
            "duration_weight": weight,
            "seeds": seeds,
            "validation_f1": mean_sd(f1),
            "validation_duration_accuracy": mean_sd(accuracy),
            "best_epochs": [int(lookup[(weight, seed)]["best_epoch"]) for seed in seeds],
            "f1_minus_control": mean_sd([a - b for a, b in zip(f1, control_f1)]),
            "passes_duration_guard": statistics.fmean(accuracy) >= floor,
            "reference_only": reference_only,
        }
        entry["eligible"] = entry["passes_duration_guard"] and not reference_only
        summary.append(entry)

    eligible = [entry for entry in summary if entry["eligible"]]
    selected = max(
        eligible,
        key=lambda entry: (entry["validation_f1"]["mean"], entry["validation_duration_accuracy"]["mean"]),
    )
    close = []
    for entry in eligible:
        if entry is selected:
            continue
        gap = selected["validation_f1"]["mean"] - entry["validation_f1"]["mean"]
        spread = max(selected["validation_f1"]["sd"], entry["validation_f1"]["sd"])
        if gap <= spread:
            close.append({"duration_weight": entry["duration_weight"], "f1_gap": gap, "larger_sd": spread})
    result = {
        "selected_weight": selected["duration_weight"],
        "selected": selected,
        "summary": summary,
        "duration_guard_min_accuracy": floor,
        "control_mean_duration_accuracy": control_accuracy,
        "within_one_sd_of_selected": close,
        "clear_winner": not close,
        "seeds": seeds,
    }
    if 0.0 in weights:
        difference = mean_sd([
            reference - chosen
            for reference, chosen in zip(values(0.0, "validation_f1"), values(selected["duration_weight"], "validation_f1"))
        ])
        result["reference_vs_selected"] = {
            "f1_reference_minus_selected": difference,
            "verdict": reference_verdict(difference),
            "rule": REFERENCE_RULE,
        }
    return result


def reference_verdict(difference: Mapping[str, float]) -> str:
    """Apply REFERENCE_RULE to paired (reference - selected) F1 differences."""

    if difference["mean"] > difference["sd"]:
        return "reference better"
    if -difference["mean"] > difference["sd"]:
        return "reference worse"
    return "tie"


def run_select(args: argparse.Namespace, layout: Layout, weights: Sequence[float], seeds: Sequence[int]) -> Dict[str, Any]:
    missing = [(s, w) for s in seeds for w in weights if not layout.run_json(s, w).exists()]
    if missing:
        raise SystemExit(f"Missing runs, cannot select: {missing}")
    runs = {(s, w): read_json(layout.run_json(s, w)) for s in seeds for w in weights}
    rows = [run["candidate"] for run in runs.values()]
    if duration_only(read_json(layout.config)):
        return summarize_duration_only(layout, runs, rows, weights, seeds)
    selection = apply_selection_rule(rows, args.max_duration_drop_pp)
    config = read_json(layout.config)
    write_json(layout.results / "selection.json", {
        **selection,
        "candidates": rows,
        "metadata": config,
        "selection_uses_test": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    write_validation_tables(layout, selection, rows, config)
    write_validation_curves(layout, runs)
    plot_validation_by_weight(layout, selection, rows, config)
    plot_validation_curves(layout, runs, weights, config)
    return selection


def summarize_duration_only(layout, runs, rows, weights, seeds) -> Dict[str, Any]:
    """Validation summary of the duration-only reference (nothing to select)."""

    if list(weights) != [1.0]:
        raise SystemExit("The duration-only reference uses lambda_dur = 1.0 only.")
    config = read_json(layout.config)
    entry = {
        "duration_weight": 1.0,
        "switch_weight": 0.0,
        "validation_duration_accuracy": mean_sd([row["validation_duration_accuracy"] for row in rows]),
        "best_epochs": [row["best_epoch"] for row in sorted(rows, key=lambda r: r["model_seed"])],
        "note": "Switch head untrained: validation switch F1 is not meaningful and not reported.",
    }
    selection = {
        "selected_weight": 1.0,
        "summary": [entry],
        "seeds": list(seeds),
        "within_one_sd_of_selected": [],
        "clear_winner": None,
        "rule": "Duration-only reference (lambda_sw = 0, lambda_dur = 1): a single configuration, so no weight is "
                "selected; each run keeps its best validation duration-accuracy epoch. The test split is not read.",
    }
    write_json(layout.results / "selection.json", {
        **selection, "candidates": rows, "metadata": config, "selection_uses_test": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    write_validation_curves(layout, runs)
    name = {"xlmr": "XLM-R", "mbert": "mBERT"}.get(config["backbone"], config["backbone"])
    accuracy = entry["validation_duration_accuracy"]
    lines = [
        f"# {name} duration-only reference {preprocessing_name(config)} (validation)", "",
        f"λ_sw = 0, λ_dur = 1, model seeds {', '.join(map(str, seeds))}; each run at its best validation "
        "duration-accuracy epoch. The switch head is untrained, so switch F1 is not reported.", "",
        f"Validation duration accuracy: **{100 * accuracy['mean']:.2f} ± {100 * accuracy['sd']:.2f}%** "
        f"(best epochs {' '.join(map(str, entry['best_epochs']))}).", "",
    ]
    (layout.results / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return selection


def write_validation_tables(layout, selection, rows, config) -> None:
    fields = ["backbone", "model_seed", "switch_weight", "duration_weight", "best_epoch", "threshold",
              "validation_f1", "validation_duration_accuracy", "validation_universality_std", "train_minutes", "gpu"]
    with open(layout.results / "validation_runs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (-r["duration_weight"], r["model_seed"])))

    summary_fields = ["duration_weight", "n_seeds", "val_f1_mean", "val_f1_sd", "val_duration_acc_mean",
                      "val_duration_acc_sd", "f1_minus_control_mean", "f1_minus_control_sd", "best_epochs",
                      "passes_duration_guard", "eligible", "selected"]
    with open(layout.results / "validation_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for entry in selection["summary"]:
            writer.writerow({
                "duration_weight": entry["duration_weight"],
                "n_seeds": entry["validation_f1"]["n"],
                "val_f1_mean": entry["validation_f1"]["mean"],
                "val_f1_sd": entry["validation_f1"]["sd"],
                "val_duration_acc_mean": entry["validation_duration_accuracy"]["mean"],
                "val_duration_acc_sd": entry["validation_duration_accuracy"]["sd"],
                "f1_minus_control_mean": entry["f1_minus_control"]["mean"],
                "f1_minus_control_sd": entry["f1_minus_control"]["sd"],
                "best_epochs": " ".join(map(str, entry["best_epochs"])),
                "passes_duration_guard": entry["passes_duration_guard"],
                "eligible": entry["eligible"],
                "selected": entry["duration_weight"] == selection["selected_weight"],
            })

    name = {"xlmr": "XLM-R", "mbert": "mBERT"}.get(config["backbone"], config["backbone"])
    seeds = ", ".join(map(str, selection["seeds"]))
    lines = [
        f"# {name} duration loss-weight ablation {preprocessing_name(config)} (validation selection)",
        "",
        f"{config['gpu']}, {config['precision']} autocast, batch {config['batch_size']}, max length "
        f"{config['max_length']}, {config['epochs']} epochs, model seeds {seeds} (data seed {config['data_seed']}), "
        f"duration labels counted in {config['duration_unit']}s. Mean ± sd across seeds, each run at its best "
        "validation-F1 epoch. **Validation only; the test split was not used to select the weight.**",
        "",
        "| λ_sw | λ_dur | Val switch F1 | Val duration acc. | F1 − control | Best epochs | Guard |",
        "|---:|---:|---:|---:|---:|---|---|",
    ]
    for entry in selection["summary"]:
        f1, accuracy, delta = entry["validation_f1"], entry["validation_duration_accuracy"], entry["f1_minus_control"]
        marker = "**" if entry["duration_weight"] == selection["selected_weight"] else ""
        guard = "reference only" if entry["reference_only"] else ("pass" if entry["passes_duration_guard"] else "fail")
        lines.append(
            f"| {config['switch_weight']:g} | {marker}{entry['duration_weight']:g}{marker} | "
            f"{f1['mean']:.4f} ± {f1['sd']:.4f} | {100 * accuracy['mean']:.2f} ± {100 * accuracy['sd']:.2f}% | "
            f"{delta['mean']:+.4f} ± {delta['sd']:.4f} | {' '.join(map(str, entry['best_epochs']))} | {guard} |"
        )
    lines += [
        "",
        f"Duration guard: mean validation duration accuracy ≥ {100 * selection['duration_guard_min_accuracy']:.2f}% "
        f"(1.0 control mean minus {config['max_duration_drop_pp']:g} pp). F1 − control is the paired difference "
        "per seed.",
        "",
        f"Selected: **λ_dur = {selection['selected_weight']:g}**.",
    ]
    if selection["within_one_sd_of_selected"]:
        close = ", ".join(f"{entry['duration_weight']:g} (gap {entry['f1_gap']:.4f})"
                          for entry in selection["within_one_sd_of_selected"])
        lines.append(
            f"Not a clear winner: {close} {'is' if len(selection['within_one_sd_of_selected']) == 1 else 'are'} "
            "within one seed sd of the selected weight's mean validation F1."
        )
    else:
        lines.append("Every other eligible weight is more than one seed sd below the selected weight's mean F1.")
    if "reference_vs_selected" in selection:
        reference = selection["reference_vs_selected"]
        difference = reference["f1_reference_minus_selected"]
        lines += [
            "",
            f"Switch-only reference (λ_dur = 0, never selected): paired F1 difference vs the selected weight "
            f"{difference['mean']:+.4f} ± {difference['sd']:.4f} → **{reference['verdict']}**. "
            "Its duration head is untrained, so its duration accuracy is not meaningful.",
            "",
            f"Rule: {reference['rule']}",
        ]
    lines.append("")
    (layout.results / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[4:]), flush=True)


def write_validation_curves(layout, runs) -> None:
    fields = ["model_seed", "duration_weight", "epoch", "seconds", "train_loss", "train_switch_loss",
              "train_duration_loss", "validation_loss", "validation_switch_loss", "validation_duration_loss",
              "validation_f1", "validation_duration_accuracy", "validation_threshold", "selected_epoch"]
    with open(layout.results / "validation_curves.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (seed, weight), run in sorted(runs.items(), key=lambda item: (-item[0][1], item[0][0])):
            for entry in run["history"]["epochs"]:
                writer.writerow({
                    "model_seed": seed,
                    "duration_weight": weight,
                    "epoch": entry["epoch"],
                    "seconds": entry["seconds"],
                    "train_loss": entry["train_loss"],
                    "train_switch_loss": entry["train_switch_loss"],
                    "train_duration_loss": entry["train_duration_loss"],
                    "validation_loss": entry["validation_loss"],
                    "validation_switch_loss": entry["validation_switch_loss"],
                    "validation_duration_loss": entry["validation_duration_loss"],
                    "validation_f1": entry["validation_anticipatory_f1"],
                    "validation_duration_accuracy": entry["validation_duration_accuracy"],
                    "validation_threshold": entry["validation_threshold"],
                    "selected_epoch": entry["epoch"] == run["history"]["best_epoch"],
                })


# --- figures ---------------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": INK_MUTED, "axes.titlecolor": INK,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt


def _backbone_name(config) -> str:
    return {"xlmr": "XLM-R", "mbert": "mBERT"}.get(config["backbone"], config["backbone"])


def plot_validation_by_weight(layout, selection, rows, config) -> None:
    """Validation F1 and duration accuracy per weight, mean ± sd over seeds."""

    plt = _pyplot()
    layout.figures.mkdir(parents=True, exist_ok=True)
    summary = selection["summary"]
    multitask = [entry for entry in summary if not entry["reference_only"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    panels = (
        (axes[0], summary, "validation_f1", "Validation switch F1", 1.0, "{:.4f}"),
        (axes[1], multitask, "validation_duration_accuracy", "Validation duration accuracy (%)", 100.0, "{:.1f}%"),
    )
    for ax, entries, key, title, scale, fmt in panels:
        x = list(range(len(entries)))
        chosen = next(i for i, entry in enumerate(entries) if entry["duration_weight"] == selection["selected_weight"])
        means = [scale * entry[key]["mean"] for entry in entries]
        sds = [scale * entry[key]["sd"] for entry in entries]
        for i, entry in enumerate(entries):
            seed_values = [scale * r[key] for r in rows if float(r["duration_weight"]) == entry["duration_weight"]]
            ax.plot([i] * len(seed_values), seed_values, "o", ms=4, color=SERIES[0], alpha=0.35, zorder=2)
        trained = [i for i, entry in enumerate(entries) if not entry["reference_only"]]
        ax.errorbar([x[i] for i in trained], [means[i] for i in trained], yerr=[sds[i] for i in trained],
                    color=SERIES[0], marker="o", ms=8, capsize=4, lw=2, zorder=3)
        for i, entry in enumerate(entries):
            if entry["reference_only"]:
                ax.errorbar([x[i]], [means[i]], yerr=[sds[i]], color=SERIES[0], marker="o", ms=8, mfc="white",
                            mew=1.6, capsize=4, lw=1.2, ls="none", zorder=3)
                ax.annotate("switch-only\nreference", (x[i], means[i]), textcoords="offset points", xytext=(0, -26),
                            ha="center", va="top", color=INK_MUTED, fontsize=8)
        ax.plot(x[chosen], means[chosen], marker="o", ms=15, mfc="none", mec=INK, mew=1.4, zorder=4)
        ax.annotate(f"selected {fmt.format(means[chosen])}", (x[chosen], means[chosen]), textcoords="offset points",
                    xytext=(0, 14), ha="center", color=INK, fontsize=9)
        ax.set_xticks(x, [f"{entry['duration_weight']:g}" for entry in entries])
        ax.set_xlabel(r"duration loss weight $\lambda_{dur}$  ($\lambda_{sw}$ = 1.0)")
        ax.set_title(title)
        ax.margins(x=0.08, y=0.3)
    axes[1].axhline(100 * selection["duration_guard_min_accuracy"], color=INK_MUTED, lw=1, ls="--", zorder=1)
    axes[1].annotate(f"guard: control − {config['max_duration_drop_pp']:g} pp",
                     (0, 100 * selection["duration_guard_min_accuracy"]), textcoords="offset points",
                     xytext=(0, -4), ha="left", va="top", color=INK_MUTED, fontsize=9)
    fig.suptitle(f"{_backbone_name(config)}: mean ± sd over seeds {', '.join(map(str, selection['seeds']))} "
                 "(dots: individual seeds)", x=0.01, ha="left", fontsize=10, color=INK_MUTED)
    fig.savefig(layout.figures / "validation_by_weight.png", dpi=200)
    plt.close(fig)


def plot_validation_curves(layout, runs, weights, config) -> None:
    """Per-epoch validation curves, mean ± sd over seeds."""

    plt = _pyplot()
    layout.figures.mkdir(parents=True, exist_ok=True)
    panels = (
        ("validation_anticipatory_f1", "Switch: validation F1", 1.0),
        ("validation_switch_loss", "Switch: validation loss", 1.0),
        ("validation_duration_accuracy", "Duration: validation accuracy (%)", 100.0),
        ("validation_duration_loss", "Duration: validation loss (unweighted)", 1.0),
    )
    ordered = sorted(weights, reverse=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, constrained_layout=True)
    for ax, (key, title, scale) in zip(axes.flat, panels):
        for slot, weight in enumerate(ordered):
            if weight == 0.0 and key.startswith("validation_duration"):
                continue  # untrained duration head
            seeds = sorted(s for (s, w) in runs if w == weight)
            histories = [runs[(s, weight)]["history"]["epochs"] for s in seeds]
            epochs = [entry["epoch"] for entry in histories[0]]
            per_epoch = [[scale * h[i][key] for h in histories] for i in range(len(epochs))]
            means = [statistics.fmean(v) for v in per_epoch]
            sds = [statistics.stdev(v) if len(v) > 1 else 0.0 for v in per_epoch]
            color = SERIES[slot % len(SERIES)]
            label = rf"$\lambda_{{dur}}$ = {weight:g}" + (" (switch-only reference)" if weight == 0.0 else "")
            ax.plot(epochs, means, color=color, marker="o", ms=4, ls="--" if weight == 0.0 else "-", label=label)
            ax.fill_between(epochs, [m - s for m, s in zip(means, sds)], [m + s for m, s in zip(means, sds)],
                            color=color, alpha=0.12, lw=0)
        ax.set_title(title)
    all_epochs = sorted({entry["epoch"] for run in runs.values() for entry in run["history"]["epochs"]})
    for ax in axes[1]:
        ax.set_xlabel("epoch")
        ax.set_xticks(all_epochs)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    fig.suptitle(f"{_backbone_name(config)}: mean across seeds, band = ± 1 sd"
                 + ("; the λ_dur = 0 reference is omitted from the duration panels" if 0.0 in weights else ""),
                 x=0.01, ha="left", fontsize=10, color=INK_MUTED)
    fig.savefig(layout.figures / "validation_curves.png", dpi=200)
    plt.close(fig)


def plot_test_pairs(layout, by_pair, config, weights_tested) -> None:
    plt = _pyplot()
    layout.figures.mkdir(parents=True, exist_ok=True)
    selected = weights_tested[0]
    pairs = sorted(by_pair[selected], key=lambda pair: by_pair[selected][pair]["anticipatory_f1"]["mean"])
    fig, ax = plt.subplots(figsize=(8.5, 6.4), constrained_layout=True)
    height = 0.8 / len(weights_tested)
    roles = {1.0: (SERIES[1], "equal-weight control"), 0.0: (SERIES[2], "switch-only reference")}
    roles[selected] = (SERIES[0], "selected")
    for slot, weight in enumerate(weights_tested):
        color, role = roles[weight]
        offsets = [i + (slot - (len(weights_tested) - 1) / 2) * height for i in range(len(pairs))]
        means = [by_pair[weight][pair]["anticipatory_f1"]["mean"] for pair in pairs]
        sds = [by_pair[weight][pair]["anticipatory_f1"]["sd"] for pair in pairs]
        label = f"λ_dur = {weight:g} ({role})"
        ax.barh(offsets, means, height=height * 0.9, xerr=sds, color=color, label=label, zorder=3,
                error_kw={"ecolor": INK_MUTED, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(range(len(pairs)), pairs)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test anticipatory F1 (mean ± sd over seeds)")
    ax.set_title(f"{_backbone_name(config)}: test F1 by language pair")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(weights_tested), fontsize=9)
    fig.savefig(layout.figures / "test_f1_by_pair.png", dpi=200)
    plt.close(fig)


def plot_confusion(layout, confusion, config, weight) -> None:
    plt = _pyplot()
    layout.figures.mkdir(parents=True, exist_ok=True)
    matrix = confusion["matrix"]
    totals = [sum(row) or 1 for row in matrix]
    shares = [[value / totals[i] for value in row] for i, row in enumerate(matrix)]
    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{100 * shares[i][j]:.1f}%\n({value})", ha="center", va="center", fontsize=9,
                    color="white" if shares[i][j] > 0.55 else INK)
    names = [f"{name}\n({span})" for name, span in zip(DURATION_CLASSES, ("1–2", "3–6", "7+"))]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("predicted duration class (words)")
    ax.set_ylabel("true duration class")
    ax.grid(False)
    ax.set_title(f"{_backbone_name(config)}, λ_dur = {weight:g}: test duration\n(row-normalised, summed over seeds)")
    fig.savefig(layout.figures / f"test_duration_confusion_{label_for(weight)}.png", dpi=200)
    plt.close(fig)


# --- stage 3: test ---------------------------------------------------------------------------------


def prediction_index(records: Sequence[Mapping[str, Any]], max_length: int):
    """Keys for the predictions of ``collect_predictions``, in the same order."""

    switch_index, duration_index = [], []
    for record in records:
        end = min(len(record["input_ids"]), max_length)
        for position in range(end):
            key = (record["language_pair"], record["row_id"], record["utterance_index"], position,
                   record["word_ids"][position])
            if record["switch_labels"][position] != IGNORE_INDEX:
                switch_index.append(key)
            if record["duration_labels"][position] >= 0:
                duration_index.append(key)
    return switch_index, duration_index


def write_prediction_dump(path: Path, predictions, threshold, switch_index, duration_index) -> None:
    probabilities = predictions["switch_probabilities"].tolist()
    targets = predictions["switch_targets"].tolist()
    if len(probabilities) != len(switch_index) or len(predictions["duration_targets"]) != len(duration_index):
        raise RuntimeError("prediction order does not match the records; refusing to write a misaligned dump")
    duration = {
        key: (int(target), int(guess))
        for key, target, guess in zip(duration_index, predictions["duration_targets"].tolist(),
                                      predictions["duration_predictions"].tolist())
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["language_pair", "row_id", "utterance_index", "position", "word_id", "switch_probability",
                         "switch_target", "switch_prediction", "duration_target", "duration_prediction"])
        for key, probability, target in zip(switch_index, probabilities, targets):
            duration_target, duration_guess = duration.get(key, ("", ""))
            writer.writerow([*key, f"{probability:.5f}", int(target), int(probability >= threshold),
                             duration_target, duration_guess])


def aggregate_runs(results: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    """Mean ± sd over seeds of the overall and per-pair metrics."""

    seeds = sorted(results)
    keys = ("anticipatory_f1", "precision", "recall", "duration_accuracy", "switch_rate")
    overall = {key: mean_sd([results[s]["overall"][key] for s in seeds]) for key in keys}
    overall["universality_std"] = mean_sd([results[s]["universality_std"] for s in seeds])
    overall["duration_balanced_accuracy"] = mean_sd(
        [results[s]["duration_confusion"]["balanced_accuracy"] for s in seeds]
    )
    pairs = sorted(results[seeds[0]]["by_language_pair"])
    by_pair = {
        pair: {key: mean_sd([results[s]["by_language_pair"][pair][key] for s in seeds])
               for key in ("anticipatory_f1", "precision", "recall", "duration_accuracy")}
        for pair in pairs
    }
    for pair in pairs:
        by_pair[pair]["positive_support"] = results[seeds[0]]["by_language_pair"][pair]["positive_support"]
    summed = [[sum(results[s]["duration_confusion"]["matrix"][i][j] for s in seeds) for j in range(3)] for i in range(3)]
    return {"seeds": seeds, "overall": overall, "by_language_pair": by_pair, "duration_confusion_summed": confusion_summary(summed)}


def run_test(args: argparse.Namespace, layout: Layout) -> None:
    test_path = layout.results / "selected_test.json"
    if test_path.exists():
        raise SystemExit(f"{test_path} already exists. The test split is scored once; refusing to run again.")
    selection_path = layout.results / "selection.json"
    if not selection_path.exists():
        raise SystemExit(f"No selection in {layout.results}; run the sweep (or --stage select) first.")
    selection = read_json(selection_path)
    config = selection["metadata"]
    data_dir = Path(args.data_dir)
    check_data(data_dir, args, ("train", "validation", "test"))
    device = resolve_device(args)
    if config["precision"] != args.precision:
        raise SystemExit(f"The sweep used {config['precision']}; this session uses {args.precision}.")
    if preprocessing_name(config) != args.preprocessing:
        raise SystemExit(f"The sweep used preprocessing {preprocessing_name(config)}; this session uses {args.preprocessing}.")
    for name, old_hash in config["source_sha256"].items():
        if sha256(REPO_ROOT / name) != old_hash:
            raise SystemExit(f"Source code changed since the sweep: {name}")
    for split, old_hash in config["dataset_sha256"].items():
        if sha256(data_dir / f"{split}.parquet") != old_hash:
            raise SystemExit(f"{split}.parquet changed since the sweep")

    selected_weight = float(selection["selected_weight"])
    grid = {float(entry["duration_weight"]) for entry in selection["summary"]}
    if args.test_reference and 0.0 not in grid:
        raise SystemExit("--test-reference needs a lambda_dur = 0 run in the grid; none was swept.")
    weights_tested = [selected_weight]
    if args.test_control and selected_weight != 1.0:
        weights_tested.append(1.0)
    if args.test_reference:
        weights_tested.append(0.0)
    seeds = selection["seeds"]
    test_plan = {
        "weights": weights_tested,
        "seeds": seeds,
        "includes_control": 1.0 in weights_tested and selected_weight != 1.0,
        "includes_switch_only_reference": 0.0 in weights_tested,
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "decided_before_any_test_result": True,
        "note": "Plan fixed on the command line before the single test evaluation; selection used validation only. "
                "The lambda_dur = 0 reference is evaluated for comparison only and is never the final model.",
    }
    log(f"Test plan: weights {weights_tested} x seeds {seeds}")
    for weight in weights_tested:
        for seed in seeds:
            if not layout.checkpoint(seed, weight).exists():
                raise SystemExit(f"Missing checkpoint {layout.checkpoint(seed, weight)}")

    tokenizer = load_fast_tokenizer(config["model"])
    test_records = build_records(config, "test", tokenizer, data_dir)
    test_loader = build_loader(test_records, tokenizer, config, shuffle=False, lid_vocab=config["lid_vocab"])
    switch_index, duration_index = prediction_index(test_records, config["max_length"])
    log(f"{len(test_records)} test records, {len(switch_index)} switch targets, {len(duration_index)} duration targets")

    per_weight = {}
    for weight in weights_tested:
        results = {}
        for seed in seeds:
            run = read_json(layout.run_json(seed, weight))
            threshold = run["candidate"]["threshold"]
            model = make_model(config, weight)
            model.load_state_dict(torch.load(layout.checkpoint(seed, weight), map_location="cpu", weights_only=True))
            model.to(device)
            predictions = project_train.collect_predictions(model, test_loader, device)
            result = project_train.summarize(predictions, threshold)
            result["duration_confusion"] = duration_confusion(predictions)
            result["model_seed"] = seed
            result["best_epoch"] = run["candidate"]["best_epoch"]
            results[seed] = result
            write_prediction_dump(
                layout.results / "test_predictions" / f"seed_{seed}_{label_for(weight)}.csv.gz",
                predictions, threshold, switch_index, duration_index,
            )
            overall = result["overall"]
            log(f"TEST λ_dur {weight:g} seed {seed}: F1 {overall['anticipatory_f1']:.4f} | duration acc "
                f"{overall['duration_accuracy']:.2%} | σ {result['universality_std']:.4f}")
            del model
            torch.cuda.empty_cache()
        per_weight[weight] = {"runs": {str(seed): results[seed] for seed in seeds}, **aggregate_runs(results)}

    output = {
        "backbone": config["backbone"],
        "selected_weight": selected_weight,
        "test_plan": test_plan,
        "per_weight": {f"{weight:g}": values for weight, values in per_weight.items()},
        "selection": {key: selection[key] for key in ("selected_weight", "within_one_sd_of_selected", "clear_winner")},
        "experiment_config": {key: value for key, value in config.items() if key != "lid_vocab"},
        "test_sha256": sha256(data_dir / "test.parquet"),
        "test_record_count": len(test_records),
        "test_gpu": torch.cuda.get_device_name(0),
        "test_selection_policy": "One test evaluation per plan entry after weight selection on validation only.",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    def paired(first, second, keys):
        first_runs, second_runs = per_weight[first]["runs"], per_weight[second]["runs"]
        differences_ = {
            key: mean_sd([first_runs[str(s)]["overall"][key] - second_runs[str(s)]["overall"][key] for s in seeds])
            for key in keys
        }
        differences_["universality_std"] = mean_sd(
            [first_runs[str(s)]["universality_std"] - second_runs[str(s)]["universality_std"] for s in seeds]
        )
        return differences_

    if test_plan["includes_control"]:
        output["paired_difference_vs_control"] = paired(selected_weight, 1.0, ("anticipatory_f1", "duration_accuracy"))
    if test_plan["includes_switch_only_reference"]:
        difference = paired(0.0, selected_weight, ("anticipatory_f1",))
        output["switch_only_reference_vs_selected"] = {
            "difference_reference_minus_selected": difference,
            "verdict": reference_verdict(difference["anticipatory_f1"]),
            "rule": REFERENCE_RULE,
            "note": "Duration accuracy of the reference is not meaningful (untrained duration head).",
        }
    if duration_only(config):
        output["note"] = ("Duration-only reference (lambda_sw = 0): the switch head is untrained, so only the duration "
                          "metrics (accuracy, balanced accuracy, confusion) are meaningful; switch F1 is not.")
        output["test_selection_policy"] = "One test evaluation of the single duration-only configuration."
    write_json(test_path, output)
    write_test_tables(layout, per_weight, weights_tested)
    if not duration_only(config):
        plot_test_pairs(layout, {w: per_weight[w]["by_language_pair"] for w in weights_tested}, config, weights_tested)
    for weight in weights_tested:
        if weight != 0.0:  # untrained duration head
            plot_confusion(layout, per_weight[weight]["duration_confusion_summed"], config, weight)
    if "switch_only_reference_vs_selected" in output:
        reference = output["switch_only_reference_vs_selected"]
        f1 = reference["difference_reference_minus_selected"]["anticipatory_f1"]
        log(f"TEST switch-only reference minus selected: F1 {f1['mean']:+.4f} ± {f1['sd']:.4f} -> {reference['verdict']}")
    for weight in weights_tested:
        overall = per_weight[weight]["overall"]
        log(f"TEST λ_dur {weight:g} (mean ± sd over {len(seeds)} seeds): "
            f"F1 {overall['anticipatory_f1']['mean']:.4f} ± {overall['anticipatory_f1']['sd']:.4f} | "
            f"duration acc {overall['duration_accuracy']['mean']:.4f} ± {overall['duration_accuracy']['sd']:.4f} | "
            f"σ {overall['universality_std']['mean']:.4f} ± {overall['universality_std']['sd']:.4f}")
    log(f"Saved {test_path}")


def run_figures(layout: Layout) -> None:
    """Redraw all figures from the saved JSON files."""

    selection = read_json(layout.results / "selection.json")
    config = selection["metadata"]
    weights = [float(entry["duration_weight"]) for entry in selection["summary"]]
    runs = {(seed, weight): read_json(layout.run_json(seed, weight)) for seed in selection["seeds"] for weight in weights}
    if not duration_only(config):
        plot_validation_by_weight(layout, selection, selection["candidates"], config)
        plot_validation_curves(layout, runs, weights, config)
    test_path = layout.results / "selected_test.json"
    if test_path.exists():
        test = read_json(test_path)
        weights_tested = [float(weight) for weight in test["test_plan"]["weights"]]
        per_weight = {float(key): value for key, value in test["per_weight"].items()}
        if not duration_only(config):
            plot_test_pairs(layout, {w: per_weight[w]["by_language_pair"] for w in weights_tested}, config, weights_tested)
        for weight in weights_tested:
            if weight != 0.0:
                plot_confusion(layout, per_weight[weight]["duration_confusion_summed"], config, weight)
    log(f"Redrew figures in {layout.figures}")


def write_test_tables(layout, per_weight, weights_tested) -> None:
    with open(layout.results / "selected_test_by_pair.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["duration_weight", "language_pair", "test_f1_mean", "test_f1_sd", "precision_mean",
                         "recall_mean", "duration_accuracy_mean", "duration_accuracy_sd", "switch_positions"])
        for weight in weights_tested:
            for pair, metrics in sorted(per_weight[weight]["by_language_pair"].items(),
                                        key=lambda item: item[1]["anticipatory_f1"]["mean"]):
                writer.writerow([weight, pair, metrics["anticipatory_f1"]["mean"], metrics["anticipatory_f1"]["sd"],
                                 metrics["precision"]["mean"], metrics["recall"]["mean"],
                                 metrics["duration_accuracy"]["mean"], metrics["duration_accuracy"]["sd"],
                                 metrics["positive_support"]])


# --- CLI -------------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("sweep", "select", "test", "figures"), required=True,
                        help="figures: redraw every figure from the saved JSON files (no training or scoring)")
    parser.add_argument("--backbone", choices=sorted(project_train.BACKBONES), required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=None, help=f"default {list(DEFAULT_WEIGHTS)}")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help=f"model seeds, default {list(DEFAULT_SEEDS)}")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--max-duration-drop-pp", type=float, default=1.0)
    parser.add_argument("--test-control", action="store_true", help="also test the 1.0 control (decide before testing)")
    parser.add_argument("--test-reference", action="store_true",
                        help="also test the lambda_dur = 0 switch-only reference (comparison only, never selected)")
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end check in *_smoke folders")
    parser.add_argument("--preprocessing", choices=sorted(PREPROCESSING), default=DEFAULT_PREPROCESSING,
                        help="labelling preset (see Preprocessing in src/switchlingua_labels.py)")
    parser.add_argument("--switch-weight", type=float, choices=(0.0, 1.0), default=1.0,
                        help="0 trains the duration-only reference into *_duration_only folders")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--results-root", default=None, help="default results/loss_weight_ablation_<preprocessing>")
    parser.add_argument("--checkpoint-root", default=None, help="default checkpoints/loss_weight_ablation_<preprocessing>")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--log-file", default=None,
                        help="default logs/loss_weight_ablation_<preprocessing>[_smoke]_<backbone>.log")
    parser.add_argument("--allow-other-data", action="store_true", help="skip the expected-hash check on the data")
    args = parser.parse_args(argv)
    run_name = f"loss_weight_ablation_{args.preprocessing}" + ("_duration_only" if args.switch_weight == 0 else "")
    args.results_root = args.results_root or str(REPO_ROOT / "results" / run_name)
    args.checkpoint_root = args.checkpoint_root or str(REPO_ROOT / "checkpoints" / run_name)

    if args.switch_weight == 0:
        weights = args.weights or [1.0]
        if weights != [1.0]:
            raise SystemExit("The duration-only reference uses lambda_dur = 1.0 only.")
        if args.test_control or args.test_reference:
            raise SystemExit("--test-control/--test-reference do not apply to the duration-only reference.")
    else:
        weights = args.weights or list(SMOKE_WEIGHTS if args.smoke else DEFAULT_WEIGHTS)
    seeds = args.seeds or list(SMOKE_SEEDS if args.smoke else DEFAULT_SEEDS)
    if 1.0 not in weights:
        raise SystemExit("Include 1.0: it is the equal-weight control the duration guard is measured against.")
    if len(set(weights)) != len(weights) or min(weights) < 0:
        raise SystemExit("Weights must be unique and non-negative (0 = single-task reference).")
    if len(set(seeds)) != len(seeds):
        raise SystemExit("Seeds must be unique.")

    suffix = "_smoke" if args.smoke else ""
    log_file = Path(args.log_file or REPO_ROOT / "logs" / f"{run_name}{suffix}_{args.backbone}.log")
    sys.stdout = Tee(sys.stdout, log_file)
    layout = Layout(args)
    log(f"stage {args.stage} | backbone {args.backbone} | precision {args.precision} | results {layout.results} "
        f"| log {log_file}")
    if args.stage == "sweep":
        run_sweep(args, layout, weights, seeds)
    elif args.stage == "select":
        run_select(args, layout, weights, seeds)
    elif args.stage == "figures":
        run_figures(layout)
    else:
        run_test(args, layout)


if __name__ == "__main__":
    main()
