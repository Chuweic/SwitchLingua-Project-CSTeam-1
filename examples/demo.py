"""Live demo: from a bilingual prefix, predict whether the next word switches language and how long the
new burst will be. Uses the selected multitask checkpoint and its validation-tuned threshold.

    PYTHONPATH=. python examples/demo.py --text "我今天好开心，因为我的"
    PYTHONPATH=. python examples/demo.py --stream --language Chinese --text "我好期待这个showcase, it's going to be amazing."
    PYTHONPATH=. python examples/demo.py   # interactive
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.multitask_model import CausalMultitaskModel
from src.switchlingua_labels import get_preprocessing, load_fast_tokenizer, segment_text

REPO_ROOT = Path(__file__).resolve().parents[1]
DURATION_CLASSES = ("short (1-2 words)", "medium (3-6)", "long (7+)")


def load_runner():
    spec = importlib.util.spec_from_file_location("loss_weight_ablation", REPO_ROOT / "examples" / "loss_weight_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Predictor:
    def __init__(self, backbone: str, preprocessing: str, seed: int, weight: Optional[float], device: str):
        runner = load_runner()
        results = REPO_ROOT / "results" / f"loss_weight_ablation_{preprocessing}" / backbone
        selection = runner.read_json(results / "selection.json")
        weight = float(selection["selected_weight"]) if weight is None else float(weight)
        if weight == 0:
            raise SystemExit("lambda_dur = 0 is the switch-only reference (untrained duration head); it is not used for the demo.")
        run = runner.read_json(results / f"seed_{seed}" / f"{runner.label_for(weight)}.json")
        config = selection["metadata"]
        checkpoint = REPO_ROOT / "checkpoints" / f"loss_weight_ablation_{preprocessing}" / backbone / f"seed_{seed}" / f"{runner.label_for(weight)}.pt"
        if not checkpoint.exists():
            raise SystemExit(f"Missing checkpoint {checkpoint} (checkpoints are not in git; copy it from the training machine).")

        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        self.preprocessing = get_preprocessing(runner.preprocessing_name(config))
        self.tokenizer = load_fast_tokenizer(config["model"])
        self.model = CausalMultitaskModel(model_name=config["model"], duration_weight=weight, dropout=config["dropout"])
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        self.threshold = float(run["candidate"]["threshold"])
        self.description = (f"{config['model']} | {preprocessing} | λ_dur = {weight:g} (selected on validation) | seed {seed} | "
                            f"threshold {self.threshold:.2f} | {self.device}")

    def encode(self, prefix: str, language: Optional[str]) -> Dict[str, torch.Tensor]:
        if self.preprocessing.model_input == "raw_text":
            encoding = self.tokenizer(prefix, return_tensors="pt")
        else:  # models trained on pre-split words
            words = [w for w, _, _ in segment_text(prefix, language, preprocessing=self.preprocessing)]
            encoding = self.tokenizer(words, is_split_into_words=True, return_tensors="pt")
        return {"input_ids": encoding["input_ids"].to(self.device), "attention_mask": encoding["attention_mask"].to(self.device)}

    @torch.no_grad()
    def predict(self, prefix: str, language: Optional[str] = None) -> Dict[str, Any]:
        batch = self.encode(prefix, language)
        outputs = self.model(**batch)
        last = int(batch["attention_mask"][0].sum()) - 2  # last real token, before the end-of-sequence token
        switch = float(torch.softmax(outputs["switch_logits"][0, last].float(), dim=-1)[1])
        duration = torch.softmax(outputs["duration_logits"][0, last].float(), dim=-1).tolist()
        return {"prefix": prefix, "switch_probability": switch, "switch": switch >= self.threshold,
                "duration_probabilities": duration, "duration": DURATION_CLASSES[max(range(3), key=duration.__getitem__)]}


def bar(probability: float, width: int = 20) -> str:
    filled = round(probability * width)
    return "█" * filled + "·" * (width - filled)


def show(result: Dict[str, Any], threshold: float) -> None:
    verdict = "SWITCH expected" if result["switch"] else "no switch expected"
    print(f"  Next-token switch probability = {result['switch_probability']:.2f} {bar(result['switch_probability'])}  "
          f"→ {verdict} (threshold {threshold:.2f})")
    print("  Anticipated duration of the new-language burst (if it switches):")
    for name, probability in zip(DURATION_CLASSES, result["duration_probabilities"]):
        marker = "  ←" if name == result["duration"] else ""
        print(f"    {name:18s} {probability:.2f} {bar(probability)}{marker}")


def display_width(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def fit(text: str, width: int) -> str:
    """Tail of ``text`` padded to ``width`` terminal columns (CJK characters take two)."""

    tail = text
    while display_width(tail) > width - (2 if tail is not text else 0):
        tail = tail[1:]
    shown = ("… " if tail is not text else "") + tail
    return shown + " " * (width - display_width(shown))


def stream(predictor: Predictor, text: str, language: Optional[str]) -> None:
    """Replay ``text`` token by token, tokenizing each prefix on its own; punctuation is a decision point."""

    print(f"{fit('', 48)} {'Next-token':>12s}  {'':9s}  Anticipated")
    print(f"{fit('prefix', 48)} {'switch prob.':>12s}  decision   duration")
    for _, _, end in segment_text(text, language, preprocessing=predictor.preprocessing):
        result = predictor.predict(text[:end], language)
        print(f"{fit(text[:end], 48)} {result['switch_probability']:12.2f}  "
              f"{'SWITCH' if result['switch'] else '–':9s}  {result['duration'] if result['switch'] else ''}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=("xlmr", "mbert"), default="xlmr")
    parser.add_argument("--preprocessing", default="v3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight", type=float, default=None, help="default: the weight selected on validation")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--language", default=None,
                        help="non-English language of the pair (e.g. Chinese, Japanese); only sets --stream word boundaries")
    parser.add_argument("--text", default=None, help="a prefix; without it the demo asks for prefixes interactively")
    parser.add_argument("--stream", action="store_true", help="replay --text word by word")
    args = parser.parse_args(argv)

    predictor = Predictor(args.backbone, args.preprocessing, args.seed, args.weight, args.device)
    print(predictor.description)
    if args.text and args.stream:
        stream(predictor, args.text, args.language)
    elif args.text:
        print(f"\nPrefix: {args.text}")
        show(predictor.predict(args.text, args.language), predictor.threshold)
    else:
        print("Type a bilingual prefix (empty line to quit).")
        for line in sys.stdin:
            prefix = line.rstrip("\n")
            if not prefix.strip():
                break
            show(predictor.predict(prefix, args.language), predictor.threshold)


if __name__ == "__main__":
    main()
