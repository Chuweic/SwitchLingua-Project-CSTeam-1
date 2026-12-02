"""Switch-type and location rules of examples/qualitative_analysis.py."""

import importlib.util
from pathlib import Path

from src.switchlingua_labels import NEUTRAL_LID as N

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "qualitative_analysis.py"
spec = importlib.util.spec_from_file_location("qualitative_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def context(words, lids, pair="Chinese-English", split_first=False):
    """One sub-word per word; optionally the first word is split in two."""
    word_ids = [None] + ([0] if split_first else []) + list(range(len(words))) + [None]
    record = {"words": words, "word_language_ids": lids, "word_ids": word_ids, "language_pair": pair}
    return analysis.RecordContext(record)


def test_tag_switch_is_short_and_set_off_by_punctuation():
    ctx = context(["我", "很", "开心", ",", "you", "know", "?"], ["zh", "zh", "zh", N, "en", "en", N])
    info = ctx.boundary(4)  # decision at the comma, before "you"
    assert info["location"] == "comma / other punctuation"
    assert info["switch_type"] == "tag" and info["burst_words"] == 2


def test_switch_after_a_sentence_end_is_inter_sentential():
    ctx = context(["春天", "来", "了", "。", "I", "can", "feel", "it", "."], ["zh", "zh", "zh", N, "en", "en", "en", "en", N])
    info = ctx.boundary(4)
    assert info["location"] == "sentence boundary" and info["switch_type"] == "inter-sentential"


def test_switch_inside_a_sentence_is_intra_sentential():
    ctx = context(["我", "好", "期待", "这个", "showcase", ",", "it's", "going"], ["zh"] * 4 + ["en", N, "en", "en"])
    info = ctx.boundary(4)  # decision at 这个, before showcase
    assert info["location"] == "inside a sentence" and info["switch_type"] == "intra-sentential"
    assert not info["suspect"]


def test_one_word_island_is_suspect_only_in_same_script_pairs():
    words, lids = ["It", "felt", "like", "a", "David", "."], ["en", "en", "en", "fr", "en", N]
    assert context(words, lids, pair="French-English").boundary(3)["suspect"]
    assert not context(words, lids, pair="Russian-English").boundary(3)["suspect"]


def test_macro_average_counts_each_switch_type_equally():
    by_type = {
        "inter-sentential": {"recall": 1.0, "duration_accuracy": 0.8},
        "intra-sentential": {"recall": 0.5, "duration_accuracy": 0.6},
        "tag": {"recall": None, "duration_accuracy": None},
    }
    macro = analysis.macro_average(by_type)
    assert macro["inter_vs_intra"] == {"recall": 0.75, "duration_accuracy": 0.7}
    assert macro["all_types"] == {"recall": None, "duration_accuracy": None}


def test_position_inside_a_split_word_has_no_switch_location():
    ctx = context(["showcase", "很", "好"], ["en", "zh", "zh"], split_first=True)
    assert ctx.boundary(1)["location"] == "inside a word"  # first piece of "showcase"
    assert ctx.boundary(2)["switch_type"] == "intra-sentential"
    assert ctx.context(2) == "showcase ‖ 很 好"
