"""Language-specific word segmentation, raw-text model input and row filters."""

import re

import pytest

from src import switchlingua_labels as labels

IGNORE = labels.IGNORE_INDEX
NO_SWITCH = labels.NON_SWITCH_DURATION
NEUTRAL = labels.NEUTRAL_LID


class FakeOffsetTokenizer:
    """Fast-tokenizer stand-in with offsets: Han runs become two-character pieces, after a lone marker if spaced."""

    def __call__(self, text, *, return_offsets_mapping, return_attention_mask, padding=False,
                 max_length=None, truncation=False):
        assert return_offsets_mapping is True and return_attention_mask is True
        offsets = [(0, 0)]
        for match in re.finditer(r"[一-鿿]+|[A-Za-z']+|[^\sA-Za-z'一-鿿]", text):
            start, end = match.span()
            if re.match(r"[一-鿿]", match.group()):
                if start > 0 and text[start - 1].isspace():
                    offsets.append((start, start + 1))
                offsets.extend((i, min(i + 2, end)) for i in range(start, end, 2))
            else:
                offsets.append((start, end))
        offsets.append((0, 0))
        ids = list(range(100, 100 + len(offsets)))
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": offsets}


def encode_raw(text, first="Chinese", second="English"):
    segments, lids = labels.PairRestrictedWordLID("v3").annotate_spans(text, first, second)
    words = [word for word, _, _ in segments]
    _, lids = labels.apply_punctuation_policy(words, lids, mode="neutral")
    return labels.encode_text_and_label(FakeOffsetTokenizer(), text, [(s, e) for _, s, e in segments], lids)


def test_presets_differ_only_in_the_documented_fixes():
    v2, v3 = labels.get_preprocessing("v2"), labels.get_preprocessing("v3")
    assert labels.get_preprocessing(None) is v3
    assert (v2.japanese_segmenter, v3.japanese_segmenter) == ("character", "unidic")
    assert (v2.model_input, v3.model_input) == ("pre_split_words", "raw_text")
    assert not v2.hindi_devanagari_rows_only and v3.hindi_devanagari_rows_only
    with pytest.raises(ValueError, match="unknown preprocessing"):
        labels.get_preprocessing("v9")


def test_segmenter_versions_name_the_packages_each_preset_uses():
    assert "fugashi" in labels.segmenter_versions("v3")
    assert "pyvi" in labels.segmenter_versions("v3")
    assert "fugashi" not in labels.segmenter_versions("v2")


def test_japanese_is_split_into_words():
    text = "今日は本当にtiredだったけど"
    assert labels.tokenize_mixed_text(text, "Japanese", preprocessing="v3") == [
        "今日", "は", "本当", "に", "tired", "だっ", "た", "けど",
    ]
    assert labels.tokenize_mixed_text(text, "Japanese", preprocessing="v2")[:6] == ["今", "日", "は", "本", "当", "に"]


def test_cantonese_words_stay_together():
    text = "佢哋想用呢個技術"
    assert labels.tokenize_mixed_text(text, "Cantonese", preprocessing="v3") == ["佢哋", "想", "用", "呢", "個", "技術"]
    assert labels.tokenize_mixed_text(text, "Cantonese", preprocessing="v2")[:2] == ["佢", "哋"]


def test_korean_keeps_attached_particles_and_counters_with_their_word():
    text = "streets가 완전히 2024년, AI를"
    assert labels.tokenize_mixed_text(text, "Korean", preprocessing="v3") == ["streets가", "완전히", "2024년", ",", "AI를"]
    assert labels.tokenize_mixed_text(text, "Korean", preprocessing="v2")[:2] == ["streets", "가"]
    words, lids = labels.PairRestrictedWordLID("v3").annotate(text, "Korean", "English")
    assert dict(zip(words, lids))["streets가"] == "en"
    assert dict(zip(words, lids))["2024년"] == "ko"
    assert dict(zip(words, lids))["AI를"] == "en"


def test_vietnamese_joins_syllables_into_words_but_not_english_phrases():
    text = "Tôi tham gia trận đấu với Cody Rhodes, chia sẻ cảm nghĩ. The article said."
    words, lids = labels.PairRestrictedWordLID("v3").annotate(text, "Vietnamese", "English")
    for word in ("tham gia", "trận đấu", "chia sẻ", "cảm nghĩ"):
        assert lids[words.index(word)] == "vi"
    assert "Cody Rhodes" not in words and "The article" not in words
    assert {"Cody", "Rhodes", "The", "article"} <= set(words)
    v2_words, _ = labels.PairRestrictedWordLID("v2").annotate(text, "Vietnamese", "English")
    assert "tham" in v2_words and "gia" in v2_words


def test_segment_spans_point_into_the_original_text():
    for text, language in (
        ("我好期待这个showcase, it's going to be amazing.", "Chinese"),
        ("今日は本当にtiredだったけど、楽しかった。", "Japanese"),
        ("streets가 완전히 하얗게, really.", "Korean"),
        ("l'homme aujourd'hui, ok!", "French"),
    ):
        for word, start, end in labels.segment_text(text, language, preprocessing="v3"):
            assert text[start:end] == word


def test_raw_text_input_labels_through_words():
    record = encode_raw("我好期待这个showcase, it's going to be amazing.")
    # pieces: [CLS] 我好 期待 这个 showcase , it's going to be amazing . [SEP]
    assert record["subword_language_ids"] == [
        None, "zh", "zh", "zh", "en", NEUTRAL, "en", "en", "en", "en", "en", NEUTRAL, None,
    ]
    assert record["word_ids"][1] == 0  # 我好 covers 我 and 好
    assert record["switch_labels"] == [IGNORE, 0, 0, 1, IGNORE, 0, 0, 0, 0, 0, IGNORE, IGNORE, IGNORE]
    # 6 words -> medium
    assert record["duration_labels"][3] == 1
    assert record["subwords_spanning_languages"] == 0


def test_lone_word_start_marker_belongs_to_the_next_word():
    record = encode_raw("I love 春天 so much.")
    # pieces: [CLS] I love ▁(over 春) 春天 so much . [SEP]
    assert record["subword_language_ids"][3:5] == ["zh", "zh"]
    assert record["switch_labels"][2] == 1 and record["duration_labels"][2] == 0  # 春天: 1 word
    assert record["switch_labels"][3] == 0
    assert record["switch_labels"][4] == 1 and record["duration_labels"][4] == 0  # so much: 2 words


def test_raw_text_and_pre_split_input_give_the_same_switch_events():
    text = "我好期待这个showcase, it's going to be amazing."
    segments, lids = labels.PairRestrictedWordLID("v3").annotate_spans(text, "Chinese", "English")
    words = [word for word, _, _ in segments]
    _, lids = labels.apply_punctuation_policy(words, lids, mode="neutral")
    raw = labels.encode_text_and_label(FakeOffsetTokenizer(), text, [(s, e) for _, s, e in segments], lids)

    class OnePiecePerWord:
        def __call__(self, words, **kwargs):
            class Encoding(dict):
                def word_ids(self):
                    return [None, *range(len(words)), None]
            return Encoding(input_ids=list(range(len(words) + 2)), attention_mask=[1] * (len(words) + 2))

    split = labels.encode_and_label(OnePiecePerWord(), words, lids)
    events = lambda record: [d for s, d in zip(record["switch_labels"], record["duration_labels"]) if s == 1]
    assert events(raw) == events(split) == [1]


def test_real_xlmr_reads_unspaced_chinese_without_extra_markers():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)
    except OSError:
        pytest.skip("xlm-roberta-base tokenizer is not cached locally")
    text = "春天终于来了，北京的气温变得很舒服。 I can feel it."
    segments, lids = labels.PairRestrictedWordLID("v3").annotate_spans(text, "Chinese", "English")
    _, lids = labels.apply_punctuation_policy([w for w, _, _ in segments], lids, mode="neutral")
    record = labels.encode_text_and_label(tokenizer, text, [(s, e) for _, s, e in segments], lids)
    tokens = tokenizer.convert_ids_to_tokens(record["input_ids"])
    assert tokens.count("▁") == 1  # no markers between Chinese words
    assert record["switch_labels"].count(1) == 1
    position = record["switch_labels"].index(1)
    assert tokens[position] == "。"
    assert record["duration_labels"][position] == 1  # 4 words -> medium


def write_split(path, rows):
    pandas = pytest.importorskip("pandas")
    pandas.DataFrame(rows).to_parquet(path)
    return str(path)


def row(row_id, pair, utterances):
    first, second = pair.split("-")
    return {"row_id": row_id, "first_language": first, "second_language": second,
            "utterances": utterances, "language_pair": pair}


def test_romanized_hindi_rows_are_dropped(tmp_path):
    path = write_split(tmp_path / "split.parquet", [
        row(1, "Hindi-English", ["मैं ठीक हूँ, thanks!", "I am fine."]),
        row(2, "Hindi-English", ["Main theek hoon, thanks!"]),
        row(3, "Spanish-English", ["Hola amigo, how are you?"]),
    ])
    pairs = ("Hindi-English", "Spanish-English")
    v3 = labels.sampled_utterance_texts(path, language_pairs=pairs, preprocessing="v3")
    v2 = labels.sampled_utterance_texts(path, language_pairs=pairs, preprocessing="v2")
    assert "Main theek hoon, thanks!" in v2 and "Main theek hoon, thanks!" not in v3
    assert {"मैं ठीक हूँ, thanks!", "I am fine.", "Hola amigo, how are you?"} <= v3


def test_validation_and_test_drop_utterances_seen_in_earlier_splits(tmp_path):
    pair = ("Spanish-English",)
    paths = {
        "train": write_split(tmp_path / "train.parquet", [row(1, "Spanish-English", ["Hola amigo, how are you?"])]),
        "validation": write_split(tmp_path / "validation.parquet", [
            row(2, "Spanish-English", ["Hola  amigo, how are you?", "Muy bien, thank you."]),
        ]),
        "test": write_split(tmp_path / "test.parquet", [row(3, "Spanish-English", ["Muy bien, thank you."])]),
    }
    rows = {"train": None, "validation": None, "test": None}
    exclusions = lambda split, preset: labels.cross_split_exclusions(
        split, paths, language_pairs=pair, rows_per_pair=rows, preprocessing=preset
    )
    assert exclusions("train", "v3") == set()
    assert exclusions("validation", "v2") == set()
    records = labels.records_from_parquet(
        paths["validation"], FakeOffsetTokenizer(), language_pairs=pair, punctuation_mode="neutral",
        preprocessing="v3", exclude_texts=exclusions("validation", "v3"),
    )
    # the first utterance repeats train up to whitespace
    assert [(r["text"], r["utterance_index"]) for r in records] == [("Muy bien, thank you.", 1)]
    assert records[0]["preprocessing"] == "v3" and records[0]["word_spans"][0] == [0, 3]
    assert exclusions("test", "v3") >= {"Muy bien, thank you."}


def test_raw_text_input_rejects_dropping_punctuation(tmp_path):
    path = write_split(tmp_path / "split.parquet", [row(1, "Spanish-English", ["Hola, hi!"])])
    with pytest.raises(ValueError, match="drop"):
        labels.records_from_parquet(path, FakeOffsetTokenizer(), language_pairs=("Spanish-English",),
                                    punctuation_mode="drop", preprocessing="v3")
