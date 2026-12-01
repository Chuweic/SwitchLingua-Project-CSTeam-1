"""Create word LIDs, align them to sub-words, and build predictive labels."""

import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple


IGNORE_INDEX = -100
NON_SWITCH_DURATION = -1
NEUTRAL_LID = "neutral"
# Duration classes count consecutive lexical *words* in the upcoming burst, so
# XLM-R and mBERT get identical duration targets for the same text. (Before
# this change they counted backbone-specific sub-words.)
DURATION_UNIT = "word"
DEFAULT_TOKENIZER = "xlm-roberta-base"
PUNCTUATION_MODES = ("keep", "drop", "neutral")
SELECTED_LANGUAGE_PAIRS = (
    "Arabic-English",
    "Cantonese-English",
    "Chinese-English",
    "French-English",
    "German-English",
    "Hindi-English",
    "Italian-English",
    "Japanese-English",
    "Korean-English",
    "Malay-English",
    "Philippines-English",
    "Russian-English",
    "Spanish-English",
    "Vietnamese-English",
)

LANGUAGE_NAME_TO_CODE = {
    "Arabic": "ar",
    "Cantonese": "yue",
    "Chinese": "zh",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Hindi": "hi",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Malay": "ms",
    "Philippines": "tl",
    "Russian": "ru",
    "Spanish": "es",
    "Vietnamese": "vi",
}

_CODE_TO_LINGUA_NAME = {
    "ar": "ARABIC",
    "yue": "CHINESE",
    "zh": "CHINESE",
    "en": "ENGLISH",
    "fr": "FRENCH",
    "de": "GERMAN",
    "hi": "HINDI",
    "it": "ITALIAN",
    "ja": "JAPANESE",
    "ko": "KOREAN",
    "ms": "MALAY",
    "tl": "TAGALOG",
    "ru": "RUSSIAN",
    "es": "SPANISH",
    "vi": "VIETNAMESE",
}

_SCRIPT_CODES = {
    "ARABIC": {"ar"},
    "DEVANAGARI": {"hi"},
    "CYRILLIC": {"ru"},
    "HAN": {"yue", "zh", "ja"},
    "HIRAGANA": {"ja"},
    "KATAKANA": {"ja"},
    "HANGUL": {"ko"},
}


def _duration_class(burst_length: int) -> int:
    if burst_length <= 0:
        raise ValueError("burst length must be positive")
    if burst_length <= 2:
        return 0
    if burst_length <= 6:
        return 1
    return 2


def _validate_inputs(words: Sequence[str], word_language_ids: Sequence[str]) -> None:
    if not words:
        raise ValueError("words must not be empty")
    if len(words) != len(word_language_ids):
        raise ValueError("words and word_language_ids must have the same length")
    if any(not isinstance(word, str) or not word for word in words):
        raise ValueError("words must contain non-empty strings")
    if any(not isinstance(language_id, str) or not language_id.strip() for language_id in word_language_ids):
        raise ValueError("word_language_ids must contain non-empty strings")


def _get_word_ids(encoding: Any) -> List[Optional[int]]:
    word_ids_method = getattr(encoding, "word_ids", None)
    if not callable(word_ids_method):
        raise TypeError("tokenizer output must provide a callable word_ids() method")
    return list(word_ids_method())


def word_burst_lengths(word_language_ids: Sequence[str]) -> List[int]:
    """For each word, the number of lexical words in the burst it starts.

    Counts consecutive words with the same language ID from that word onward,
    skipping neutral words and stopping at the next different lexical language.
    Neutral words themselves get 0.  Computed on the full word sequence, so a
    tokenizer's truncation cannot shorten a burst.
    """

    lengths = [0] * len(word_language_ids)
    for start, language in enumerate(word_language_ids):
        if language == NEUTRAL_LID:
            continue
        for following in word_language_ids[start:]:
            if following == NEUTRAL_LID:
                continue
            if following != language:
                break
            lengths[start] += 1
    return lengths


def build_predictive_labels(
    language_ids: Sequence[str],
    burst_lengths: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[int]]:
    """Build switch and duration targets for an aligned language sequence.

    The returned lists have the same length as ``language_ids``.  A neutral
    span is retained in the sequence, but only its final position can receive
    a target: that target compares the closest lexical languages on both
    sides.  Leading/trailing neutral spans and positions immediately before a
    neutral token are ignored.

    ``burst_lengths`` optionally gives, per position, the length of the burst
    starting there (``encode_and_label`` passes word counts).  Without it the
    burst is counted in positions of ``language_ids`` itself.
    """

    if any(not isinstance(language_id, str) or not language_id.strip() for language_id in language_ids):
        raise ValueError("language_ids must contain non-empty strings")
    if burst_lengths is not None and len(burst_lengths) != len(language_ids):
        raise ValueError("burst_lengths must have the same length as language_ids")

    switch_labels = [IGNORE_INDEX] * len(language_ids)
    duration_labels = [IGNORE_INDEX] * len(language_ids)

    def previous_lexical_language(index: int) -> Optional[str]:
        return next(
            (
                language_id
                for language_id in reversed(language_ids[:index])
                if language_id != NEUTRAL_LID
            ),
            None,
        )

    def lexical_burst_length(start_index: int, language: str) -> int:
        burst_length = 0
        for burst_language in language_ids[start_index:]:
            if burst_language == NEUTRAL_LID:
                continue
            if burst_language != language:
                break
            burst_length += 1
        return burst_length

    for index, (current_language, next_language) in enumerate(
        zip(language_ids, language_ids[1:])
    ):
        if next_language == NEUTRAL_LID:
            continue

        comparison_language = current_language
        if current_language == NEUTRAL_LID:
            comparison_language = previous_lexical_language(index)
            if comparison_language is None:
                continue

        is_switch = comparison_language != next_language
        switch_labels[index] = int(is_switch)
        if not is_switch:
            duration_labels[index] = NON_SWITCH_DURATION
            continue

        if burst_lengths is not None:
            burst_length = burst_lengths[index + 1]
        else:
            burst_length = lexical_burst_length(index + 1, next_language)
        duration_labels[index] = _duration_class(burst_length)

    return switch_labels, duration_labels


def encode_and_label(
    tokenizer: Any,
    words: Sequence[str],
    word_language_ids: Sequence[str],
    *,
    padding: Any = False,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Tokenize pre-segmented words and generate next-sub-word labels.

    ``word_language_ids`` supplies the language annotation for each input word;
    the tokenizer only supplies the word-to-sub-word alignment.  Duration is
    measured in consecutive lexical *words* in the upcoming language burst
    (see ``DURATION_UNIT``), so it does not depend on the tokenizer.

    Neutral punctuation is retained as model input but is not treated as a
    language.  A target immediately before neutral punctuation is ignored.  At
    the final neutral token before the next lexical token, the label compares
    the nearest lexical languages on both sides.  This keeps a boundary such as
    ``en , ar`` at the comma without creating artificial ``en -> neutral`` and
    ``neutral -> ar`` switches.
    """

    _validate_inputs(words, word_language_ids)
    if not callable(tokenizer):
        raise TypeError("tokenizer must be callable")

    encoding = tokenizer(
        list(words),
        is_split_into_words=True,
        return_attention_mask=True,
        padding=padding,
        max_length=max_length,
        truncation=max_length is not None,
    )
    word_ids = _get_word_ids(encoding)

    try:
        input_ids = list(encoding["input_ids"])
        attention_mask = list(encoding["attention_mask"])
    except (KeyError, TypeError) as exc:
        raise TypeError("tokenizer output must contain input_ids and attention_mask") from exc

    sequence_length = len(input_ids)
    if len(word_ids) != sequence_length or len(attention_mask) != sequence_length:
        raise ValueError("tokenizer fields must have the same sequence length")

    subword_language_ids: List[Optional[str]] = []
    valid_positions: List[int] = []
    for position, (word_id, mask_value) in enumerate(zip(word_ids, attention_mask)):
        is_valid = word_id is not None and bool(mask_value)
        if is_valid:
            if not isinstance(word_id, int) or word_id < 0 or word_id >= len(words):
                raise ValueError("tokenizer returned an out-of-range word ID")
            subword_language_ids.append(word_language_ids[word_id])
            valid_positions.append(position)
        else:
            subword_language_ids.append(None)

    switch_labels = [IGNORE_INDEX] * sequence_length
    duration_labels = [IGNORE_INDEX] * sequence_length
    valid_languages = [
        str(subword_language_ids[position]) for position in valid_positions
    ]
    word_bursts = word_burst_lengths(word_language_ids)
    valid_switch_labels, valid_duration_labels = build_predictive_labels(
        valid_languages,
        burst_lengths=[word_bursts[word_ids[position]] for position in valid_positions],
    )
    for index, position in enumerate(valid_positions):
        switch_labels[position] = valid_switch_labels[index]
        duration_labels[position] = valid_duration_labels[index]

    result = dict(encoding)
    result.update(
        {
            "word_ids": word_ids,
            "subword_language_ids": subword_language_ids,
            "switch_labels": switch_labels,
            "duration_labels": duration_labels,
            "duration_unit": DURATION_UNIT,
        }
    )
    return result


# --- Real SwitchLingua word-LID and parquet adapter -------------------------


def _char_script(char: str) -> str:
    category = unicodedata.category(char)
    if category.startswith(("P", "S")):
        return "PUNCT"
    if category.startswith("M") or char in "'’":
        return "JOINER"
    if char.isdigit():
        return "DIGIT"
    code = ord(char)
    if 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F or 0x08A0 <= code <= 0x08FF:
        return "ARABIC"
    if 0x0900 <= code <= 0x097F:
        return "DEVANAGARI"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return "HAN"
    if 0x3040 <= code <= 0x309F:
        return "HIRAGANA"
    if 0x30A0 <= code <= 0x30FF:
        return "KATAKANA"
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF:
        return "HANGUL"
    if 0x0400 <= code <= 0x052F:
        return "CYRILLIC"
    if char.isalpha() and "LATIN" in unicodedata.name(char, ""):
        return "LATIN"
    return "PUNCT"


def is_punctuation_or_symbol_token(token: str) -> bool:
    """Return whether a complete token contains only punctuation/symbols.

    Internal apostrophes are retained because a token such as ``l'homme`` also
    contains letters. Standalone punctuation and symbols (including emoji) are
    removed by the punctuation ablation.
    """

    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    visible_characters = [char for char in token if not char.isspace()]
    return bool(visible_characters) and all(
        unicodedata.category(char).startswith(("P", "S"))
        for char in visible_characters
    )


def apply_punctuation_policy(
    words: Sequence[str],
    word_language_ids: Sequence[str],
    *,
    mode: str = "keep",
) -> Tuple[List[str], List[str]]:
    """Apply a keep, drop, or neutral policy to aligned word/LID lists.

    ``neutral`` retains punctuation and symbol tokens as input while assigning
    them a language-independent LID.  Internal punctuation in lexical tokens,
    such as the apostrophe in ``l'homme``, keeps its original language.
    """

    if mode not in PUNCTUATION_MODES:
        raise ValueError(
            f"unsupported punctuation mode {mode!r}; expected one of {PUNCTUATION_MODES}"
        )
    if len(words) != len(word_language_ids):
        raise ValueError("words and word_language_ids must have the same length")
    if mode == "keep":
        return list(words), list(word_language_ids)
    if mode == "neutral":
        return list(words), [
            NEUTRAL_LID if is_punctuation_or_symbol_token(word) else language_id
            for word, language_id in zip(words, word_language_ids)
        ]

    kept = [
        (word, language_id)
        for word, language_id in zip(words, word_language_ids)
        if not is_punctuation_or_symbol_token(word)
    ]
    return [word for word, _ in kept], [language_id for _, language_id in kept]


def tokenize_mixed_text(text: str, language: Optional[str] = None) -> List[str]:
    """Pre-tokenize mixed text using language-aware word boundaries.

    Chinese and Cantonese Han spans use ``jieba`` word segmentation. Other
    languages use whitespace, punctuation, and script boundaries. The result
    is passed to the shared XLM-R tokenizer as ``is_split_into_words=True``.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    tokens: List[str] = []
    current: List[str] = []
    current_script: Optional[str] = None

    def flush() -> None:
        nonlocal current, current_script
        if current:
            tokens.append("".join(current))
        current = []
        current_script = None

    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            flush()
            index += 1
            continue
        script = _char_script(char)
        if script == "JOINER":
            # Unicode combining marks belong to the preceding grapheme. Keep
            # them inside the same pre-token so Arabic diacritics and
            # decomposed Latin accents do not become artificial tokens.
            if current:
                current.append(char)
            elif tokens and not is_punctuation_or_symbol_token(tokens[-1]):
                tokens[-1] += char
            else:
                current.append(char)
                current_script = script
            index += 1
            continue
        if script == "PUNCT":
            if (
                char in "'’"
                and current
                and index + 1 < len(text)
                and text[index + 1].isalpha()
            ):
                current.append(char)
                index += 1
                continue
            flush()
            tokens.append(char)
            index += 1
            continue
        if script == "HAN":
            flush()
            end = index + 1
            while end < len(text) and _char_script(text[end]) == "HAN":
                end += 1
            han_span = text[index:end]
            if language in {"Chinese", "Cantonese"}:
                try:
                    import jieba
                except ImportError as exc:
                    raise ImportError(
                        "install jieba to segment Chinese and Cantonese text"
                    ) from exc
                tokens.extend(piece for piece in jieba.lcut(han_span, cut_all=False) if piece.strip())
            elif language == "Japanese":
                tokens.extend(han_span)
            else:
                tokens.append(han_span)
            index = end
            continue
        if language == "Japanese" and script in {"HIRAGANA", "KATAKANA"}:
            flush()
            tokens.append(char)
            index += 1
            continue
        compatible = (
            current_script is None
            or script == current_script
            or {script, current_script} <= {"LATIN", "DIGIT"}
        )
        if not compatible:
            flush()
        current.append(char)
        if current_script is None:
            current_script = script
        index += 1
    flush()
    return tokens


class PairRestrictedWordLID:
    """Create explicit weak word LIDs from the row's two known languages."""

    def __init__(self) -> None:
        self._detectors: Dict[Tuple[str, str], Any] = {}

    def _detector(self, codes: Tuple[str, str]) -> Any:
        key = tuple(sorted(codes))
        if key not in self._detectors:
            try:
                from lingua import Language, LanguageDetectorBuilder
            except ImportError as exc:
                raise ImportError("install lingua-language-detector from requirements.txt") from exc
            languages = []
            for code in key:
                language = getattr(Language, _CODE_TO_LINGUA_NAME[code])
                if language not in languages:
                    languages.append(language)
            self._detectors[key] = LanguageDetectorBuilder.from_languages(*languages).build()
        return self._detectors[key]

    @staticmethod
    def _script_label(token: str, candidates: Tuple[str, str]) -> Optional[str]:
        scripts = {_char_script(char) for char in token if char.isalpha()}
        for script, possible in _SCRIPT_CODES.items():
            matches = set(candidates) & possible
            if script in scripts and len(matches) == 1:
                return next(iter(matches))
        if "LATIN" in scripts:
            non_latin = set().union(*_SCRIPT_CODES.values())
            latin_candidates = [code for code in candidates if code not in non_latin]
            if len(latin_candidates) == 1:
                return latin_candidates[0]
        return None

    def annotate(self, text: str, first_language: str, second_language: str) -> Tuple[List[str], List[str]]:
        try:
            candidates = (LANGUAGE_NAME_TO_CODE[first_language], LANGUAGE_NAME_TO_CODE[second_language])
        except KeyError as exc:
            raise ValueError(f"unsupported SwitchLingua language: {exc.args[0]!r}") from exc
        segmentation_language = next(
            (
                language
                for language in (first_language, second_language)
                if language in {"Chinese", "Cantonese", "Japanese"}
            ),
            None,
        )
        words = tokenize_mixed_text(text, language=segmentation_language)
        labels: List[Optional[str]] = []
        for token in words:
            label = self._script_label(token, candidates)
            if label is None and any(char.isalpha() for char in token):
                detected = self._detector(candidates).detect_language_of(token)
                if detected is not None:
                    label = next(
                        (code for code in candidates if _CODE_TO_LINGUA_NAME[code] == detected.name),
                        None,
                    )
            labels.append(label)
        for index, label in enumerate(labels):
            if label is not None:
                continue
            previous = next((labels[j] for j in range(index - 1, -1, -1) if labels[j]), None)
            following = next((labels[j] for j in range(index + 1, len(labels)) if labels[j]), None)
            labels[index] = previous or following or candidates[0]
        return words, [str(label) for label in labels]


def load_fast_tokenizer(model_name: str = DEFAULT_TOKENIZER) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("word-to-subword alignment requires a fast tokenizer")
    return tokenizer


def records_from_parquet(
    path: str,
    tokenizer: Any,
    *,
    language_pairs: Sequence[str] = SELECTED_LANGUAGE_PAIRS,
    max_rows_per_pair: Optional[int] = None,
    max_utterances_per_row: Optional[int] = None,
    seed: int = 42,
    punctuation_mode: str = "keep",
) -> List[Dict[str, Any]]:
    """Convert a real split into records with a declared punctuation policy.

    The punctuation policy is applied before model tokenization and label
    generation so switch and duration targets are always aligned with the
    actual input.  Neutral punctuation is kept in the input but excluded from
    linguistic switch and duration calculations.
    """

    import pandas as pd

    table = pd.read_parquet(path)
    required = {"row_id", "first_language", "second_language", "utterances", "language_pair"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"parquet split is missing columns: {missing}")
    table = table[table["language_pair"].isin(language_pairs)]
    if max_rows_per_pair is not None:
        groups = []
        for offset, pair in enumerate(language_pairs):
            group = table[table["language_pair"] == pair]
            groups.append(group.sample(n=min(max_rows_per_pair, len(group)), random_state=seed + offset))
        table = pd.concat(groups, ignore_index=True)

    lid = PairRestrictedWordLID()
    records: List[Dict[str, Any]] = []
    for row in table.itertuples(index=False):
        utterances = list(row.utterances)
        if max_utterances_per_row is not None:
            utterances = utterances[:max_utterances_per_row]
        for utterance_index, text in enumerate(utterances):
            if not isinstance(text, str) or not text.strip():
                continue
            original_words, original_word_lids = lid.annotate(
                text, row.first_language, row.second_language
            )
            words, word_lids = apply_punctuation_policy(
                original_words,
                original_word_lids,
                mode=punctuation_mode,
            )
            if not words:
                continue
            record = encode_and_label(tokenizer, words, word_lids)
            record.update(
                {
                    "row_id": int(row.row_id),
                    "utterance_index": utterance_index,
                    "text": text,
                    "words": words,
                    "word_language_ids": word_lids,
                    "language_pair": row.language_pair,
                    "lid_source": "automatic-weak-label",
                    "punctuation_mode": punctuation_mode,
                    "removed_punctuation_count": len(original_words) - len(words),
                    "neutralized_punctuation_count": sum(
                        language_id == NEUTRAL_LID for language_id in word_lids
                    ),
                }
            )
            records.append(record)
    return records
