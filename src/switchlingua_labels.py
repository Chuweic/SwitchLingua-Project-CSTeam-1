"""Create word LIDs, align them to sub-words, and build predictive labels."""

import bisect
import unicodedata
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union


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

# Languages that need a language-specific word segmentation rule.
_SEGMENTED_LANGUAGES = ("Chinese", "Cantonese", "Japanese", "Korean", "Vietnamese")
SPLIT_ORDER = ("train", "validation", "test")


# --- Preprocessing presets ---------------------------------------------------


@dataclass(frozen=True)
class Preprocessing:
    """Segmentation, model-input and sampling choices that define the records."""

    name: str
    cantonese_segmenter: str
    japanese_segmenter: str
    vietnamese_segmenter: str
    korean_attach_suffixes: bool
    model_input: str
    hindi_devanagari_rows_only: bool
    drop_cross_split_duplicates: bool

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


PREPROCESSING = {
    "v2": Preprocessing(
        name="v2",
        cantonese_segmenter="jieba",
        japanese_segmenter="character",
        vietnamese_segmenter="syllable",
        korean_attach_suffixes=False,
        model_input="pre_split_words",
        hindi_devanagari_rows_only=False,
        drop_cross_split_duplicates=False,
    ),
    "v3": Preprocessing(
        name="v3",
        cantonese_segmenter="pycantonese",
        japanese_segmenter="unidic",
        vietnamese_segmenter="pyvi",
        korean_attach_suffixes=True,
        model_input="raw_text",
        hindi_devanagari_rows_only=True,
        drop_cross_split_duplicates=True,
    ),
}
DEFAULT_PREPROCESSING = "v3"


def get_preprocessing(preprocessing: Union[str, Preprocessing, None] = None) -> Preprocessing:
    if preprocessing is None:
        preprocessing = DEFAULT_PREPROCESSING
    if isinstance(preprocessing, Preprocessing):
        return preprocessing
    try:
        return PREPROCESSING[preprocessing]
    except KeyError as exc:
        raise ValueError(
            f"unknown preprocessing {preprocessing!r}; expected one of {sorted(PREPROCESSING)}"
        ) from exc


def segmenter_versions(preprocessing: Union[str, Preprocessing, None] = None) -> Dict[str, str]:
    """Installed versions of the packages that define the labels."""

    from importlib.metadata import PackageNotFoundError, version

    config = get_preprocessing(preprocessing)
    packages = ["jieba", "lingua-language-detector"]
    if config.cantonese_segmenter == "pycantonese":
        packages.append("pycantonese")
    if config.japanese_segmenter == "unidic":
        packages += ["fugashi", "unidic-lite"]
    if config.vietnamese_segmenter == "pyvi":
        packages.append("pyvi")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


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
    return _attach_labels(dict(encoding), _get_word_ids(encoding), word_language_ids)


def encode_text_and_label(
    tokenizer: Any,
    text: str,
    word_spans: Sequence[Tuple[int, int]],
    word_language_ids: Sequence[str],
    *,
    padding: Any = False,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Tokenize the original text and label each sub-word through the word it overlaps.

    A sub-word covering several words takes the first lexical one;
    ``subwords_spanning_languages`` counts sub-words that overlap two languages.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if len(word_spans) != len(word_language_ids) or not word_spans:
        raise ValueError("word_spans and word_language_ids must be non-empty and have the same length")
    if not callable(tokenizer):
        raise TypeError("tokenizer must be callable")

    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        return_attention_mask=True,
        padding=padding,
        max_length=max_length,
        truncation=max_length is not None,
    )
    fields = dict(encoding)
    offsets = fields.pop("offset_mapping")
    word_ids, spanning = _word_ids_from_offsets(offsets, word_spans, word_language_ids)
    result = _attach_labels(fields, word_ids, word_language_ids)
    result["subwords_spanning_languages"] = spanning
    return result


def _word_ids_from_offsets(
    offsets: Sequence[Tuple[int, int]],
    word_spans: Sequence[Tuple[int, int]],
    word_language_ids: Sequence[str],
) -> Tuple[List[Optional[int]], int]:
    starts = [start for start, _ in word_spans]
    word_ids: List[Optional[int]] = []
    spanning = 0
    for start, end in offsets:
        if start == end:  # special tokens and padding
            word_ids.append(None)
            continue
        index = max(bisect.bisect_right(starts, start) - 1, 0)
        overlapping = []
        while index < len(word_spans) and word_spans[index][0] < end:
            if word_spans[index][1] > start:
                overlapping.append(index)
            index += 1
        lexical = [index for index in overlapping if word_language_ids[index] != NEUTRAL_LID]
        if len({word_language_ids[index] for index in lexical}) > 1:
            spanning += 1
        chosen = lexical or overlapping
        word_ids.append(chosen[0] if chosen else None)
    return word_ids, spanning


def _attach_labels(
    fields: Dict[str, Any],
    word_ids: Sequence[Optional[int]],
    word_language_ids: Sequence[str],
) -> Dict[str, Any]:
    word_ids = list(word_ids)
    try:
        input_ids = list(fields["input_ids"])
        attention_mask = list(fields["attention_mask"])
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
            if not isinstance(word_id, int) or word_id < 0 or word_id >= len(word_language_ids):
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

    result = dict(fields)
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


_CJK_RUN_SCRIPTS = ("HAN", "HIRAGANA", "KATAKANA")
_KOREAN_SUFFIX = "KOREAN_SUFFIX"
_SEGMENTERS: Dict[str, Any] = {}


def _quiet_import(module: str) -> Any:
    """Import a module without its SyntaxWarnings."""

    import importlib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return importlib.import_module(module)


def _segment_han_span(segmenter: str, span: str) -> List[str]:
    if segmenter == "jieba":
        try:
            import jieba
        except ImportError as exc:
            raise ImportError("install jieba to segment Chinese and Cantonese text") from exc
        return [piece for piece in jieba.lcut(span, cut_all=False) if piece.strip()]
    if segmenter == "pycantonese":
        try:
            pycantonese = _quiet_import("pycantonese")
        except ImportError as exc:
            raise ImportError("install pycantonese to segment Cantonese text") from exc
        return list(pycantonese.segment(span))
    if segmenter == "unidic":
        tagger = _SEGMENTERS.get("unidic")
        if tagger is None:
            try:
                import fugashi
            except ImportError as exc:
                raise ImportError("install fugashi and unidic-lite to segment Japanese text") from exc
            tagger = _SEGMENTERS["unidic"] = fugashi.Tagger()
        return [word.surface for word in tagger(span)]
    if segmenter == "character":
        return list(span)
    return [span]


def _han_segmenter(language: Optional[str], config: Preprocessing) -> Optional[str]:
    if language == "Chinese":
        return "jieba"
    if language == "Cantonese":
        return config.cantonese_segmenter
    if language == "Japanese":
        return config.japanese_segmenter
    return None


def segment_text(
    text: str,
    language: Optional[str] = None,
    *,
    preprocessing: Union[str, Preprocessing, None] = None,
) -> List[Tuple[str, int, int]]:
    """Split mixed text into ``(word, start, end)`` with language-specific word rules.

    Vietnamese syllables are joined later, in :class:`PairRestrictedWordLID`,
    because the joins depend on the language labels.
    """

    config = get_preprocessing(preprocessing)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    words: List[List[Any]] = []
    current: List[str] = []
    current_start = 0
    current_script: Optional[str] = None
    han_segmenter = _han_segmenter(language, config)
    japanese_runs = language == "Japanese" and config.japanese_segmenter == "unidic"
    attach_korean = config.korean_attach_suffixes and language == "Korean"

    def flush() -> None:
        nonlocal current, current_script
        if current:
            word = "".join(current)
            words.append([word, current_start, current_start + len(word)])
        current = []
        current_script = None

    def in_cjk_run(char: str) -> bool:
        if japanese_runs:
            return _char_script(char) in _CJK_RUN_SCRIPTS or char == "々"  # 々 repeats a kanji
        return _char_script(char) == "HAN"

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
            elif words and not is_punctuation_or_symbol_token(words[-1][0]):
                words[-1][0] += char
                words[-1][2] = index + 1
            else:
                current_start = index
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
            words.append([char, index, index + 1])
            index += 1
            continue
        if script == "HAN" or (japanese_runs and script in _CJK_RUN_SCRIPTS):
            flush()
            end = index + 1
            while end < len(text) and in_cjk_run(text[end]):
                end += 1
            span = text[index:end]
            pieces = _segment_han_span(han_segmenter, span) if han_segmenter else [span]
            if "".join(pieces) != span:  # keep spans exact
                pieces = list(span)
            position = index
            for piece in pieces:
                words.append([piece, position, position + len(piece)])
                position += len(piece)
            index = end
            continue
        if language == "Japanese" and script in {"HIRAGANA", "KATAKANA"}:
            flush()
            words.append([char, index, index + 1])
            index += 1
            continue
        if attach_korean and script == "HANGUL" and current_script in ("LATIN", "DIGIT", _KOREAN_SUFFIX):
            current.append(char)
            current_script = _KOREAN_SUFFIX
            index += 1
            continue
        compatible = (
            current_script is None
            or script == current_script
            or {script, current_script} <= {"LATIN", "DIGIT"}
        )
        if not compatible:
            flush()
        if not current:
            current_start = index
        current.append(char)
        if current_script is None:
            current_script = script
        index += 1
    flush()
    return [(word, start, end) for word, start, end in words]


def tokenize_mixed_text(
    text: str,
    language: Optional[str] = None,
    *,
    preprocessing: Union[str, Preprocessing, None] = None,
) -> List[str]:
    """Words of :func:`segment_text` without their spans."""

    return [word for word, _, _ in segment_text(text, language, preprocessing=preprocessing)]


def _vietnamese_word_spans(text: str) -> List[Tuple[int, int]]:
    """Character spans of the multi-syllable words found by pyvi."""

    tokenizer = _SEGMENTERS.get("pyvi")
    if tokenizer is None:
        try:
            tokenizer = _SEGMENTERS["pyvi"] = _quiet_import("pyvi.ViTokenizer")
        except ImportError as exc:
            raise ImportError("install pyvi to segment Vietnamese text") from exc
    spans: List[Tuple[int, int]] = []
    position = 0
    for token in tokenizer.tokenize(text).split():
        syllables = token.split("_")
        if len(syllables) < 2 or not all(syllables):
            found = text.find(token, position)
            if found >= 0:
                position = found + len(token)
            continue
        first = text.find(syllables[0], position)
        if first < 0:
            continue
        cursor, aligned = first, True
        for syllable in syllables:
            found = text.find(syllable, cursor)
            if found < 0 or text[cursor:found].strip():  # only whitespace may separate syllables
                aligned = False
                break
            cursor = found + len(syllable)
        if aligned:
            spans.append((first, cursor))
            position = cursor
    return spans


class PairRestrictedWordLID:
    """Create explicit weak word LIDs from the row's two known languages."""

    def __init__(self, preprocessing: Union[str, Preprocessing, None] = None) -> None:
        self._detectors: Dict[Tuple[str, str], Any] = {}
        self.preprocessing = get_preprocessing(preprocessing)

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

    def _word_label(self, token: str, candidates: Tuple[str, str]) -> Optional[str]:
        if (
            self.preprocessing.korean_attach_suffixes
            and "ko" in candidates
            and _char_script(token[0]) == "LATIN"
            and any(_char_script(char) == "HANGUL" for char in token)
        ):
            # label by the Latin word, not its particle
            token = token[: next(i for i, char in enumerate(token) if _char_script(char) == "HANGUL")]
        label = self._script_label(token, candidates)
        if label is None and any(char.isalpha() for char in token):
            detected = self._detector(candidates).detect_language_of(token)
            if detected is not None:
                label = next(
                    (code for code in candidates if _CODE_TO_LINGUA_NAME[code] == detected.name),
                    None,
                )
        return label

    def _join_vietnamese_words(
        self,
        text: str,
        segments: List[Tuple[str, int, int]],
        labels: List[Optional[str]],
        candidates: Tuple[str, str],
    ) -> Tuple[List[Tuple[str, int, int]], List[Optional[str]]]:
        vietnamese = LANGUAGE_NAME_TO_CODE["Vietnamese"]
        group_end = dict(_vietnamese_word_spans(text))
        joined_segments: List[Tuple[str, int, int]] = []
        joined_labels: List[Optional[str]] = []
        index = 0
        while index < len(segments):
            _, start, _ = segments[index]
            end = group_end.get(start)
            if end is not None:
                last = index
                while last + 1 < len(segments) and segments[last + 1][2] <= end:
                    last += 1
                members = segments[index:last + 1]
                if (
                    last > index
                    and members[-1][2] == end
                    and not any(is_punctuation_or_symbol_token(word) for word, _, _ in members)
                ):
                    joined = text[start:end]
                    # the detector misreads some short joins, e.g. "chia sẻ"
                    if self._word_label(joined, candidates) == vietnamese or all(
                        label == vietnamese for label in labels[index:last + 1]
                    ):
                        joined_segments.append((joined, start, end))
                        joined_labels.append(vietnamese)
                        index = last + 1
                        continue
            joined_segments.append(segments[index])
            joined_labels.append(labels[index])
            index += 1
        return joined_segments, joined_labels

    def annotate_spans(
        self, text: str, first_language: str, second_language: str
    ) -> Tuple[List[Tuple[str, int, int]], List[str]]:
        """Words with character spans, and one weak LID per word."""

        try:
            candidates = (LANGUAGE_NAME_TO_CODE[first_language], LANGUAGE_NAME_TO_CODE[second_language])
        except KeyError as exc:
            raise ValueError(f"unsupported SwitchLingua language: {exc.args[0]!r}") from exc
        segmentation_language = next(
            (language for language in (first_language, second_language) if language in _SEGMENTED_LANGUAGES),
            None,
        )
        segments = segment_text(text, language=segmentation_language, preprocessing=self.preprocessing)
        labels: List[Optional[str]] = [self._word_label(word, candidates) for word, _, _ in segments]
        if segmentation_language == "Vietnamese" and self.preprocessing.vietnamese_segmenter == "pyvi":
            segments, labels = self._join_vietnamese_words(text, segments, labels, candidates)
        for index, label in enumerate(labels):
            if label is not None:
                continue
            previous = next((labels[j] for j in range(index - 1, -1, -1) if labels[j]), None)
            following = next((labels[j] for j in range(index + 1, len(labels)) if labels[j]), None)
            labels[index] = previous or following or candidates[0]
        return segments, [str(label) for label in labels]

    def annotate(self, text: str, first_language: str, second_language: str) -> Tuple[List[str], List[str]]:
        segments, labels = self.annotate_spans(text, first_language, second_language)
        return [word for word, _, _ in segments], labels


def load_fast_tokenizer(model_name: str = DEFAULT_TOKENIZER) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("word-to-subword alignment requires a fast tokenizer")
    return tokenizer


def _utterance_key(text: str) -> str:
    """Whitespace-normalised text, used to match duplicate utterances."""

    return " ".join(text.split())


def _has_devanagari(text: Any) -> bool:
    return isinstance(text, str) and any(_char_script(char) == "DEVANAGARI" for char in text)


def _first_utterance(utterances: Any) -> Any:
    items = list(utterances) if utterances is not None else []
    return items[0] if items else None


def _sample_rows(
    table: Any,
    *,
    language_pairs: Sequence[str],
    max_rows_per_pair: Optional[int],
    seed: int,
    config: Preprocessing,
) -> Any:
    import pandas as pd

    table = table[table["language_pair"].isin(language_pairs)]
    if config.hindi_devanagari_rows_only:
        romanized = (table["language_pair"] == "Hindi-English") & ~table["utterances"].map(
            lambda utterances: _has_devanagari(_first_utterance(utterances))
        )
        table = table[~romanized]
    if max_rows_per_pair is not None:
        groups = []
        for offset, pair in enumerate(language_pairs):
            group = table[table["language_pair"] == pair]
            groups.append(group.sample(n=min(max_rows_per_pair, len(group)), random_state=seed + offset))
        table = pd.concat(groups, ignore_index=True)
    return table


def sampled_utterance_texts(
    path: str,
    *,
    language_pairs: Sequence[str] = SELECTED_LANGUAGE_PAIRS,
    max_rows_per_pair: Optional[int] = None,
    max_utterances_per_row: Optional[int] = None,
    seed: int = 42,
    preprocessing: Union[str, Preprocessing, None] = None,
) -> Set[str]:
    """Normalised texts of the utterances that would be sampled."""

    import pandas as pd

    config = get_preprocessing(preprocessing)
    table = _sample_rows(
        pd.read_parquet(path),
        language_pairs=language_pairs,
        max_rows_per_pair=max_rows_per_pair,
        seed=seed,
        config=config,
    )
    texts: Set[str] = set()
    for utterances in table["utterances"]:
        items = list(utterances)
        if max_utterances_per_row is not None:
            items = items[:max_utterances_per_row]
        texts.update(_utterance_key(text) for text in items if isinstance(text, str) and text.strip())
    return texts


def cross_split_exclusions(
    split: str,
    paths: Mapping[str, str],
    *,
    language_pairs: Sequence[str] = SELECTED_LANGUAGE_PAIRS,
    rows_per_pair: Mapping[str, Optional[int]],
    max_utterances_per_row: Optional[int] = None,
    seed: int = 42,
    preprocessing: Union[str, Preprocessing, None] = None,
) -> Set[str]:
    """Utterance texts sampled for the splits before ``split``; pass as ``exclude_texts``."""

    config = get_preprocessing(preprocessing)
    if split not in SPLIT_ORDER:
        raise ValueError(f"split must be one of {SPLIT_ORDER}, got {split!r}")
    texts: Set[str] = set()
    if not config.drop_cross_split_duplicates:
        return texts
    for earlier in SPLIT_ORDER[: SPLIT_ORDER.index(split)]:
        texts |= sampled_utterance_texts(
            paths[earlier],
            language_pairs=language_pairs,
            max_rows_per_pair=rows_per_pair[earlier],
            max_utterances_per_row=max_utterances_per_row,
            seed=seed,
            preprocessing=config,
        )
    return texts


def records_from_parquet(
    path: str,
    tokenizer: Any,
    *,
    language_pairs: Sequence[str] = SELECTED_LANGUAGE_PAIRS,
    max_rows_per_pair: Optional[int] = None,
    max_utterances_per_row: Optional[int] = None,
    seed: int = 42,
    punctuation_mode: str = "keep",
    preprocessing: Union[str, Preprocessing, None] = None,
    exclude_texts: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Convert a real split into records with a declared punctuation policy.

    The punctuation policy is applied before model tokenization and label
    generation so switch and duration targets are always aligned with the
    actual input.  Neutral punctuation is kept in the input but excluded from
    linguistic switch and duration calculations.  Utterances whose normalised
    text is in ``exclude_texts`` are skipped.
    """

    import pandas as pd

    config = get_preprocessing(preprocessing)
    if config.model_input == "raw_text" and punctuation_mode == "drop":
        raise ValueError("punctuation_mode='drop' needs pre-split model input")
    table = pd.read_parquet(path)
    required = {"row_id", "first_language", "second_language", "utterances", "language_pair"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"parquet split is missing columns: {missing}")
    table = _sample_rows(
        table,
        language_pairs=language_pairs,
        max_rows_per_pair=max_rows_per_pair,
        seed=seed,
        config=config,
    )
    excluded = set(exclude_texts or ())

    lid = PairRestrictedWordLID(config)
    records: List[Dict[str, Any]] = []
    for row in table.itertuples(index=False):
        utterances = list(row.utterances)
        if max_utterances_per_row is not None:
            utterances = utterances[:max_utterances_per_row]
        for utterance_index, text in enumerate(utterances):
            if not isinstance(text, str) or not text.strip():
                continue
            if excluded and _utterance_key(text) in excluded:
                continue
            segments, original_word_lids = lid.annotate_spans(
                text, row.first_language, row.second_language
            )
            original_words = [word for word, _, _ in segments]
            words, word_lids = apply_punctuation_policy(
                original_words,
                original_word_lids,
                mode=punctuation_mode,
            )
            if not words:
                continue
            if config.model_input == "raw_text":
                spans = [(start, end) for _, start, end in segments]
                record = encode_text_and_label(tokenizer, text, spans, word_lids)
                record["word_spans"] = [list(span) for span in spans]
            else:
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
                    "preprocessing": config.name,
                    "removed_punctuation_count": len(original_words) - len(words),
                    "neutralized_punctuation_count": sum(
                        language_id == NEUTRAL_LID for language_id in word_lids
                    ),
                }
            )
            records.append(record)
    return records
