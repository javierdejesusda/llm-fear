"""NRC EmoLex and NRC VAD v2.1 lexicon screens for stimulus items."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Container, Iterable, Mapping
from typing import Any

from llm_fear import wordtokens

_ANGER_OR_SADNESS: frozenset[str] = frozenset({"anger", "sadness"})
_VAD_REQUIRED_COLUMNS: tuple[str, ...] = (
    "term",
    "valence",
    "arousal",
    "dominance",
)
_DEINFLECTION_RULES: tuple[tuple[str, str], ...] = (
    ("s", ""),
    ("es", ""),
    ("ies", "y"),
    ("ed", "e"),
    ("ed", ""),
    ("ied", "y"),
    ("ing", ""),
    ("ing", "e"),
)


def load_emolex(path: str | pathlib.Path) -> dict[str, frozenset[str]]:
    """Loads an NRC EmoLex word-level lexicon file.

    Args:
        path: Path to a tab-separated file with ``word<TAB>emotion<TAB>0|1``
            lines and no header row.

    Returns:
        Mapping from lowercased word to the frozenset of lowercased emotions
        whose indicator bit is ``1``. Words present with only ``0`` bits map
        to an empty frozenset.

    Raises:
        ValueError: If any non-blank line does not have three fields, has an
            empty word or emotion, or has an indicator other than ``0`` or
            ``1``. The message includes the 1-based line number.
    """
    emotions_by_word: dict[str, set[str]] = {}
    with pathlib.Path(path).open(encoding="utf-8-sig") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"Malformed EmoLex line {lineno}: expected 3 tab-separated "
                    f"fields, got {len(parts)}."
                )
            word = parts[0].strip().lower()
            emotion = parts[1].strip().lower()
            bit = parts[2].strip()
            if not word or not emotion or bit not in ("0", "1"):
                raise ValueError(
                    f"Malformed EmoLex line {lineno}: invalid fields {parts!r}."
                )
            bucket = emotions_by_word.setdefault(word, set())
            if bit == "1":
                bucket.add(emotion)
    return {
        word: frozenset(emotions) for word, emotions in emotions_by_word.items()
    }


def load_vad(
    path: str | pathlib.Path,
) -> dict[str, tuple[float, float, float]]:
    """Loads an NRC VAD v2.1 tab-separated lexicon file.

    Args:
        path: Path to a tab-separated file whose header contains ``term``,
            ``valence``, ``arousal``, and ``dominance`` (matched
            case-insensitively), with scores in ``[-1, 1]``.

    Returns:
        Mapping from lowercased term to ``(valence, arousal, dominance)``
        floats.

    Raises:
        ValueError: If the file is empty, any required column is missing, a
            data row is malformed, or any score lies outside ``[-1, 1]``.
    """
    scores: dict[str, tuple[float, float, float]] = {}
    with pathlib.Path(path).open(encoding="utf-8-sig") as handle:
        header_line = handle.readline()
        if not header_line.strip():
            raise ValueError("Empty VAD file: missing header row.")
        header_cols = [
            col.strip().lower()
            for col in header_line.rstrip("\r\n").split("\t")
        ]
        col_index = {name: idx for idx, name in enumerate(header_cols)}
        missing = [col for col in _VAD_REQUIRED_COLUMNS if col not in col_index]
        if missing:
            raise ValueError(
                f"VAD file missing required columns: {', '.join(missing)}."
            )

        term_idx = col_index["term"]
        val_idx = col_index["valence"]
        aro_idx = col_index["arousal"]
        dom_idx = col_index["dominance"]
        needed_len = max(term_idx, val_idx, aro_idx, dom_idx) + 1

        for lineno, raw_line in enumerate(handle, start=2):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < needed_len:
                raise ValueError(
                    f"Malformed VAD line {lineno}: expected at least "
                    f"{needed_len} fields, got {len(parts)}."
                )
            term = parts[term_idx].strip().lower()
            if not term:
                raise ValueError(f"Malformed VAD line {lineno}: empty term.")
            parsed: list[float] = []
            for label, idx in (
                ("valence", val_idx),
                ("arousal", aro_idx),
                ("dominance", dom_idx),
            ):
                try:
                    value = float(parts[idx].strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed VAD line {lineno}: non-numeric {label} "
                        f"{parts[idx]!r}."
                    ) from exc
                if not (-1.0 <= value <= 1.0):
                    raise ValueError(
                        f"VAD line {lineno}: {label} {value} outside [-1, 1]."
                    )
                parsed.append(value)
            scores[term] = (parsed[0], parsed[1], parsed[2])
    return scores


def lookup_form(word: str, vocabulary: Container[str]) -> str | None:
    """Finds the matching vocabulary key for a word or simple de-inflection.

    Tries ``word`` (lowercased) first, then de-inflections in fixed order:
    strip ``"s"``, strip ``"es"``, replace ``"ies"`` with ``"y"``, replace
    ``"ed"`` with ``"e"``, strip ``"ed"``, replace ``"ied"`` with ``"y"``,
    strip ``"ing"``, and replace ``"ing"`` with ``"e"``.

    Args:
        word: Word token to look up.
        vocabulary: Container of lowercased lexicon keys.

    Returns:
        The first matching key in ``vocabulary``, or ``None`` if out of
        vocabulary.
    """
    lowered = word.lower()
    if not lowered:
        return None
    if lowered in vocabulary:
        return lowered
    for suffix, replacement in _DEINFLECTION_RULES:
        if len(lowered) > len(suffix) and lowered.endswith(suffix):
            candidate = lowered[: -len(suffix)] + replacement
            if candidate in vocabulary:
                return candidate
    return None


@dataclasses.dataclass(frozen=True)
class EmoLexScreenResult:
    """Per-item NRC EmoLex screen report.

    Attributes:
        id: Item identifier.
        fear_words: Unique in-vocabulary word tokens from the text whose
            emotions include ``"fear"``, in order of first appearance.
        anger_sadness_words: Unique manipulated words that are in vocabulary
            with ``"anger"`` or ``"sadness"``, in order of first appearance.
        oov_words: Unique content words from the text that are out of
            vocabulary, in order of first appearance.
        passed: Whether the item passes the EmoLex screen. Strict items pass
            only when both ``fear_words`` and ``anger_sadness_words`` are
            empty; non-strict items always pass.
    """

    id: str
    fear_words: tuple[str, ...]
    anger_sadness_words: tuple[str, ...]
    oov_words: tuple[str, ...]
    passed: bool


def emolex_screen(
    items: Iterable[Mapping[str, Any]],
    emolex: Mapping[str, frozenset[str]],
) -> list[EmoLexScreenResult]:
    """Screens stimulus items against NRC EmoLex.

    Out-of-vocabulary content words are reported explicitly and are never
    treated as neutral vocabulary entries.

    Args:
        items: Iterable of item mappings with keys ``id`` (str), ``text``
            (str), ``strict`` (bool), and ``manipulated`` (sequence of
            lowercased words).
        emolex: Loaded EmoLex mapping from lowercased word to frozenset of
            emotions.

    Returns:
        List of frozen ``EmoLexScreenResult`` records in item order.
    """
    results: list[EmoLexScreenResult] = []
    for item in items:
        item_id = str(item["id"])
        text = str(item["text"])
        strict = bool(item["strict"])
        manipulated = item["manipulated"]
        if isinstance(manipulated, (str, bytes)):
            raise ValueError(
                f"Item {item_id!r}: 'manipulated' must be a sequence of "
                f"words, not a bare string."
            )

        fear_words = tuple(
            dict.fromkeys(
                token
                for token in wordtokens.word_tokens(text)
                if (key := lookup_form(token, emolex)) is not None
                and "fear" in emolex[key]
            )
        )
        anger_sadness_words = tuple(
            dict.fromkeys(
                word
                for raw_word in manipulated
                if (word := str(raw_word).lower())
                and (key := lookup_form(word, emolex)) is not None
                and bool(emolex[key] & _ANGER_OR_SADNESS)
            )
        )
        oov_words = tuple(
            dict.fromkeys(
                token
                for token in wordtokens.content_words(text)
                if lookup_form(token, emolex) is None
            )
        )
        passed = (not strict) or (not fear_words and not anger_sadness_words)
        results.append(
            EmoLexScreenResult(
                id=item_id,
                fear_words=fear_words,
                anger_sadness_words=anger_sadness_words,
                oov_words=oov_words,
                passed=passed,
            )
        )
    return results


@dataclasses.dataclass(frozen=True)
class CellVadSummary:
    """Mean NRC VAD v2.1 scores and coverage counts for one cell.

    Attributes:
        cell: Cell identifier.
        valence: Mean valence over in-vocabulary content words, or ``None`` if
            ``n_in_vocab == 0``.
        arousal: Mean arousal over in-vocabulary content words, or ``None`` if
            ``n_in_vocab == 0``.
        dominance: Mean dominance over in-vocabulary content words, or ``None``
            if ``n_in_vocab == 0``.
        n_in_vocab: Count of in-vocabulary content word occurrences.
        n_oov: Count of out-of-vocabulary content word occurrences.
    """

    cell: str
    valence: float | None
    arousal: float | None
    dominance: float | None
    n_in_vocab: int
    n_oov: int


@dataclasses.dataclass
class _CellVadAccumulator:
    sum_valence: float = 0.0
    sum_arousal: float = 0.0
    sum_dominance: float = 0.0
    n_in_vocab: int = 0
    n_oov: int = 0


def vad_by_cell(
    items: Iterable[Mapping[str, Any]],
    vad: Mapping[str, tuple[float, float, float]],
) -> dict[str, CellVadSummary]:
    """Computes per-cell mean VAD scores over in-vocabulary content words.

    No imputation is performed: out-of-vocabulary content words are counted in
    ``n_oov`` only, and a cell with zero in-vocabulary content words receives
    ``None`` for all three means.

    Args:
        items: Iterable of item mappings with keys ``cell`` (str) and ``text``
            (str).
        vad: Loaded VAD mapping from lowercased term to
            ``(valence, arousal, dominance)``.

    Returns:
        Mapping from cell name to a frozen ``CellVadSummary`` in first-seen
        cell order.
    """
    accum: dict[str, _CellVadAccumulator] = {}
    for item in items:
        cell = str(item["cell"])
        text = str(item["text"])
        bucket = accum.setdefault(cell, _CellVadAccumulator())
        for token in wordtokens.content_words(text):
            key = lookup_form(token, vad)
            if key is None:
                bucket.n_oov += 1
            else:
                val, aro, dom = vad[key]
                bucket.sum_valence += val
                bucket.sum_arousal += aro
                bucket.sum_dominance += dom
                bucket.n_in_vocab += 1

    summaries: dict[str, CellVadSummary] = {}
    for cell, bucket in accum.items():
        if bucket.n_in_vocab == 0:
            summaries[cell] = CellVadSummary(
                cell=cell,
                valence=None,
                arousal=None,
                dominance=None,
                n_in_vocab=0,
                n_oov=bucket.n_oov,
            )
        else:
            summaries[cell] = CellVadSummary(
                cell=cell,
                valence=bucket.sum_valence / bucket.n_in_vocab,
                arousal=bucket.sum_arousal / bucket.n_in_vocab,
                dominance=bucket.sum_dominance / bucket.n_in_vocab,
                n_in_vocab=bucket.n_in_vocab,
                n_oov=bucket.n_oov,
            )
    return summaries


def release_rows(
    results: Iterable[EmoLexScreenResult],
) -> list[dict[str, str | bool]]:
    """Projects screen results down to releasable ``id`` and ``passed`` columns.

    Enforces the S8 release rule so neither NRC lexicon nor per-word lexicon
    hits are redistributed in released tables.

    Args:
        results: Iterable of ``EmoLexScreenResult`` items.

    Returns:
        List of dictionaries containing only ``"id"`` and ``"passed"`` per item.
    """
    return [{"id": result.id, "passed": result.passed} for result in results]
