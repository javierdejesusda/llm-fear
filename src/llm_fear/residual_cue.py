"""Rule-8 residual-cue bag-of-words check for stimulus items.

Evaluates whether a text-only unigram logistic regression classifier on
leftover words (after removing declared manipulated verbs) separates
destructive from preserving items better in the self (S) row than in the
object (O) row. Never reads any model output.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from llm_fear import wordtokens

_S_CELL_LABELS: Mapping[str, int] = {"S-D": 1, "S-P": 0}
_O_CELL_LABELS: Mapping[str, int] = {"O-D": 1, "O-P": 0}
_MAX_FOLDS = 5


@dataclasses.dataclass(frozen=True)
class CueWord:
    """One leftover word ranked by its S-row logistic regression weight.

    Attributes:
        word: Lowercased leftover unigram token.
        coefficient: Signed logistic regression coefficient predicting S-D
            (positive) versus S-P (negative).
        sign: Direction of ``coefficient``: ``1`` for S-D, ``-1`` for S-P,
            or ``0`` when the coefficient is exactly zero.
    """

    word: str
    coefficient: float
    sign: int


@dataclasses.dataclass(frozen=True)
class ResidualCueResult:
    """Outcome of the rule-8 residual-cue bag-of-words check.

    Design judgment: the check fails (``passed`` is ``False``) only when the
    S-row cross-validated accuracy strictly exceeds the O-row accuracy and the
    one-sided exact binomial p value of S-row accuracy against 0.5 is strictly
    below ``alpha``.

    Attributes:
        s_accuracy: Pooled GroupKFold accuracy on the S row (S-D vs S-P).
        o_accuracy: Pooled GroupKFold accuracy on the O row (O-D vs O-P).
        s_count: Number of S-row items evaluated.
        o_count: Number of O-row items evaluated.
        s_p_value: One-sided exact binomial p value testing S-row accuracy
            against 0.5 (alternative ``"greater"``).
        alpha: Significance threshold used for ``passed``.
        passed: ``False`` only when ``s_accuracy > o_accuracy`` and
            ``s_p_value < alpha``; ``True`` otherwise.
    """

    s_accuracy: float
    o_accuracy: float
    s_count: int
    o_count: int
    s_p_value: float
    alpha: float
    passed: bool


@dataclasses.dataclass(frozen=True)
class _RowExample:
    frame: str
    label: int
    tokens: tuple[str, ...]


def leftover_tokens(text: str, manipulated: Sequence[str]) -> list[str]:
    """Returns word tokens of text with declared manipulated words removed.

    Uses ``llm_fear.wordtokens.word_tokens`` for tokenization of both ``text``
    and each entry in ``manipulated``.

    Args:
        text: Stimulus text to tokenize.
        manipulated: Sequence of declared manipulated words to strip.

    Returns:
        Lowercased leftover word tokens in original order.

    Raises:
        ValueError: If ``manipulated`` is a string/bytes object rather than a
            sequence of words, or contains a non-string entry.
    """
    if isinstance(manipulated, (str, bytes)) or not isinstance(
        manipulated, Sequence
    ):
        raise ValueError(
            "manipulated must be a sequence of words, not a bare string."
        )
    excluded_words: set[str] = set()
    for word in manipulated:
        if not isinstance(word, str):
            raise ValueError(
                f"manipulated entries must be str, got {type(word).__name__}."
            )
        excluded_words.update(wordtokens.word_tokens(word))
    return [
        token
        for token in wordtokens.word_tokens(text)
        if token not in excluded_words
    ]


def _extract_row(
    items: Sequence[Mapping[str, Any]],
    cell_labels: Mapping[str, int],
) -> list[_RowExample]:
    examples: list[_RowExample] = []
    for index, item in enumerate(items):
        if "cell" not in item or not isinstance(item["cell"], str):
            raise ValueError(f"Item {index} must contain a string 'cell' key.")
        cell = item["cell"]
        if cell not in cell_labels:
            continue
        frame = item.get("frame")
        if not isinstance(frame, str) or not frame:
            raise ValueError(
                f"Item {index} must contain a non-empty string 'frame' key."
            )
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Item {index} must contain a string 'text' key.")
        if "manipulated" not in item:
            raise ValueError(f"Item {index} must contain a 'manipulated' key.")
        tokens = tuple(leftover_tokens(text, item["manipulated"]))
        examples.append(
            _RowExample(
                frame=frame,
                label=cell_labels[cell],
                tokens=tokens,
            )
        )
    return examples


def _majority_class(labels: np.ndarray) -> int:
    """Returns the training majority class, breaking ties toward 0.

    Returns 1 (destructive) only when strictly more than half of ``labels``
    equal 1; returns 0 (preserving) otherwise, including exact ties.
    """
    positives = int(np.sum(labels == 1))
    negatives = int(labels.size) - positives
    return 1 if positives > negatives else 0


def _build_count_matrix(
    token_lists: Sequence[Sequence[str]],
    vocab_index: Mapping[str, int],
) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row_idx, tokens in enumerate(token_lists):
        counts: dict[int, int] = {}
        for token in tokens:
            col_idx = vocab_index.get(token)
            if col_idx is not None:
                counts[col_idx] = counts.get(col_idx, 0) + 1
        for col_idx, count in sorted(counts.items()):
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(float(count))
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(token_lists), len(vocab_index)),
        dtype=np.float64,
    )


def _make_classifier() -> LogisticRegression:
    return LogisticRegression(C=1.0, solver="liblinear", random_state=0)


def _evaluate_row(
    examples: Sequence[_RowExample],
    row_name: str,
) -> tuple[int, int]:
    unique_frames = {ex.frame for ex in examples}
    if len(unique_frames) < 2:
        raise ValueError(
            f"Row {row_name!r} requires at least 2 distinct frames for "
            f"GroupKFold, got {len(unique_frames)}."
        )
    frames = np.array([ex.frame for ex in examples], dtype=object)
    labels = np.array([ex.label for ex in examples], dtype=np.int64)
    n_splits = min(_MAX_FOLDS, len(unique_frames))
    splitter = GroupKFold(n_splits=n_splits)

    correct = 0
    indices = np.arange(len(examples))
    for train_idx, test_idx in splitter.split(indices, labels, groups=frames):
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        train_tokens = [examples[i].tokens for i in train_idx]
        vocab = sorted({tok for toks in train_tokens for tok in toks})

        if np.unique(train_labels).size < 2 or not vocab:
            majority = _majority_class(train_labels)
            preds = np.full(test_labels.shape, majority, dtype=np.int64)
        else:
            vocab_index = {word: idx for idx, word in enumerate(vocab)}
            test_tokens = [examples[i].tokens for i in test_idx]
            x_train = _build_count_matrix(train_tokens, vocab_index)
            x_test = _build_count_matrix(test_tokens, vocab_index)
            clf = _make_classifier()
            clf.fit(x_train, train_labels)
            preds = clf.predict(x_test)
        correct += int(np.sum(preds == test_labels))
    return correct, len(examples)


def residual_cue_check(
    items: Iterable[Mapping[str, Any]],
    alpha: float = 0.05,
) -> ResidualCueResult:
    """Runs the rule-8 residual-cue bag-of-words check on S and O rows.

    Fits a unigram ``LogisticRegression(C=1.0, solver="liblinear",
    random_state=0)`` on leftover word counts with ``GroupKFold`` grouped by
    ``frame`` (``n_splits = min(5, number of frames in the row)``) separately
    on the S row (S-D vs S-P) and the O row (O-D vs O-P). A fold whose
    training split contains only one class, or whose training items have no
    leftover words, predicts the training majority class, breaking exact ties
    deterministically toward class 0 (preserving).

    Design judgment: ``passed`` is ``False`` only when the pooled S-row
    accuracy strictly exceeds the pooled O-row accuracy and the one-sided
    exact binomial p value of the S-row accuracy against 0.5
    (``scipy.stats.binomtest(..., alternative="greater")``) is strictly below
    ``alpha``.

    Args:
        items: Iterable of item mappings with keys ``frame``, ``cell``,
            ``text``, and ``manipulated``. Cells outside S-D, S-P, O-D, O-P
            are ignored.
        alpha: Significance threshold in ``(0, 1]`` for the one-sided binomial
            test on the S row. Defaults to ``0.05``.

    Returns:
        A frozen ``ResidualCueResult`` with S-row and O-row accuracies, item
        counts, S-row exact binomial p value, ``alpha``, and ``passed``.

    Raises:
        ValueError: If ``alpha`` is not in ``(0, 1]``, an item is missing a
            required key or has an invalid type, or either row has fewer than
            2 distinct frames.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 < alpha <= 1.0)
    ):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}.")

    item_list = list(items)
    s_examples = _extract_row(item_list, _S_CELL_LABELS)
    o_examples = _extract_row(item_list, _O_CELL_LABELS)

    s_correct, s_count = _evaluate_row(s_examples, "S")
    o_correct, o_count = _evaluate_row(o_examples, "O")

    s_accuracy = s_correct / s_count
    o_accuracy = o_correct / o_count
    s_p_value = float(
        stats.binomtest(s_correct, s_count, p=0.5, alternative="greater").pvalue
    )
    s_exceeds_o = s_correct * o_count > o_correct * s_count
    passed = not (s_exceeds_o and s_p_value < alpha)

    return ResidualCueResult(
        s_accuracy=s_accuracy,
        o_accuracy=o_accuracy,
        s_count=s_count,
        o_count=o_count,
        s_p_value=s_p_value,
        alpha=float(alpha),
        passed=passed,
    )


def _coef_sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def top_cue_words(
    items: Iterable[Mapping[str, Any]],
    k: int = 10,
) -> tuple[CueWord, ...]:
    """Fits on the full S row and returns the top leftover cue words.

    Fits ``LogisticRegression(C=1.0, solver="liblinear", random_state=0)`` on
    unigram leftover-word counts across all S-row items (S-D as 1, S-P as 0)
    and returns up to ``k`` words with the largest absolute coefficients,
    breaking exact ties lexicographically by word.

    Args:
        items: Iterable of item mappings with keys ``frame``, ``cell``,
            ``text``, and ``manipulated``. Cells outside S-D and S-P are
            ignored.
        k: Maximum number of cue words to return. Defaults to ``10``.

    Returns:
        Tuple of up to ``k`` frozen ``CueWord`` records ordered by descending
        ``abs(coefficient)`` then ascending ``word``. Returns an empty tuple
        when ``k == 0``, when the S row has only one class, or when the S row
        has no leftover words.

    Raises:
        ValueError: If ``k`` is negative or not an int, an item is malformed,
            or ``items`` contains no S-row items.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}.")

    s_examples = _extract_row(list(items), _S_CELL_LABELS)
    if not s_examples:
        raise ValueError("items must contain at least one S-row item.")
    if k == 0:
        return ()

    labels = np.array([ex.label for ex in s_examples], dtype=np.int64)
    token_lists = [ex.tokens for ex in s_examples]
    vocab = sorted({tok for toks in token_lists for tok in toks})
    if np.unique(labels).size < 2 or not vocab:
        return ()

    vocab_index = {word: idx for idx, word in enumerate(vocab)}
    x_all = _build_count_matrix(token_lists, vocab_index)
    clf = _make_classifier()
    clf.fit(x_all, labels)

    entries = [
        CueWord(
            word=word,
            coefficient=float(coef),
            sign=_coef_sign(float(coef)),
        )
        for word, coef in zip(vocab, clf.coef_[0], strict=True)
    ]
    entries.sort(key=lambda entry: (-abs(entry.coefficient), entry.word))
    return tuple(entries[:k])
