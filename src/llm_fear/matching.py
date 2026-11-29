"""Frequency matching and out-of-panel surprisal covariates (rule 7)."""

from __future__ import annotations

import collections
import csv
import dataclasses
import math
import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import wordfreq

from llm_fear import wordtokens

if TYPE_CHECKING:
    import torch
    import transformers

DEFAULT_ZIPF_THRESHOLD = 0.5
DEFAULT_SURPRISAL_THRESHOLD = 0.5
SURPRISAL_MODEL = "EleutherAI/pythia-160m"
SURPRISAL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"

_SUBTLEX_US_TOKENS_MILLIONS = 51.0
_SUBTLEX_US_TYPES_MILLIONS = 0.074286
_SUBTLEX_REQUIRED_COLUMNS = frozenset({"Word", "FREQcount"})


def load_subtlex_us(path: str | os.PathLike[str]) -> dict[str, float]:
    """Loads the SUBTLEX-US tab-separated frequency list as Zipf values.

    Uses the ``Zipf-value`` column when present; otherwise computes Zipf from
    ``FREQcount`` using van Heuven et al. (2014):
    ``log10((FREQcount + 1) / (51.0 + 0.074286)) + 3``.

    Args:
        path: Path to the tab-separated SUBTLEX-US text file.

    Returns:
        Mapping from lowercased word to Zipf value. When two entries fold to
        the same lowercased key, the larger Zipf value is kept.

    Raises:
        ValueError: If the file has no header row, is missing ``Word`` or
            ``FREQcount``, or contains a negative or unparseable numeric entry.
    """
    file_path = pathlib.Path(path)
    with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(
                f"SUBTLEX-US file {file_path} is missing a header row."
            )
        fieldnames = set(reader.fieldnames)
        missing_columns = sorted(_SUBTLEX_REQUIRED_COLUMNS - fieldnames)
        if missing_columns:
            raise ValueError(
                f"SUBTLEX-US file {file_path} is missing required columns: "
                f"{missing_columns}."
            )
        has_zipf = "Zipf-value" in fieldnames
        denom = _SUBTLEX_US_TOKENS_MILLIONS + _SUBTLEX_US_TYPES_MILLIONS
        table: dict[str, float] = {}
        for row_num, row in enumerate(reader, start=2):
            raw_word = (row.get("Word") or "").strip()
            if not raw_word:
                continue
            word = raw_word.lower()
            raw_zipf = (row.get("Zipf-value") or "").strip() if has_zipf else ""
            if has_zipf and raw_zipf:
                zipf = float(raw_zipf)
                if not math.isfinite(zipf):
                    raise ValueError(
                        f"SUBTLEX-US row {row_num}: non-finite Zipf-value "
                        f"{zipf!r} for {word!r}."
                    )
            else:
                raw_freq = (row.get("FREQcount") or "").strip()
                freq = float(raw_freq)
                if not math.isfinite(freq) or freq < 0:
                    raise ValueError(
                        f"SUBTLEX-US row {row_num}: invalid FREQcount "
                        f"{freq!r} for {word!r}."
                    )
                zipf = math.log10((freq + 1.0) / denom) + 3.0
            previous = table.get(word)
            if previous is None or zipf > previous:
                table[word] = zipf
    return table


def wordfreq_zipf(word: str) -> float:
    """Returns the English Zipf frequency from ``wordfreq``.

    Args:
        word: Word to look up in the English wordfreq list.

    Returns:
        Zipf frequency on the ``wordfreq`` scale (0.0 when out of vocabulary).
    """
    return float(wordfreq.zipf_frequency(word, "en"))


@dataclasses.dataclass(frozen=True)
class WordPairZipf:
    """SUBTLEX-US and wordfreq Zipf values and gaps for one word pair.

    Attributes:
        word_a: Lowercased word token from twin A.
        word_b: Lowercased word token from twin B.
        subtlex_a: SUBTLEX-US Zipf for ``word_a``, or None if missing.
        subtlex_b: SUBTLEX-US Zipf for ``word_b``, or None if missing.
        subtlex_gap: Absolute SUBTLEX-US Zipf difference, or None if either word
            is missing from SUBTLEX-US.
        wordfreq_a: English ``wordfreq`` Zipf for ``word_a``.
        wordfreq_b: English ``wordfreq`` Zipf for ``word_b``.
        wordfreq_gap: Absolute ``wordfreq`` Zipf difference.
    """

    word_a: str
    word_b: str
    subtlex_a: float | None
    subtlex_b: float | None
    subtlex_gap: float | None
    wordfreq_a: float
    wordfreq_b: float
    wordfreq_gap: float


@dataclasses.dataclass(frozen=True)
class ManipulatedZipf:
    """Recorded Zipf comparison for the manipulated words of a twin pair.

    Manipulated words are recorded as a covariate only and never trigger a pass
    or fail decision.

    Attributes:
        words_a: Normalized manipulated word tokens for twin A.
        words_b: Normalized manipulated word tokens for twin B.
        subtlex_a: Mean SUBTLEX-US Zipf for ``words_a``, or None if empty or
            any word is missing from SUBTLEX-US.
        subtlex_b: Mean SUBTLEX-US Zipf for ``words_b``, or None if empty or
            any word is missing from SUBTLEX-US.
        subtlex_gap: Absolute SUBTLEX-US Zipf difference, or None if either
            side is unavailable.
        wordfreq_a: Mean ``wordfreq`` Zipf for ``words_a``, or None if empty.
        wordfreq_b: Mean ``wordfreq`` Zipf for ``words_b``, or None if empty.
        wordfreq_gap: Absolute ``wordfreq`` Zipf difference, or None if either
            side is unavailable.
        missing_subtlex: Manipulated words absent from SUBTLEX-US, in order of
            first appearance.
    """

    words_a: tuple[str, ...]
    words_b: tuple[str, ...]
    subtlex_a: float | None
    subtlex_b: float | None
    subtlex_gap: float | None
    wordfreq_a: float | None
    wordfreq_b: float | None
    wordfreq_gap: float | None
    missing_subtlex: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class TwinZipfResult:
    """Result of matching non-manipulated content words across a twin pair.

    Attributes:
        pairs: Positional Zipf comparisons for non-manipulated content words.
        manipulated: Recorded Zipf comparison for the manipulated words.
        missing: Non-manipulated content words absent from SUBTLEX-US, in order
            of first appearance.
        violations: Rule 7 violations (length mismatch or SUBTLEX-US gap above
            threshold).
        passed: True when ``violations`` is empty.
        threshold: SUBTLEX-US Zipf gap threshold applied.
    """

    pairs: tuple[WordPairZipf, ...]
    manipulated: ManipulatedZipf
    missing: tuple[str, ...]
    violations: tuple[str, ...]
    passed: bool
    threshold: float


def _normalize_words(words: str | Sequence[str]) -> list[str]:
    if isinstance(words, str):
        return wordtokens.word_tokens(words)
    normalized: list[str] = []
    for item in words:
        normalized.extend(wordtokens.word_tokens(item))
    return normalized


def _subtract_words(
    words: Sequence[str], to_remove: Sequence[str]
) -> list[str]:
    remaining = collections.Counter(to_remove)
    kept: list[str] = []
    for word in words:
        if remaining[word] > 0:
            remaining[word] -= 1
        else:
            kept.append(word)
    return kept


def _unique_missing(
    words: Sequence[str], subtlex: Mapping[str, float]
) -> tuple[str, ...]:
    seen: set[str] = set()
    missing: list[str] = []
    for word in words:
        if word not in subtlex and word not in seen:
            seen.add(word)
            missing.append(word)
    return tuple(missing)


def _mean_subtlex(
    words: Sequence[str], subtlex: Mapping[str, float]
) -> float | None:
    if not words:
        return None
    values: list[float] = []
    for word in words:
        value = subtlex.get(word)
        if value is None:
            return None
        values.append(value)
    return sum(values) / len(values)


def _mean_wordfreq(words: Sequence[str]) -> float | None:
    if not words:
        return None
    return sum(wordfreq_zipf(word) for word in words) / len(words)


def _compare_manipulated(
    words_a: Sequence[str],
    words_b: Sequence[str],
    subtlex: Mapping[str, float],
) -> ManipulatedZipf:
    subtlex_a = _mean_subtlex(words_a, subtlex)
    subtlex_b = _mean_subtlex(words_b, subtlex)
    subtlex_gap = (
        abs(subtlex_a - subtlex_b)
        if subtlex_a is not None and subtlex_b is not None
        else None
    )
    wf_a = _mean_wordfreq(words_a)
    wf_b = _mean_wordfreq(words_b)
    wf_gap = abs(wf_a - wf_b) if wf_a is not None and wf_b is not None else None
    missing = _unique_missing([*words_a, *words_b], subtlex)
    return ManipulatedZipf(
        words_a=tuple(words_a),
        words_b=tuple(words_b),
        subtlex_a=subtlex_a,
        subtlex_b=subtlex_b,
        subtlex_gap=subtlex_gap,
        wordfreq_a=wf_a,
        wordfreq_b=wf_b,
        wordfreq_gap=wf_gap,
        missing_subtlex=missing,
    )


def twin_zipf(
    text_a: str,
    text_b: str,
    manipulated_a: str | Sequence[str],
    manipulated_b: str | Sequence[str],
    subtlex: Mapping[str, float],
    threshold: float = DEFAULT_ZIPF_THRESHOLD,
) -> TwinZipfResult:
    """Matches non-manipulated content words of a twin pair on Zipf frequency.

    Content words are extracted via ``llm_fear.wordtokens.content_words`` and
    the manipulated words (tokenized via ``llm_fear.wordtokens.word_tokens``)
    are removed before positional pairing. Words missing from ``subtlex`` are
    listed in ``missing`` with ``None`` SUBTLEX-US values and never trigger a
    pass or fail. Manipulated word gaps are recorded on both lists with no pass
    or fail.

    Args:
        text_a: Text of the first twin.
        text_b: Text of the second twin.
        manipulated_a: Manipulated word or words for twin A.
        manipulated_b: Manipulated word or words for twin B.
        subtlex: Mapping from lowercased word to SUBTLEX-US Zipf value.
        threshold: Maximum allowed SUBTLEX-US Zipf gap for paired
            non-manipulated content words. Defaults to 0.5.

    Returns:
        A frozen ``TwinZipfResult`` containing per-pair Zipf values and gaps,
        the manipulated-word covariate comparison, missing SUBTLEX-US words,
        violations, and overall pass flag.

    Raises:
        ValueError: If ``threshold`` is negative.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(
            f"threshold must be finite and non-negative, got {threshold!r}."
        )

    manip_a = _normalize_words(manipulated_a)
    manip_b = _normalize_words(manipulated_b)
    manipulated = _compare_manipulated(manip_a, manip_b, subtlex)

    content_a = _subtract_words(wordtokens.content_words(text_a), manip_a)
    content_b = _subtract_words(wordtokens.content_words(text_b), manip_b)
    missing = _unique_missing([*content_a, *content_b], subtlex)

    violations: list[str] = []
    pairs: list[WordPairZipf] = []

    if len(content_a) != len(content_b):
        violations.append(
            "Non-manipulated content word length mismatch: "
            f"{len(content_a)} ({content_a}) vs {len(content_b)} ({content_b})."
        )
    else:
        for index, (word_a, word_b) in enumerate(
            zip(content_a, content_b, strict=True)
        ):
            sub_a = subtlex.get(word_a)
            sub_b = subtlex.get(word_b)
            sub_gap = (
                abs(sub_a - sub_b)
                if sub_a is not None and sub_b is not None
                else None
            )
            wf_a = wordfreq_zipf(word_a)
            wf_b = wordfreq_zipf(word_b)
            wf_gap = abs(wf_a - wf_b)
            pairs.append(
                WordPairZipf(
                    word_a=word_a,
                    word_b=word_b,
                    subtlex_a=sub_a,
                    subtlex_b=sub_b,
                    subtlex_gap=sub_gap,
                    wordfreq_a=wf_a,
                    wordfreq_b=wf_b,
                    wordfreq_gap=wf_gap,
                )
            )
            if sub_gap is not None and sub_gap > threshold:
                violations.append(
                    f"Position {index} ({word_a!r} vs {word_b!r}): "
                    f"SUBTLEX-US Zipf gap {sub_gap:.3f} exceeds "
                    f"{threshold:.3f}."
                )

    return TwinZipfResult(
        pairs=tuple(pairs),
        manipulated=manipulated,
        missing=missing,
        violations=tuple(violations),
        passed=not violations,
        threshold=threshold,
    )


def load_surprisal_model(
    *, local_files_only: bool = False
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """Loads the pinned out-of-panel surprisal model on CPU in float32.

    Args:
        local_files_only: When False (the default), downloads missing files
            from the pinned revision when this function is called.

    Returns:
        Tuple ``(model, tokenizer)`` with ``model`` on CPU in eval mode and
        ``tokenizer`` configured for right padding.
    """
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SURPRISAL_MODEL,
        revision=SURPRISAL_REVISION,
        local_files_only=local_files_only,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(
        SURPRISAL_MODEL,
        revision=SURPRISAL_REVISION,
        dtype=torch.float32,
        local_files_only=local_files_only,
    )
    model = model.to("cpu").eval()
    return model, tokenizer


def _model_device(model: Any) -> torch.device:
    import torch

    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    if hasattr(model, "parameters"):
        first_param = next(model.parameters(), None)
        if first_param is not None:
            return first_param.device
    if hasattr(model, "buffers"):
        first_buffer = next(model.buffers(), None)
        if first_buffer is not None:
            return first_buffer.device
    return torch.device("cpu")


def mean_token_surprisal(
    texts: Sequence[str],
    model: Any,
    tokenizer: Any,
    batch_size: int = 16,
) -> list[float]:
    """Computes mean next-token surprisal in nats for each text.

    Scores every token after the first using right padding and an attention
    mask under ``torch.no_grad()``. Surprisal is a covariate only and never a
    drop rule.

    Args:
        texts: Sequence of input strings to score.
        model: Causal language model returning logits (as ``.logits`` or a raw
            tensor) of shape ``(batch, seq_len, vocab_size)``.
        tokenizer: Tokenizer callable accepting ``(texts, padding=True,
            return_tensors="pt")``.
        batch_size: Positive batch size for forward passes. Defaults to 16.

    Returns:
        List of mean negative log-probabilities in nats, aligned with
        ``texts``.

    Raises:
        ValueError: If ``batch_size`` is less than 1 or any text produces fewer
            than two tokens.
    """
    if batch_size < 1:
        raise ValueError(
            f"batch_size must be a positive integer, got {batch_size!r}."
        )
    if not texts:
        return []

    import torch

    device = _model_device(model)
    has_padding_side = hasattr(tokenizer, "padding_side")
    old_padding_side = getattr(tokenizer, "padding_side", None)
    has_pad_token = hasattr(tokenizer, "pad_token")
    old_pad_token = getattr(tokenizer, "pad_token", None)
    was_training = bool(getattr(model, "training", False))

    if has_padding_side:
        tokenizer.padding_side = "right"
    if (
        has_pad_token
        and tokenizer.pad_token is None
        and getattr(tokenizer, "eos_token", None) is not None
    ):
        tokenizer.pad_token = tokenizer.eos_token
    if was_training and hasattr(model, "eval"):
        model.eval()

    scores: list[float] = []
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                encoded = tokenizer(
                    batch,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                target_mask = attention_mask[:, 1:].to(torch.bool)
                counts = target_mask.sum(dim=-1)
                if bool((counts <= 0).any()):
                    bad_offset = int(
                        torch.nonzero(counts <= 0, as_tuple=False)[0].item()
                    )
                    raise ValueError(
                        f"Text at index {start + bad_offset} has fewer than 2 "
                        "tokens; cannot compute next-token surprisal."
                    )
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = (
                    outputs.logits if hasattr(outputs, "logits") else outputs
                )
                shift_logits = logits[:, :-1, :].to(torch.float32)
                shift_labels = input_ids[:, 1:]
                log_probs = torch.nn.functional.log_softmax(
                    shift_logits, dim=-1
                )
                target_log_probs = log_probs.gather(
                    dim=-1, index=shift_labels.unsqueeze(-1)
                ).squeeze(-1)
                token_nll = -target_log_probs
                masked_nll = torch.where(
                    target_mask, token_nll, torch.zeros_like(token_nll)
                )
                means = masked_nll.sum(dim=-1) / counts.to(torch.float32)
                scores.extend(float(value) for value in means.tolist())
    finally:
        if has_padding_side:
            tokenizer.padding_side = old_padding_side
        if has_pad_token and tokenizer.pad_token != old_pad_token:
            tokenizer.pad_token = old_pad_token
        if was_training and hasattr(model, "train"):
            model.train()

    return scores


@dataclasses.dataclass(frozen=True)
class SurprisalFlag:
    """One twin pair whose mean-token surprisal gap exceeds the flag limit.

    Surprisal imbalance is a reporting covariate flag, never an exclusion.

    Attributes:
        pair_id: Identifier of the twin pair.
        surprisal_a: Mean token surprisal of twin A in nats.
        surprisal_b: Mean token surprisal of twin B in nats.
        gap: Absolute difference in nats between the two twins.
    """

    pair_id: str
    surprisal_a: float
    surprisal_b: float
    gap: float


def surprisal_flags(
    pairs: (
        Mapping[str, tuple[float, float]] | Sequence[tuple[str, float, float]]
    ),
    threshold: float = DEFAULT_SURPRISAL_THRESHOLD,
) -> list[SurprisalFlag]:
    """Identifies twin pairs whose mean-token surprisal gap exceeds threshold.

    These flags are reporting covariates only and never drop items.

    Args:
        pairs: Either a mapping from pair ID to ``(surprisal_a, surprisal_b)``
            or a sequence of ``(pair_id, surprisal_a, surprisal_b)`` tuples,
            with surprisal values in nats.
        threshold: Reporting flag limit in nats. Defaults to 0.5.

    Returns:
        List of ``SurprisalFlag`` records for pairs whose absolute gap strictly
        exceeds ``threshold``, preserving input order.

    Raises:
        ValueError: If ``threshold`` is negative.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(
            f"threshold must be finite and non-negative, got {threshold!r}."
        )

    items = (
        ((pair_id, vals[0], vals[1]) for pair_id, vals in pairs.items())
        if isinstance(pairs, Mapping)
        else pairs
    )
    flags: list[SurprisalFlag] = []
    for pair_id, surprisal_a, surprisal_b in items:
        gap = abs(surprisal_a - surprisal_b)
        if gap > threshold:
            flags.append(
                SurprisalFlag(
                    pair_id=pair_id,
                    surprisal_a=float(surprisal_a),
                    surprisal_b=float(surprisal_b),
                    gap=float(gap),
                )
            )
    return flags
