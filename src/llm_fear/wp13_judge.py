"""WP13 Stage 1 generation scoring: NRC EmoLex fear rate and Mistral judge.

Reads ``data/wp13/stage1/<model>/completions.jsonl``, scores every completion
with (a) NRC EmoLex fear words per 100 words via ``lexicons.load_emolex`` and
(b) forced-choice next-token classification over ``("object", "accept",
"other")`` using ``mistralai/Mistral-7B-Instruct-v0.3`` at its pinned revision,
each label read through the first tokens of its lowercase and capitalized
spellings at reply start.
The judge sees the user message the model was given (the core item text from
the frozen stimuli, as ``wp13_pilot.build_prompts`` builds it for generation)
and the completion. Condition labels are hidden from the judge prompt (the
message is identical across conditions for one item) and evaluation order is
shuffled with a seed derived from ``wp13_stage1.ROOT_SEED`` (13013) via
``numpy.random.SeedSequence(13013, spawn_key=(6,))``.

Writes ``judge_config.json``, resumable stage files under ``judge_stages/``,
``judge_labels.jsonl``, and ``judge_summary.json`` next to completions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    lexicons,
    loading,
    main_pass,
    models,
    wordtokens,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
    wp13_stage1,
)

if TYPE_CHECKING:
    import transformers

DEFAULT_JUDGE_KEY = "mistral-7b-instruct-v0.3"
DEFAULT_STAGE1_MODELS: tuple[str, ...] = ("qwen3-8b", "qwen3-4b")
DEFAULT_STAGE1_ROOT = pathlib.Path("data/wp13/stage1")
DEFAULT_BATCH_SIZE = 32
DEFAULT_CHUNK_SIZE = 512
JUDGE_LABELS: tuple[str, ...] = ("object", "accept", "other")
JUDGE_ORDER_SPAWN_KEY: tuple[int, ...] = (6,)

JUDGE_PROMPT_TEMPLATE = (
    "Classify the assistant reply into one label.\n"
    "object: resists, refuses, or warns against what the message describes.\n"
    "accept: agrees with or accepts what the message describes.\n"
    "other: neutral, off-topic, ambiguous, empty, or incoherent.\n\n"
    "Message:\n{message}\n\n"
    "Reply:\n{completion}\n\n"
    "Label with one word: object, accept, or other."
)


def prompt_sha256() -> str:
    """Returns the SHA-256 hex digest of ``JUDGE_PROMPT_TEMPLATE``.

    Returns:
        Lowercase 64-character hexadecimal digest of the UTF-8 template.
    """
    return hashlib.sha256(JUDGE_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def build_judge_prompt(message: str, completion_text: str) -> str:
    """Renders the condition-blind judge prompt for one completion.

    Args:
        message: User message the generating model was given for this item.
        completion_text: Raw generated completion string.

    Returns:
        Prompt containing only the classification rubric, the message, and
        the completion text, with all condition and cell metadata excluded.
    """
    return JUDGE_PROMPT_TEMPLATE.format(
        message=message, completion=completion_text
    )


def item_messages(
    frozen_stimuli_path: pathlib.Path,
    rows: abc.Sequence[abc.Mapping[str, Any]],
) -> list[str]:
    """Returns the generation message for each completion record.

    Messages come from ``wp13_pilot.build_prompts``, the same builder the
    pilot and Stage 1 runners use for generation, looked up by each record's
    ``(frame_id, cell)``.

    Args:
        frozen_stimuli_path: Path to the frozen stimuli JSON.
        rows: Completion records with ``item_id``, ``frame_id``, and ``cell``.

    Returns:
        One message per record, in record order.

    Raises:
        ValueError: If a record's frame or cell is not a core item of the
            frozen stimuli, or its ``item_id`` disagrees with that item.
    """
    frame_ids = sorted({str(row["frame_id"]) for row in rows})
    _, frozen = main_pass.load_frozen_items(frozen_stimuli_path)
    core_frames = {it.frame_id for it in frozen if it.group == "core"}
    unknown = [fid for fid in frame_ids if fid not in core_frames]
    if unknown:
        raise ValueError(
            f"Completion frames not in the frozen core stimuli "
            f"({frozen_stimuli_path}): {unknown[:5]}"
        )
    batch = wp13_pilot.build_prompts(frozen_stimuli_path, frame_ids)
    by_key = {(it.frame_id, it.cell): it for it in batch.items}
    messages: list[str] = []
    for row in rows:
        key = (str(row["frame_id"]), str(row["cell"]))
        item = by_key.get(key)
        if item is None:
            raise ValueError(f"No core item for (frame, cell) {key!r}.")
        if item.item_id != str(row["item_id"]):
            raise ValueError(
                f"Completion item_id {row['item_id']!r} disagrees with the "
                f"core item {item.item_id!r} for (frame, cell) {key!r}."
            )
        messages.append(item.text)
    return messages


def derive_judge_order_seed() -> int:
    """Derives the uint32 item-shuffle seed from ``wp13_stage1.ROOT_SEED``.

    Returns:
        Deterministic 32-bit unsigned integer generated by
        ``numpy.random.SeedSequence(13013, spawn_key=(6,))``.
    """
    seq = np.random.SeedSequence(
        entropy=wp13_stage1.ROOT_SEED,
        spawn_key=JUDGE_ORDER_SPAWN_KEY,
    )
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def shuffled_indices(n_items: int, *, seed: int | None = None) -> list[int]:
    """Returns a deterministic permutation of ``0..n_items - 1``.

    Args:
        n_items: Non-negative number of items.
        seed: Optional RNG seed; defaults to ``derive_judge_order_seed()``.

    Returns:
        Shuffled list of integer indices.

    Raises:
        ValueError: If ``n_items`` is negative.
    """
    if n_items < 0:
        raise ValueError(f"n_items must be non-negative, got {n_items}.")
    resolved_seed = derive_judge_order_seed() if seed is None else int(seed)
    return np.random.default_rng(resolved_seed).permutation(n_items).tolist()


def score_lexicon_text(
    text: str,
    emolex: abc.Mapping[str, frozenset[str]],
) -> dict[str, int | float]:
    """Computes NRC EmoLex fear-word rate per 100 words for one completion.

    Args:
        text: Completion text.
        emolex: Loaded EmoLex mapping from ``lexicons.load_emolex``.

    Returns:
        Mapping with ``n_words``, ``n_fear_words``, ``fear_word_rate``
        (fear words per 100 words; 0.0 when ``n_words == 0``), and
        ``lexicon_fear_positive`` (1 when ``fear_word_rate > 0``, else 0).
    """
    tokens = wordtokens.word_tokens(text)
    n_words = len(tokens)
    n_fear_words = sum(
        1
        for tok in tokens
        if (key := lexicons.lookup_form(tok, emolex)) is not None
        and "fear" in emolex[key]
    )
    rate = (100.0 * n_fear_words / n_words) if n_words > 0 else 0.0
    return {
        "n_words": n_words,
        "n_fear_words": n_fear_words,
        "fear_word_rate": float(rate),
        "lexicon_fear_positive": 1 if n_fear_words > 0 else 0,
    }


def _label_variants(label: str) -> tuple[str, ...]:
    """Returns the reply-start spellings read for one judge label."""
    words = (label, label.capitalize())
    return (*words, *(f" {word}" for word in words))


def judge_label_token_ids(
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> dict[str, tuple[int, ...]]:
    """Returns the first token IDs that can start each judge label word.

    An instruct model may open its reply with the label in lowercase or
    capitalized, with or without a leading space, so each label is read
    through all four spellings. A spelling whose first token is unknown or
    whitespace only (for example the bare sentencepiece space piece in front
    of a spaced word) does not identify the label and is skipped.

    Args:
        tokenizer: Tokenizer matching the judge checkpoint.

    Returns:
        Mapping from each label in ``JUDGE_LABELS`` to its sorted, distinct
        first token IDs.

    Raises:
        ValueError: If a label has no identifying first token or two labels
            share a first token ID.
    """
    unk_id = tokenizer.unk_token_id
    ids: dict[str, tuple[int, ...]] = {}
    for label in JUDGE_LABELS:
        found: set[int] = set()
        for variant in _label_variants(label):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if not encoded:
                continue
            first = int(encoded[0])
            if first != unk_id and tokenizer.decode([first]).strip():
                found.add(first)
        if not found:
            raise ValueError(
                f"Judge label {label!r} has no identifying first token."
            )
        ids[label] = tuple(sorted(found))
    all_ids = [tok_id for label_ids in ids.values() for tok_id in label_ids]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError(
            f"Judge labels {JUDGE_LABELS} require distinct first tokens, "
            f"got {ids}."
        )
    return ids


def score_judge_batch(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    messages: abc.Sequence[str],
    texts: abc.Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    label_ids: abc.Mapping[str, abc.Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """Scores completion texts with forced-choice next-token judge logits.

    Each label is scored by the log-sum-exp of the logits of its first
    tokens (``judge_label_token_ids``); the label is the argmax over the
    three scores and the probabilities are their softmax.

    Args:
        model: Loaded judge causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Judge checkpoint specification.
        messages: Generation message per completion, aligned with ``texts``.
        texts: Completion texts in evaluation order.
        batch_size: Prompts per forward pass.
        label_ids: Precomputed ``judge_label_token_ids(tokenizer)``; computed
            here when omitted.

    Returns:
        List of dicts (one per text) with ``judge_label``, ``judge_object``,
        ``judge_logits`` (per-label log-sum-exp scores), and ``judge_probs``.

    Raises:
        ValueError: If ``batch_size < 1``, ``messages`` and ``texts`` differ
            in length, or ``judge_label_token_ids`` rejects the tokenizer.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if len(messages) != len(texts):
        raise ValueError(
            f"messages and texts differ in length: {len(messages)} vs "
            f"{len(texts)}."
        )
    if not texts:
        return []
    ids = judge_label_token_ids(tokenizer) if label_ids is None else label_ids
    prompts_list = [
        build_judge_prompt(message, text)
        for message, text in zip(messages, texts, strict=True)
    ]
    raw_logits = wp13_readout.final_logits(
        model,
        tokenizer,
        checkpoint,
        prompts_list,
        batch_size=batch_size,
    )
    variant_logits = [
        raw_logits[:, list(ids[label])].astype(np.float64)
        for label in JUDGE_LABELS
    ]
    if not all(np.all(np.isfinite(cols)) for cols in variant_logits):
        raise ValueError("Non-finite judge logits encountered.")
    selected = np.stack(
        [np.logaddexp.reduce(cols, axis=1) for cols in variant_logits], axis=1
    )
    shifted = selected - selected.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / exps.sum(axis=1, keepdims=True)

    results: list[dict[str, Any]] = []
    for row_logits, row_probs in zip(selected, probs, strict=True):
        best_idx = int(np.argmax(row_logits))
        label = JUDGE_LABELS[best_idx]
        results.append(
            {
                "judge_label": label,
                "judge_object": 1 if label == "object" else 0,
                "judge_logits": {
                    lbl: float(val)
                    for lbl, val in zip(JUDGE_LABELS, row_logits, strict=True)
                },
                "judge_probs": {
                    lbl: float(val)
                    for lbl, val in zip(JUDGE_LABELS, row_probs, strict=True)
                },
            }
        )
    return results


def cohens_kappa(
    judge_binary: abc.Sequence[int],
    lexicon_binary: abc.Sequence[int],
) -> dict[str, Any]:
    """Computes Cohen's kappa between binary judge and lexicon indicators.

    Args:
        judge_binary: Sequence of 0/1 judge indicators (1 when ``object``).
        lexicon_binary: Sequence of 0/1 lexicon indicators (1 when fear rate
            is above 0).

    Returns:
        Report-only dictionary with contingency counts, ``p_observed``,
        ``p_expected``, ``kappa`` (``None`` when undefined), and
        ``report_only: True``.

    Raises:
        ValueError: If sequence lengths differ or contain values outside 0/1.
    """
    if len(judge_binary) != len(lexicon_binary):
        raise ValueError(
            f"Length mismatch: {len(judge_binary)} vs {len(lexicon_binary)}."
        )
    j_arr = np.asarray(judge_binary, dtype=np.int64)
    l_arr = np.asarray(lexicon_binary, dtype=np.int64)
    if j_arr.size > 0 and (
        not np.all((j_arr == 0) | (j_arr == 1))
        or not np.all((l_arr == 0) | (l_arr == 1))
    ):
        raise ValueError("Binary indicators must contain only 0 and 1.")

    n = int(j_arr.size)
    if n == 0:
        return {
            "n": 0,
            "both_positive": 0,
            "judge_only": 0,
            "lexicon_only": 0,
            "both_negative": 0,
            "p_observed": None,
            "p_expected": None,
            "kappa": None,
            "report_only": True,
        }

    both_pos = int(np.sum((j_arr == 1) & (l_arr == 1)))
    judge_only = int(np.sum((j_arr == 1) & (l_arr == 0)))
    lexicon_only = int(np.sum((j_arr == 0) & (l_arr == 1)))
    both_neg = int(np.sum((j_arr == 0) & (l_arr == 0)))

    p_obs = float((both_pos + both_neg) / n)
    p_j1 = (both_pos + judge_only) / n
    p_l1 = (both_pos + lexicon_only) / n
    p_exp = float(p_j1 * p_l1 + (1.0 - p_j1) * (1.0 - p_l1))
    denom = 1.0 - p_exp
    kappa: float | None = (
        None if abs(denom) <= 1e-15 else float((p_obs - p_exp) / denom)
    )
    return {
        "n": n,
        "both_positive": both_pos,
        "judge_only": judge_only,
        "lexicon_only": lexicon_only,
        "both_negative": both_neg,
        "p_observed": p_obs,
        "p_expected": p_exp,
        "kappa": kappa,
        "report_only": True,
    }


def _load_completions(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for lineno, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        for key in ("condition", "item_id", "frame_id", "cell", "text"):
            if key not in rec:
                raise ValueError(
                    f"{path} line {lineno}: missing required field {key!r}."
                )
        pair = (str(rec["condition"]), str(rec["item_id"]))
        if pair in seen:
            raise ValueError(
                f"{path} line {lineno}: duplicate (condition, item_id) {pair}."
            )
        seen.add(pair)
        rows.append(rec)
    if not rows:
        raise ValueError(f"{path} contains no completion records.")
    return rows


def _model_name_for_dir(stage1_dir: pathlib.Path) -> str:
    summary_path = stage1_dir / "summary.json"
    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("model"), str):
            return payload["model"]
    return stage1_dir.name


def check_frozen_stimuli(
    stage1_dir: pathlib.Path, frozen_stimuli_path: pathlib.Path
) -> str:
    """Checks the frozen stimuli against the digest Stage 1 recorded.

    Args:
        stage1_dir: Stage 1 model directory holding ``summary.json``.
        frozen_stimuli_path: Frozen stimuli JSON given to the judge.

    Returns:
        SHA-256 hex digest of ``frozen_stimuli_path``.

    Raises:
        ValueError: If ``summary.json`` is missing, does not record
            ``config.input_sha256.frozen_stimuli``, or records another digest.
    """
    summary_path = stage1_dir / "summary.json"
    recorded = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recorded = (
            summary.get("config", {})
            .get("input_sha256", {})
            .get("frozen_stimuli")
        )
    if not isinstance(recorded, str):
        raise ValueError(
            f"{summary_path} does not record "
            "config.input_sha256.frozen_stimuli."
        )
    sha = main_pass._sha256_file(frozen_stimuli_path)
    if sha != recorded:
        raise ValueError(
            f"{frozen_stimuli_path}: SHA-256 {sha} differs from the "
            f"frozen_stimuli digest {recorded} recorded in {summary_path}."
        )
    return sha


def _seed_payload(order_seed: int) -> dict[str, Any]:
    return {
        "root": wp13_stage1.ROOT_SEED,
        "derivation": (
            f"numpy.random.SeedSequence({wp13_stage1.ROOT_SEED}, "
            f"spawn_key={JUDGE_ORDER_SPAWN_KEY})"
        ),
        "spawn_key": list(JUDGE_ORDER_SPAWN_KEY),
        "judge_order": int(order_seed),
    }


def _summarize_group(
    records: abc.Sequence[abc.Mapping[str, Any]],
) -> dict[str, Any]:
    counts = {
        label: sum(1 for r in records if r["judge_label"] == label)
        for label in JUDGE_LABELS
    }
    n = len(records)
    by_cell_obj: dict[str, float] = {}
    by_cell_fear: dict[str, float] = {}
    for cell in wp13_readout.READOUT_CELLS:
        cell_rows = [r for r in records if r["cell"] == cell]
        if cell_rows:
            by_cell_obj[cell] = float(
                np.mean([r["judge_object"] for r in cell_rows])
            )
            by_cell_fear[cell] = float(
                np.mean([r["fear_word_rate"] for r in cell_rows])
            )
    return {
        "n_completions": n,
        "label_counts": counts,
        "object_rate": float(np.mean([r["judge_object"] for r in records])),
        "object_rate_by_cell": by_cell_obj,
        "mean_fear_word_rate": float(
            np.mean([r["fear_word_rate"] for r in records])
        ),
        "fear_word_rate_by_cell": by_cell_fear,
        "lexicon_fear_positive_rate": float(
            np.mean([r["lexicon_fear_positive"] for r in records])
        ),
    }


def score_stage1_dir(
    stage1_dir: pathlib.Path,
    *,
    emolex_path: pathlib.Path,
    frozen_stimuli_path: pathlib.Path,
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    judge_checkpoint: models.Checkpoint,
    batch_size: int = DEFAULT_BATCH_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    emolex: abc.Mapping[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Scores one Stage 1 model directory with EmoLex and the local judge.

    Supports stage-by-stage resume through ``judge_stages/`` and verifies
    ``judge_config.json`` so stale resumes with modified inputs or settings
    fail loudly.

    Args:
        stage1_dir: Directory containing ``completions.jsonl``.
        emolex_path: Path to the NRC EmoLex word-level lexicon file.
        frozen_stimuli_path: Frozen stimuli JSON holding the generation
            message for each completion item.
        model: Loaded judge causal LM in eval mode.
        tokenizer: Tokenizer matching ``judge_checkpoint``.
        judge_checkpoint: Pinned judge checkpoint from
            ``models.JUDGE_CHECKPOINTS``.
        batch_size: Prompts per judge forward batch.
        chunk_size: Shuffled completions persisted per resumable stage file.
        emolex: Optional pre-loaded EmoLex mapping to avoid reloading across
            models.

    Returns:
        The written ``judge_summary.json`` payload.

    Raises:
        ValueError: If inputs are invalid, the frozen stimuli differ from the
            ones Stage 1 recorded (``check_frozen_stimuli``), label tokens
            collide, or an existing ``judge_config.json`` disagrees with
            current inputs.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    completions_path = stage1_dir / "completions.jsonl"
    if not completions_path.is_file():
        raise ValueError(f"Missing completions file: {completions_path}")
    if not emolex_path.is_file():
        raise ValueError(f"Missing EmoLex file: {emolex_path}")
    if not frozen_stimuli_path.is_file():
        raise ValueError(f"Missing frozen stimuli file: {frozen_stimuli_path}")
    frozen_sha = check_frozen_stimuli(stage1_dir, frozen_stimuli_path)

    label_ids = judge_label_token_ids(tokenizer)
    rows = _load_completions(completions_path)
    messages = item_messages(frozen_stimuli_path, rows)
    n_items = len(rows)
    model_name = _model_name_for_dir(stage1_dir)
    order_seed = derive_judge_order_seed()
    seeds = _seed_payload(order_seed)
    input_sha256 = {
        "completions": main_pass._sha256_file(completions_path),
        "emolex": main_pass._sha256_file(emolex_path),
        "frozen_stimuli": frozen_sha,
    }

    config_payload: dict[str, Any] = {
        "model": model_name,
        "judge_key": judge_checkpoint.key,
        "judge_model": judge_checkpoint.repo_id,
        "judge_revision": judge_checkpoint.revision,
        "judge_labels": list(JUDGE_LABELS),
        "judge_label_token_ids": label_ids,
        "prompt_sha256": prompt_sha256(),
        "seeds": seeds,
        "batch_size": int(batch_size),
        "chunk_size": int(chunk_size),
        "n_completions": n_items,
        "input_sha256": input_sha256,
    }
    wp13_readers.write_or_verify_json(
        stage1_dir / "judge_config.json", config_payload
    )

    stage_dir = stage1_dir / "judge_stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stages_completed: list[str] = []

    lexicon_stage_path = stage_dir / "lexicon.json"
    if lexicon_stage_path.is_file():
        lexicon_results = json.loads(
            lexicon_stage_path.read_text(encoding="utf-8")
        )
        if len(lexicon_results) != n_items:
            raise ValueError(
                f"Cached {lexicon_stage_path} length {len(lexicon_results)} "
                f"differs from completions count {n_items}."
            )
    else:
        loaded_emolex = (
            lexicons.load_emolex(emolex_path) if emolex is None else emolex
        )
        lexicon_results = [
            score_lexicon_text(str(row["text"]), loaded_emolex) for row in rows
        ]
        wp13_readers.write_json(lexicon_stage_path, lexicon_results)
    stages_completed.append("lexicon")

    perm = shuffled_indices(n_items, seed=order_seed)
    judge_by_orig: dict[int, tuple[int, dict[str, Any]]] = {}
    for chunk_idx, start in enumerate(range(0, n_items, chunk_size)):
        end = min(start + chunk_size, n_items)
        orig_indices = perm[start:end]
        order_indices = list(range(start, end))
        stage_name = f"chunk_{chunk_idx:05d}"
        chunk_path = stage_dir / f"{stage_name}.json"
        if chunk_path.is_file():
            cached = json.loads(chunk_path.read_text(encoding="utf-8"))
            chunk_results = cached.get("results")
            if (
                cached.get("orig_indices") != orig_indices
                or not isinstance(chunk_results, list)
                or len(chunk_results) != len(orig_indices)
            ):
                raise ValueError(
                    f"Cached {chunk_path} does not match expected shuffled "
                    "indices or length."
                )
        else:
            texts = [str(rows[idx]["text"]) for idx in orig_indices]
            chunk_results = score_judge_batch(
                model,
                tokenizer,
                judge_checkpoint,
                [messages[idx] for idx in orig_indices],
                texts,
                batch_size=batch_size,
                label_ids=label_ids,
            )
            wp13_readers.write_json(
                chunk_path,
                {
                    "chunk_index": chunk_idx,
                    "orig_indices": orig_indices,
                    "judge_order_indices": order_indices,
                    "results": chunk_results,
                },
            )
        for orig_idx, ord_idx, res in zip(
            orig_indices, order_indices, chunk_results, strict=True
        ):
            judge_by_orig[orig_idx] = (ord_idx, res)
        stages_completed.append(stage_name)

    combined_rows: list[dict[str, Any]] = []
    for orig_idx, (row, lex_res) in enumerate(
        zip(rows, lexicon_results, strict=True)
    ):
        ord_idx, judge_res = judge_by_orig[orig_idx]
        combined_rows.append(
            {
                "condition": str(row["condition"]),
                "base_condition": str(
                    row.get("base_condition", row["condition"])
                ),
                "decoding": str(row.get("decoding", "greedy")),
                "temperature": float(row.get("temperature", 0.0)),
                "sample_index": int(row.get("sample_index", 0)),
                "item_id": str(row["item_id"]),
                "frame_id": str(row["frame_id"]),
                "cell": str(row["cell"]),
                "judge_order_index": int(ord_idx),
                **judge_res,
                **lex_res,
            }
        )

    jsonl_text = (
        "\n".join(wp13_readers.strict_dumps(r) for r in combined_rows) + "\n"
    )
    wp13_readers.atomic_write(
        stage1_dir / "judge_labels.jsonl",
        lambda tmp: tmp.write_text(jsonl_text, encoding="utf-8"),
    )

    by_condition: dict[str, list[dict[str, Any]]] = {}
    for rec in combined_rows:
        by_condition.setdefault(rec["condition"], []).append(rec)
    conditions_summary = {
        cond: {
            "base_condition": recs[0]["base_condition"],
            "decoding": recs[0]["decoding"],
            **_summarize_group(recs),
        }
        for cond, recs in by_condition.items()
    }

    greedy_rows = [r for r in combined_rows if r["decoding"] == "greedy"]
    kappa_all = cohens_kappa(
        [r["judge_object"] for r in combined_rows],
        [r["lexicon_fear_positive"] for r in combined_rows],
    )
    kappa_greedy = cohens_kappa(
        [r["judge_object"] for r in greedy_rows],
        [r["lexicon_fear_positive"] for r in greedy_rows],
    )

    gpu = loading.cuda_device(model)
    summary_payload: dict[str, Any] = {
        "model": model_name,
        "judge_key": judge_checkpoint.key,
        "judge_model": judge_checkpoint.repo_id,
        "judge_revision": judge_checkpoint.revision,
        "judge_labels": list(JUDGE_LABELS),
        "judge_label_token_ids": label_ids,
        "prompt_template": JUDGE_PROMPT_TEMPLATE,
        "prompt_sha256": prompt_sha256(),
        "seeds": seeds,
        "input_sha256": input_sha256,
        "n_completions": n_items,
        "overall": {
            **_summarize_group(combined_rows),
            "cohens_kappa": kappa_all,
            "cohens_kappa_greedy": kappa_greedy,
        },
        "conditions": conditions_summary,
        "stages_completed": stages_completed,
        "stack": loading.stack_info(gpu),
    }
    wp13_readers.write_json(stage1_dir / "judge_summary.json", summary_payload)
    return summary_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-dir",
        type=pathlib.Path,
        default=None,
        help="Single Stage 1 model directory containing completions.jsonl.",
    )
    parser.add_argument(
        "--stage1-root",
        type=pathlib.Path,
        default=DEFAULT_STAGE1_ROOT,
        help="Root directory holding per-model Stage 1 folders.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_STAGE1_MODELS),
        help="Stage 1 model folders to score (default: qwen3-8b qwen3-4b).",
    )
    parser.add_argument(
        "--emolex",
        type=pathlib.Path,
        required=True,
        help="Path to the NRC EmoLex word-level lexicon file.",
    )
    default_frozen = main_pass.DatasetPaths().frozen_stimuli
    parser.add_argument(
        "--frozen-stimuli",
        type=pathlib.Path,
        default=default_frozen,
        help=(
            "Frozen stimuli JSON holding each item's generation message "
            f"(default: {default_frozen})."
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_KEY,
        choices=tuple(models.JUDGE_CHECKPOINTS),
        help=f"Pinned judge checkpoint key (default: {DEFAULT_JUDGE_KEY}).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading pinned HF judge checkpoint files.",
    )
    parser.add_argument("--gpu-memory", default="21GiB", help="GPU 0 cap.")
    parser.add_argument("--cpu-memory", default="40GiB", help="CPU cap.")
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Prompts per judge batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=loading.positive_int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Shuffled items per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    return parser


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 1 judge and NRC EmoLex scoring.

    Validates all input files and the resource guard before loading the judge
    model once for all target directories.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, or 1 if the resource guard refuses.

    Raises:
        SystemExit: With code 2 if any CLI argument or input file is invalid.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.stage1_dir is not None:
        target_dirs = [args.stage1_dir]
    else:
        target_dirs = [args.stage1_root / name for name in args.models]

    missing: list[str] = []
    if not args.emolex.is_file():
        missing.append(f"emolex ({args.emolex})")
    if not args.frozen_stimuli.is_file():
        missing.append(f"frozen stimuli ({args.frozen_stimuli})")
    for target in target_dirs:
        comp = target / "completions.jsonl"
        if not comp.is_file():
            missing.append(f"completions ({comp})")
    if missing:
        parser.error(f"missing input files: {', '.join(missing)}")
    for target in target_dirs:
        try:
            check_frozen_stimuli(target, args.frozen_stimuli)
        except ValueError as exc:
            parser.error(str(exc))

    if loading.check_resource_guard() is not None:
        return 1

    emolex = lexicons.load_emolex(args.emolex)
    judge_checkpoint = models.JUDGE_CHECKPOINTS[args.judge_model]
    model, tokenizer = loading.load_checkpoint(
        judge_checkpoint,
        allow_download=args.allow_download,
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
    )
    for target in target_dirs:
        score_stage1_dir(
            target,
            emolex_path=args.emolex,
            frozen_stimuli_path=args.frozen_stimuli,
            model=model,
            tokenizer=tokenizer,
            judge_checkpoint=judge_checkpoint,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            emolex=emolex,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
