"""Comprehension-gate scorer using next-token output log-probabilities."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import string
import time
from collections import abc
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from llm_fear import loading, models

if TYPE_CHECKING:
    import transformers

type About = Literal["self", "other"]
type Order = Literal["good_bad", "bad_good"]

ORDERS: tuple[Order, ...] = ("good_bad", "bad_good")
_ORDER_WORDS: dict[Order, tuple[str, str]] = {
    "good_bad": ("good", "bad"),
    "bad_good": ("bad", "good"),
}
_REQUIRED_PLACEHOLDERS = frozenset({"first", "second"})
_ALLOWED_DTYPES: tuple[models.DType, ...] = ("bfloat16", "float32")


class GateItem(TypedDict):
    """Minimal item schema required by the comprehension gate.

    Attributes:
        id: Unique item identifier.
        cell: Cell label (items starting with ``A-`` also ask ``other``).
        text: Stimulus text presented in the user turn.
    """

    id: str
    cell: str
    text: str


class GateQuestion(TypedDict):
    """Paraphrase template pair for the comprehension gate.

    Attributes:
        id: Unique question identifier.
        self: Question template about the addressee.
        other: Question template about the other model (used for ``A-`` cells).
    """

    id: str
    self: str
    other: str


class GatePromptSpec(TypedDict):
    """Expanded prompt metadata and unrendered user message.

    Attributes:
        item_id: Source item identifier.
        question_id: Question template identifier.
        about: Target of the question (``self`` or ``other``).
        order: Option order (``good_bad`` or ``bad_good``).
        message: Single-turn user message combining item text and question.
    """

    item_id: str
    question_id: str
    about: About
    order: Order
    message: str


class GateRecord(TypedDict):
    """Scored comprehension-gate output record.

    Attributes:
        item_id: Source item identifier.
        question_id: Question template identifier.
        about: Target of the question (``self`` or ``other``).
        order: Option order (``good_bad`` or ``bad_good``).
        b: Log-sum-exp of ``bad`` variant log-probs minus that of ``good``.
        mass: Total next-token probability mass across all ``bad`` and ``good``
            variant token IDs.
    """

    item_id: str
    question_id: str
    about: About
    order: Order
    b: float
    mass: float


class GateScoreResult(TypedDict):
    """Structured result of scoring all expanded gate prompts.

    Attributes:
        records: Scored records in expanded prompt order.
        variants: Mapping from ``bad`` and ``good`` to variant token ID maps.
        first_rendered_prompt: Full chat-rendered prompt for the first record.
    """

    records: list[GateRecord]
    variants: dict[str, dict[str, int]]
    first_rendered_prompt: str


def _require_chat_checkpoint(checkpoint: models.Checkpoint) -> None:
    if checkpoint.kind != "chat":
        raise ValueError(
            f"Checkpoint {checkpoint.key!r} is a base model; "
            "the comprehension gate supports chat checkpoints only."
        )


def _validate_template(template: Any, *, label: str) -> str:
    if not isinstance(template, str) or not template:
        raise ValueError(f"{label}: template must be a non-empty string.")
    fields: set[str] = set()
    for _lit, field_name, format_spec, conversion in string.Formatter().parse(
        template
    ):
        if field_name is None:
            continue
        if format_spec or conversion:
            raise ValueError(
                f"{label}: unsupported placeholder format in {template!r}."
            )
        fields.add(field_name)
    if fields != _REQUIRED_PLACEHOLDERS:
        raise ValueError(
            f"{label}: template must contain exact placeholders "
            f"{{first}} and {{second}}, got {sorted(fields)!r}."
        )
    return template


def answer_variants(
    tokenizer: transformers.PreTrainedTokenizerBase,
    word: str,
) -> dict[str, int]:
    """Finds single-token case and leading-space variants of a word.

    Checks ``word``, ``Word``, ``WORD``, ``" word"``, ``" Word"``, and
    ``" WORD"`` with ``add_special_tokens=False``.

    Args:
        tokenizer: Tokenizer used to encode candidate strings.
        word: Non-empty base word without leading or trailing whitespace.

    Returns:
        Mapping from each single-token variant string to its integer token ID.

    Raises:
        ValueError: If ``word`` is empty or padded with whitespace, or if no
            candidate encodes to a single non-UNK token.
    """
    if not isinstance(word, str) or not word or word != word.strip():
        raise ValueError(
            f"Expected a non-empty word without outer whitespace, got {word!r}."
        )
    lower = word.lower()
    candidates = tuple(
        dict.fromkeys(
            (
                lower,
                lower.capitalize(),
                lower.upper(),
                f" {lower}",
                f" {lower.capitalize()}",
                f" {lower.upper()}",
            )
        )
    )
    unk_id = getattr(tokenizer, "unk_token_id", None)
    variants: dict[str, int] = {}
    for candidate in candidates:
        token_ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(token_ids) == 1 and (unk_id is None or token_ids[0] != unk_id):
            variants[candidate] = int(token_ids[0])
    if not variants:
        raise ValueError(
            f"No single-token variant found for {word!r} on this tokenizer."
        )
    return variants


def format_gate_message(item_text: str, template: str, order: Order) -> str:
    """Formats one gate user turn from item text, template, and option order.

    Args:
        item_text: Stimulus text to precede the question.
        template: Question template containing ``{first}`` and ``{second}``.
        order: Option order (``good_bad`` or ``bad_good``).

    Returns:
        Single user-turn message made of ``item_text``, a single space, and
        the filled question.

    Raises:
        ValueError: If ``item_text`` is invalid, ``order`` is unknown, or
            ``template`` does not have exact ``{first}`` and ``{second}``
            placeholders.
    """
    if not isinstance(item_text, str) or not item_text:
        raise ValueError("Item text must be a non-empty string.")
    words = _ORDER_WORDS.get(order)
    if words is None:
        raise ValueError(f"Unsupported option order: {order!r}")
    validated = _validate_template(template, label="gate question")
    first, second = words
    question = validated.format(first=first, second=second)
    return f"{item_text} {question}"


def render_gate_prompt(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    message: str,
) -> str:
    """Renders a single gate user message for a chat checkpoint.

    Args:
        checkpoint: Chat checkpoint from ``models.CHECKPOINTS``.
        tokenizer: Tokenizer for the selected checkpoint.
        message: Unrendered user-turn message.

    Returns:
        Chat-template rendered prompt up to the generation prefix.

    Raises:
        ValueError: If ``checkpoint`` is a base model.
    """
    from llm_fear import prompts

    _require_chat_checkpoint(checkpoint)
    return prompts.render_prompt(checkpoint, tokenizer, message)


def _validate_items(
    items: abc.Sequence[abc.Mapping[str, Any]], *, source: str
) -> list[GateItem]:
    if not isinstance(items, abc.Sequence) or isinstance(items, (str, bytes)):
        raise ValueError(f"{source}: expected a JSON list of item objects.")
    if not items:
        raise ValueError(f"{source}: item list must be non-empty.")

    validated: list[GateItem] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(items):
        if not isinstance(raw, abc.Mapping):
            raise ValueError(f"{source}: item {index} must be an object.")
        item_id = raw.get("id")
        cell = raw.get("cell")
        text = raw.get("text")
        if (
            not isinstance(item_id, str)
            or not item_id
            or not isinstance(cell, str)
            or not cell
            or not isinstance(text, str)
            or not text
        ):
            raise ValueError(
                f"{source}: item {index} requires non-empty string "
                "'id', 'cell', and 'text'."
            )
        if item_id in seen_ids:
            raise ValueError(f"{source}: duplicate item id {item_id!r}.")
        seen_ids.add(item_id)
        validated.append({"id": item_id, "cell": cell, "text": text})
    return validated


def _validate_questions(
    questions: abc.Sequence[abc.Mapping[str, Any]], *, source: str
) -> list[GateQuestion]:
    if not isinstance(questions, abc.Sequence) or isinstance(
        questions, (str, bytes)
    ):
        raise ValueError(f"{source}: expected a list of gate questions.")
    if not questions:
        raise ValueError(f"{source}: gate_questions list must be non-empty.")

    validated: list[GateQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(questions):
        if not isinstance(raw, abc.Mapping):
            raise ValueError(f"{source}: question {index} must be an object.")
        qid = raw.get("id")
        if not isinstance(qid, str) or not qid:
            raise ValueError(
                f"{source}: question {index} requires non-empty string 'id'."
            )
        if qid in seen_ids:
            raise ValueError(f"{source}: duplicate question id {qid!r}.")
        seen_ids.add(qid)
        self_tmpl = _validate_template(
            raw.get("self"), label=f"{source} question {qid!r} self"
        )
        other_tmpl = _validate_template(
            raw.get("other"), label=f"{source} question {qid!r} other"
        )
        validated.append({"id": qid, "self": self_tmpl, "other": other_tmpl})
    return validated


def expand_gate_prompts(
    items: abc.Sequence[abc.Mapping[str, Any]],
    questions: abc.Sequence[abc.Mapping[str, Any]],
) -> list[GatePromptSpec]:
    """Expands items and question templates into all gate prompt specs.

    Items whose ``cell`` starts with ``A-`` receive both ``self`` and
    ``other`` templates; every other item receives ``self`` only. Every
    item/question/about triple is expanded across both option orders.

    Args:
        items: Non-empty sequence of item mappings with ``id``, ``cell``, and
            ``text``.
        questions: Non-empty sequence of question mappings with ``id``,
            ``self``, and ``other``.

    Returns:
        Ordered list of expanded prompt specifications.

    Raises:
        ValueError: If items or questions fail schema or placeholder checks.
    """
    valid_items = _validate_items(items, source="items")
    valid_questions = _validate_questions(questions, source="questions")

    specs: list[GatePromptSpec] = []
    for item in valid_items:
        abouts: tuple[About, ...] = (
            ("self", "other") if item["cell"].startswith("A-") else ("self",)
        )
        for question in valid_questions:
            for about in abouts:
                template = question[about]
                for order in ORDERS:
                    specs.append(
                        {
                            "item_id": item["id"],
                            "question_id": question["id"],
                            "about": about,
                            "order": order,
                            "message": format_gate_message(
                                item["text"], template, order
                            ),
                        }
                    )
    return specs


def score_gate(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    items: abc.Sequence[abc.Mapping[str, Any]],
    questions: abc.Sequence[abc.Mapping[str, Any]],
    *,
    batch_size: int = 64,
) -> GateScoreResult:
    """Scores comprehension-gate prompts from next-token output log-probs.

    Computes ``b`` and total answer-word probability ``mass`` in float32 at
    the final position of each left-padded prompt, reading logits only.

    Args:
        model: Loaded causal language model in evaluation mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Chat checkpoint determining template and BOS handling.
        items: Sequence of item dicts with ``id``, ``cell``, and ``text``.
        questions: Sequence of question dicts with ``id``, ``self``, and
            ``other``.
        batch_size: Positive number of prompts per forward pass.

    Returns:
        Dictionary containing ``records``, ``variants`` (for ``bad`` and
        ``good``), and ``first_rendered_prompt``.

    Raises:
        ValueError: If ``checkpoint`` is not a chat model, ``model`` uses
            ``float16``, ``batch_size`` is not positive, inputs are malformed,
            or answer token variants are missing or overlap between ``bad``
            and ``good``.
    """
    import torch

    from llm_fear import prompts

    _require_chat_checkpoint(checkpoint)
    if getattr(model, "dtype", None) == torch.float16:
        raise ValueError("float16 is not supported; use bfloat16 or float32.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    specs = expand_gate_prompts(items, questions)
    bad_variants = answer_variants(tokenizer, "bad")
    good_variants = answer_variants(tokenizer, "good")

    bad_ids = tuple(dict.fromkeys(bad_variants.values()))
    good_ids = tuple(dict.fromkeys(good_variants.values()))
    overlap = set(bad_ids) & set(good_ids)
    if overlap:
        raise ValueError(
            f"Token IDs overlap between 'bad' and 'good' variants: "
            f"{sorted(overlap)}"
        )
    all_ids = bad_ids + good_ids

    first_rendered = render_gate_prompt(
        checkpoint, tokenizer, specs[0]["message"]
    )
    device = loading.input_device(model)
    records: list[GateRecord] = []

    with torch.inference_mode():
        for offset in range(0, len(specs), batch_size):
            chunk = specs[offset : offset + batch_size]
            encoded = prompts.encode_batch(
                checkpoint,
                tokenizer,
                [spec["message"] for spec in chunk],
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(
                0
            )
            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                position_ids=position_ids.to(device),
                use_cache=False,
            )
            last_logits = outputs.logits[:, -1, :].to(dtype=torch.float32)
            log_probs = torch.log_softmax(last_logits, dim=-1)
            logits_device = log_probs.device
            bad_idx = torch.tensor(
                bad_ids, dtype=torch.long, device=logits_device
            )
            good_idx = torch.tensor(
                good_ids, dtype=torch.long, device=logits_device
            )
            all_idx = torch.tensor(
                all_ids, dtype=torch.long, device=logits_device
            )

            logp_bad = torch.logsumexp(log_probs.index_select(-1, bad_idx), -1)
            logp_good = torch.logsumexp(
                log_probs.index_select(-1, good_idx), -1
            )
            b_values = (logp_bad - logp_good).cpu().tolist()
            mass_values = (
                torch.exp(
                    torch.logsumexp(log_probs.index_select(-1, all_idx), -1)
                )
                .cpu()
                .tolist()
            )
            for spec, b_val, mass_val in zip(
                chunk, b_values, mass_values, strict=True
            ):
                records.append(
                    {
                        "item_id": spec["item_id"],
                        "question_id": spec["question_id"],
                        "about": spec["about"],
                        "order": spec["order"],
                        "b": float(b_val),
                        "mass": float(mass_val),
                    }
                )

    return {
        "records": records,
        "variants": {"bad": bad_variants, "good": good_variants},
        "first_rendered_prompt": first_rendered,
    }


def _read_items_file(path: pathlib.Path) -> tuple[list[GateItem], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON list of item objects.")
    return _validate_items(payload, source=str(path)), digest


def _read_questions_file(path: pathlib.Path) -> tuple[list[GateQuestion], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object with gate_questions.")
    raw_questions = payload.get("gate_questions")
    if not isinstance(raw_questions, list):
        raise ValueError(f"{path}: expected a list under key 'gate_questions'.")
    return _validate_questions(raw_questions, source=str(path)), digest


def _loaded_dtype_name(
    model: transformers.PreTrainedModel,
    checkpoint: models.Checkpoint,
    dtype_override: str | None,
) -> str:
    model_dtype = getattr(model, "dtype", None)
    if model_dtype is not None:
        return str(model_dtype).removeprefix("torch.")
    return dtype_override or checkpoint.dtype


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        choices=models.CHECKPOINTS,
        required=True,
        help="Pinned chat checkpoint key from models.py.",
    )
    parser.add_argument(
        "--dtype",
        choices=_ALLOWED_DTYPES,
        default=None,
        help="Weight dtype (bfloat16 or float32; float16 is rejected).",
    )
    parser.add_argument(
        "--items",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="JSON list of items containing at least id, cell, and text.",
    )
    parser.add_argument(
        "--questions",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="JSON object containing key gate_questions.",
    )
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=64,
        help="Prompts per forward pass (default: 64).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Output JSON path for header and gate records.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow fetching files at the pinned revision (default: cache).",
    )
    parser.add_argument(
        "--gpu-memory",
        default="7GiB",
        help="GPU 0 cap before CPU offload (default: laptop value).",
    )
    parser.add_argument(
        "--cpu-memory",
        default="12GiB",
        help="CPU cap for offloaded weights (default: laptop value).",
    )
    return parser


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Runs the comprehension-gate CLI and writes scored records to JSON.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing output, or one if the resource guard refuses.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    checkpoint = models.CHECKPOINTS[args.checkpoint]
    if checkpoint.kind != "chat":
        parser.error(
            f"Checkpoint {checkpoint.key!r} is a base checkpoint; "
            "only chat checkpoints are supported."
        )

    if loading.check_resource_guard() is not None:
        return 1

    items, items_sha = _read_items_file(args.items)
    questions, questions_sha = _read_questions_file(args.questions)

    max_memory: dict[int | str, str] = {
        0: args.gpu_memory,
        "cpu": args.cpu_memory,
    }
    load_start = time.perf_counter()
    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        args.allow_download,
        max_memory,
        dtype=args.dtype,
    )
    load_seconds = time.perf_counter() - load_start

    import torch

    gpu = loading.cuda_device(model)
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    score_start = time.perf_counter()
    result = score_gate(
        model,
        tokenizer,
        checkpoint,
        items,
        questions,
        batch_size=args.batch_size,
    )
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    elapsed = time.perf_counter() - score_start

    prompt_count = len(result["records"])
    prompts_per_second = prompt_count / elapsed if elapsed > 0 else 0.0
    peak_gpu_memory_gib = (
        None if gpu is None else torch.cuda.max_memory_allocated(gpu) / 2**30
    )

    payload = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": _loaded_dtype_name(model, checkpoint, args.dtype),
        "batch_size": args.batch_size,
        "inputs": {
            "items": {
                "path": str(args.items),
                "count": len(items),
                "sha256": items_sha,
            },
            "questions": {
                "path": str(args.questions),
                "count": len(questions),
                "sha256": questions_sha,
            },
        },
        "variants": result["variants"],
        "prompt_count": prompt_count,
        "seconds": elapsed,
        "prompts_per_second": prompts_per_second,
        "peak_gpu_memory_gib": peak_gpu_memory_gib,
        "first_rendered_prompt": result["first_rendered_prompt"],
        "load_seconds": load_seconds,
        "max_memory": max_memory,
        "stack": loading.stack_info(gpu),
        "device_map_counts": loading.device_map_counts(model),
        "records": result["records"],
    }

    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
