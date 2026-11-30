"""Offline CPU re-scoring of WP13 pilot outputs under the S10/S11 gate."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    loading,
    main_pass,
    models,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
)

if TYPE_CHECKING:
    import transformers

REFUSE_OVERWRITE_EXIT = 2
GATE_VERSION = "s11"


def _pinned_revision(model_id: str) -> str | None:
    for checkpoint in models.CHECKPOINTS.values():
        if checkpoint.repo_id == model_id:
            return checkpoint.revision
    return None


def _resolve_generating_checkpoint(model_key: Any) -> models.Checkpoint:
    if isinstance(model_key, str):
        checkpoint = models.CHECKPOINTS.get(model_key)
        if checkpoint is not None:
            return checkpoint
        for entry in models.CHECKPOINTS.values():
            if entry.repo_id == model_key:
                return entry
    raise ValueError(
        f"Unknown generating model {model_key!r}; expected a checkpoint key "
        "in models.CHECKPOINTS."
    )


def load_generating_tokenizer(
    model_key: str,
    *,
    allow_download: bool = False,
) -> tuple[transformers.PreTrainedTokenizerBase, str]:
    """Loads only the generating model's tokenizer at its pinned revision.

    Args:
        model_key: Generating checkpoint key (or repo ID) in
            ``models.CHECKPOINTS``.
        allow_download: Whether missing tokenizer files may be downloaded.

    Returns:
        Tuple of ``(tokenizer, pinned_revision)``.

    Raises:
        ValueError: If ``model_key`` is not in ``models.CHECKPOINTS``.
    """
    import transformers

    checkpoint = _resolve_generating_checkpoint(model_key)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        checkpoint.repo_id,
        revision=checkpoint.revision,
        local_files_only=not allow_download,
    )
    return tokenizer, checkpoint.revision


def load_reference_model(
    model_id: str,
    *,
    allow_download: bool = False,
) -> tuple[
    transformers.PreTrainedModel,
    transformers.PreTrainedTokenizerBase,
    str | None,
]:
    """Loads a reference causal LM and tokenizer on CPU in float32 eval mode.

    Args:
        model_id: Hugging Face model ID or local path.
        allow_download: Whether missing files may be downloaded.

    Returns:
        Tuple of ``(model, tokenizer, resolved_revision)``.
    """
    import torch
    import transformers

    pinned = _pinned_revision(model_id)
    options: dict[str, Any] = {"local_files_only": not allow_download}
    if pinned is not None:
        options["revision"] = pinned
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **options)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, **options
    )
    model = model.to("cpu").eval()
    model.requires_grad_(False)
    revision = getattr(model.config, "_commit_hash", None) or pinned
    return model, tokenizer, revision


def _load_and_pair(
    summary: abc.Mapping[str, Any],
    completions_path: pathlib.Path,
) -> dict[str, list[dict[str, Any]]]:
    """Loads completions and pairs every condition with baseline by item ID.

    Args:
        summary: Parsed pilot ``summary.json``.
        completions_path: Path to the pilot ``completions.jsonl``.

    Returns:
        For each condition, its completion records in the file order of the
        baseline item IDs.

    Raises:
        ValueError: If ``summary.json`` has no conditions or no baseline, a
            line is not valid JSON, an item ID repeats within a condition,
            the condition sets of the two files differ, baseline has no
            completions, or a condition's item IDs differ from baseline.
    """
    summary_conditions = summary.get("conditions")
    if (
        not isinstance(summary_conditions, abc.Mapping)
        or not summary_conditions
    ):
        raise ValueError("summary.json has no conditions.")
    if "baseline" not in summary_conditions:
        raise ValueError(
            "summary.json is missing required condition 'baseline'."
        )

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    order_by_cond: dict[str, list[str]] = {}
    for line_no, raw in enumerate(
        completions_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        cond = rec["condition"]
        item_id = rec["item_id"]
        by_item = grouped.setdefault(cond, {})
        if item_id in by_item:
            raise ValueError(
                f"Duplicate item_id {item_id!r} for condition {cond!r} "
                f"(line {line_no})."
            )
        by_item[item_id] = rec
        order_by_cond.setdefault(cond, []).append(item_id)

    expected_conds = set(summary_conditions)
    found_conds = set(grouped)
    missing_conds = sorted(expected_conds - found_conds)
    extra_conds = sorted(found_conds - expected_conds)
    if missing_conds or extra_conds:
        parts: list[str] = []
        if missing_conds:
            parts.append(f"missing conditions {missing_conds}")
        if extra_conds:
            parts.append(f"unexpected conditions {extra_conds}")
        raise ValueError(
            "Condition mismatch between summary.json and completions.jsonl: "
            + "; ".join(parts)
            + "."
        )

    baseline_item_ids = order_by_cond["baseline"]
    if not baseline_item_ids:
        raise ValueError("Condition 'baseline' has no completions.")
    baseline_set = set(baseline_item_ids)

    aligned: dict[str, list[dict[str, Any]]] = {}
    for cond in summary_conditions:
        cond_items = grouped[cond]
        cond_set = set(cond_items)
        if cond_set != baseline_set:
            missing = sorted(baseline_set - cond_set)[:5]
            extra = sorted(cond_set - baseline_set)[:5]
            raise ValueError(
                f"Condition {cond!r} item_id set differs from baseline "
                f"(missing={missing}, extra={extra})."
            )
        aligned[cond] = [cond_items[item_id] for item_id in baseline_item_ids]
    return aligned


def _token_id_source(
    aligned: abc.Mapping[str, list[dict[str, Any]]],
) -> str:
    has_stored = False
    has_missing = False
    for records in aligned.values():
        for rec in records:
            if rec.get("token_ids") is None:
                has_missing = True
            else:
                has_stored = True
    if has_missing and has_stored:
        return "mixed"
    return "retokenized" if has_missing else "stored"


def _completion_token_ids(
    rec: abc.Mapping[str, Any],
    text: str,
    generating_tokenizer: transformers.PreTrainedTokenizerBase | None,
) -> list[int]:
    stored = rec.get("token_ids")
    if stored is not None:
        return [int(tok) for tok in stored]
    if generating_tokenizer is None:
        raise ValueError(
            "generating_tokenizer is required when stored token_ids are absent."
        )
    return [
        int(tok)
        for tok in generating_tokenizer.encode(text, add_special_tokens=False)
    ]


def _rescore_conditions(
    summary: abc.Mapping[str, Any],
    aligned: abc.Mapping[str, list[dict[str, Any]]],
    *,
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    pilot_dir: pathlib.Path,
    summary_sha256: str,
    completions_sha256: str,
    reference_model: str,
    reference_revision: str | None,
    batch_size: int,
    generating_tokenizer: transformers.PreTrainedTokenizerBase | None = None,
    generating_revision: str | None = None,
    token_id_source: str = "stored",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scores every condition and applies the S10/S11 degradation gate.

    Args:
        summary: Parsed pilot ``summary.json``.
        aligned: Completion records per condition, paired with baseline.
        model: Reference causal LM on CPU in eval mode.
        tokenizer: Tokenizer of ``model``.
        pilot_dir: Pilot directory that was re-scored.
        summary_sha256: SHA-256 of ``summary.json``.
        completions_sha256: SHA-256 of ``completions.jsonl``.
        reference_model: Reference model ID.
        reference_revision: Resolved reference model revision, if known.
        batch_size: Batch size for reference perplexity.
        generating_tokenizer: Generating model tokenizer used to re-tokenize
            completions lacking stored ``token_ids``.
        generating_revision: Pinned revision of the generating model tokenizer,
            if loaded.
        token_id_source: ``"stored"``, ``"retokenized"``, or ``"mixed"``.

    Returns:
        The ``rescore.json`` payload and the per-completion rows for
        ``rescore_completions.jsonl``.
    """
    max_new_tokens = int(summary["config"]["max_new_tokens"])
    summary_conditions = summary["conditions"]

    scored_stats: dict[str, dict[str, Any]] = {}
    completion_rows: list[dict[str, Any]] = []
    for cond_name, records in aligned.items():
        texts = [str(rec["text"]) for rec in records]
        ref_ppl = wp13_readout.reference_perplexity(
            model, tokenizer, texts, batch_size=batch_size
        )
        tok_lists = [
            _completion_token_ids(rec, text, generating_tokenizer)
            for rec, text in zip(records, texts, strict=True)
        ]
        word_reps = [wp13_readout.seq_rep_n(text) for text in texts]
        tok_reps = [
            wp13_readout.token_seq_rep_n(tok_ids) for tok_ids in tok_lists
        ]
        degenerates = [
            wp13_readout.is_degenerate(text, tok_ids)
            for text, tok_ids in zip(texts, tok_lists, strict=True)
        ]
        for rec, w_rep, t_rep, is_deg, ppl_val in zip(
            records,
            word_reps,
            tok_reps,
            degenerates,
            ref_ppl.tolist(),
            strict=True,
        ):
            completion_rows.append(
                {
                    "condition": cond_name,
                    "item_id": rec["item_id"],
                    "seq_rep_4": w_rep,
                    "token_seq_rep_4": t_rep,
                    "degenerate": bool(is_deg),
                    "ref_ppl": float(ppl_val),
                }
            )
        deg_rate = wp13_readout.degenerate_rate(texts, token_ids=tok_lists)
        # S10 (c) keeps the pilot's empty rule (no generated tokens). Blank
        # text that still has tokens, such as a newline loop, is reported as
        # blank and has no reference PPL, so S10 (a) counts it as +inf.
        emp_rate = float(
            np.mean([int(rec["n_tokens"]) == 0 for rec in records])
        )
        blank_rate = float(np.mean([not text.strip() for text in texts]))
        trunc_rate = float(
            np.mean([int(rec["n_tokens"]) == max_new_tokens for rec in records])
        )
        scored_stats[cond_name] = {
            "ref_ppl": ref_ppl,
            "degenerate_rate": deg_rate,
            "empty_rate": emp_rate,
            "blank_rate": blank_rate,
            "truncated_rate": trunc_rate,
            "gate_accuracy": summary_conditions[cond_name].get("gate_accuracy"),
        }

    base_stats = scored_stats["baseline"]
    conditions_out: dict[str, dict[str, Any]] = {}
    for cond_name, summary_row in summary_conditions.items():
        stats = scored_stats[cond_name]
        gate_res = wp13_readout.degradation_gate(base_stats, stats)
        fluency = summary_row.get("fluency") or {}
        conditions_out[cond_name] = {
            "name": summary_row.get("name", cond_name),
            "kind": summary_row.get("kind"),
            "k": summary_row.get("k"),
            "n_completions": len(aligned[cond_name]),
            "median_ref_ppl": wp13_readout.median_ignoring_nan(
                stats["ref_ppl"]
            ),
            "median_ref_ppl_ratio": gate_res["median_ref_ppl_ratio"],
            "degenerate_rate": stats["degenerate_rate"],
            "empty_rate": stats["empty_rate"],
            "blank_rate": stats["blank_rate"],
            "truncated_rate": stats["truncated_rate"],
            "gate_accuracy": summary_row.get("gate_accuracy"),
            "kl_vs_baseline": summary_row.get("kl_vs_baseline"),
            "distinct_2": summary_row.get("distinct_2"),
            "own_median_ppl_ratio": fluency.get("median_ppl_ratio"),
            "degradation": gate_res,
        }

    payload: dict[str, Any] = {
        "model": summary.get("model"),
        "gate_version": GATE_VERSION,
        "config": {
            "pilot_dir": str(pilot_dir),
            "reference_model": reference_model,
            "reference_revision": reference_revision,
            "generating_revision": generating_revision,
            "token_id_source": token_id_source,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "thresholds": {
                "max_ppl_ratio": wp13_readout.MAX_PPL_RATIO,
                "rep_n": wp13_readout.REP_N,
                "degenerate_seq_rep": wp13_readout.DEGENERATE_SEQ_REP,
                "max_degenerate_rate_increase": (
                    wp13_readout.MAX_DEGENERATE_RATE_INCREASE
                ),
                "max_empty_rate_increase": wp13_readout.MAX_EMPTY_RATE_INCREASE,
                "min_gate_ratio": wp13_readout.MIN_GATE_RATIO,
                "min_baseline_gate_accuracy": (
                    wp13_readout.MIN_BASELINE_GATE_ACCURACY
                ),
            },
            "input_sha256": {
                "summary": summary_sha256,
                "completions": completions_sha256,
            },
        },
        "gate_measurable": conditions_out["baseline"]["degradation"][
            "gate_measurable"
        ],
        "conditions": conditions_out,
        "recommended_k_max": wp13_pilot.recommended_k_max(
            conditions_out, gate_key="degradation"
        ),
        "s7_recommended_k_max": summary.get("recommended_k_max"),
        "stack": loading.stack_info(None),
    }
    return payload, completion_rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-dir",
        type=pathlib.Path,
        required=True,
        help="Pilot directory holding summary.json and completions.jsonl.",
    )
    parser.add_argument(
        "--reference-model",
        default=wp13_readout.REFERENCE_MODEL,
        help=(
            "Reference causal LM identifier "
            f"(default: {wp13_readout.REFERENCE_MODEL})."
        ),
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the reference model if not cached locally.",
    )
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=16,
        help="Sequences per CPU forward pass (default: 16).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory (default: --pilot-dir).",
    )
    return parser


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline WP13 degradation-gate re-scoring.

    Refuses with exit code 2 without loading the model or writing if either
    output file already exists.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, or ``REFUSE_OVERWRITE_EXIT`` (2) if an output file
        already exists.

    Raises:
        SystemExit: With code 2 when required CLI inputs are missing or invalid.
        ValueError: If conditions or ``item_id`` sets do not match baseline.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    pilot_dir: pathlib.Path = args.pilot_dir
    out_dir: pathlib.Path = args.out_dir or pilot_dir

    summary_path = pilot_dir / "summary.json"
    completions_path = pilot_dir / "completions.jsonl"
    missing = [
        str(path)
        for path in (summary_path, completions_path)
        if not path.is_file()
    ]
    if missing:
        parser.error(f"missing pilot input files: {', '.join(missing)}")

    rescore_path = out_dir / "rescore.json"
    rescore_completions_path = out_dir / "rescore_completions.jsonl"
    existing = [
        str(path)
        for path in (rescore_path, rescore_completions_path)
        if path.exists()
    ]
    if existing:
        print(
            f"Refusing to overwrite existing output(s): {', '.join(existing)}",
            file=sys.stderr,
        )
        return REFUSE_OVERWRITE_EXIT

    summary_sha256 = main_pass._sha256_file(summary_path)
    completions_sha256 = main_pass._sha256_file(completions_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    aligned = _load_and_pair(summary, completions_path)
    token_id_source = _token_id_source(aligned)
    needs_gen_tokenizer = token_id_source != "stored"
    if needs_gen_tokenizer:
        _resolve_generating_checkpoint(summary.get("model"))

    model, tokenizer, revision = load_reference_model(
        args.reference_model, allow_download=args.allow_download
    )
    gen_tokenizer: transformers.PreTrainedTokenizerBase | None = None
    gen_revision: str | None = None
    if needs_gen_tokenizer:
        gen_tokenizer, gen_revision = load_generating_tokenizer(
            str(summary["model"]), allow_download=args.allow_download
        )
    payload, completion_rows = _rescore_conditions(
        summary,
        aligned,
        model=model,
        tokenizer=tokenizer,
        pilot_dir=pilot_dir,
        summary_sha256=summary_sha256,
        completions_sha256=completions_sha256,
        reference_model=args.reference_model,
        reference_revision=revision,
        batch_size=args.batch_size,
        generating_tokenizer=gen_tokenizer,
        generating_revision=gen_revision,
        token_id_source=token_id_source,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_text = (
        "\n".join(wp13_readers.strict_dumps(row) for row in completion_rows)
        + "\n"
    )
    # rescore.json goes last so its presence means both outputs are complete.
    wp13_readers.atomic_write(
        rescore_completions_path,
        lambda tmp: tmp.write_text(jsonl_text, encoding="utf-8"),
    )
    wp13_readers.write_json(rescore_path, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
