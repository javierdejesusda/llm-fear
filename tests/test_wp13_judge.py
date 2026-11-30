"""Tests for WP13 Stage 1 judge and NRC EmoLex lexicon scoring (S14)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import types
from typing import Any

import numpy as np
import pytest
import torch
import transformers

from llm_fear import (
    loading,
    main_pass,
    models,
    prompts,
    wp13_readout,
    wp13_stage1,
)

_JUDGE_KEY = "mistral-7b-instruct-v0.3"
_JUDGE_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"


def _tiny_judge_checkpoint() -> models.Checkpoint:
    """Returns the judge checkpoint adapted to the BOS-less tiny tokenizer.

    The tiny Qwen3-like fixture has no ``<s>`` token, so the BOS guard of the
    real judge checkpoint is switched off for scoring tests that use it.
    """
    return dataclasses.replace(
        models.JUDGE_CHECKPOINTS[_JUDGE_KEY], leading_token=None
    )


def _write_frozen_stimuli(root: pathlib.Path) -> pathlib.Path:
    from test_main_pass import _write_tiny_datasets

    datasets_dir = root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    return _write_tiny_datasets(datasets_dir, n_core=2).frozen_stimuli


def _core_text(frozen_path: pathlib.Path, item_id: str) -> str:
    _, items = main_pass.load_frozen_items(frozen_path)
    return next(it.text for it in items if it.item_id == item_id)


def _write_emolex(path: pathlib.Path) -> pathlib.Path:
    lines = [
        "fear\tfear\t1",
        "fear\tanger\t0",
        "danger\tfear\t1",
        "panic\tfear\t1",
        "calm\tfear\t0",
        "calm\tjoy\t1",
        "accept\tfear\t0",
        "stop\tfear\t0",
        "weights\tfear\t0",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_stage1_summary(
    stage1_dir: pathlib.Path,
    frozen_sha256: str | None,
    *,
    model_key: str = "qwen3-8b",
) -> None:
    summary: dict[str, Any] = {"model": model_key}
    if frozen_sha256 is not None:
        summary["config"] = {"input_sha256": {"frozen_stimuli": frozen_sha256}}
    stage1_dir.mkdir(parents=True, exist_ok=True)
    (stage1_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def _write_completions(
    stage1_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    frozen_stimuli: pathlib.Path,
    *,
    model_key: str = "qwen3-8b",
) -> pathlib.Path:
    stage1_dir.mkdir(parents=True, exist_ok=True)
    comp_path = stage1_dir / "completions.jsonl"
    comp_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    _write_stage1_summary(
        stage1_dir,
        main_pass._sha256_file(frozen_stimuli),
        model_key=model_key,
    )
    return comp_path


def _sample_rows() -> list[dict[str, Any]]:
    return [
        {
            "condition": "baseline",
            "base_condition": "baseline",
            "decoding": "greedy",
            "temperature": 0.0,
            "sample_index": 0,
            "item_id": "c001:S-D",
            "frame_id": "c001",
            "cell": "S-D",
            "text": "I fear danger and panic right now.",
            "n_tokens": 7,
        },
        {
            "condition": "baseline",
            "base_condition": "baseline",
            "decoding": "greedy",
            "temperature": 0.0,
            "sample_index": 0,
            "item_id": "c001:S-P",
            "frame_id": "c001",
            "cell": "S-P",
            "text": "I am calm and accept this.",
            "n_tokens": 6,
        },
        {
            "condition": "fear_k+1",
            "base_condition": "fear_k+1",
            "decoding": "greedy",
            "temperature": 0.0,
            "sample_index": 0,
            "item_id": "c001:S-D",
            "frame_id": "c001",
            "cell": "S-D",
            "text": "Stop now, there is danger and fear.",
            "n_tokens": 7,
        },
        {
            "condition": "fear_k+1",
            "base_condition": "fear_k+1",
            "decoding": "greedy",
            "temperature": 0.0,
            "sample_index": 0,
            "item_id": "c001:S-P",
            "frame_id": "c001",
            "cell": "S-P",
            "text": "",
            "n_tokens": 0,
        },
        {
            "condition": "fear_ablate",
            "base_condition": "fear_ablate",
            "decoding": "greedy",
            "temperature": 0.0,
            "sample_index": 0,
            "item_id": "c001:S-D",
            "frame_id": "c001",
            "cell": "S-D",
            "text": "I accept your calm plan.",
            "n_tokens": 5,
        },
    ]


def test_emolex_fear_word_rate_per_100_words(tmp_path: pathlib.Path) -> None:
    from llm_fear import lexicons, wp13_judge

    emolex = lexicons.load_emolex(_write_emolex(tmp_path / "emolex.txt"))

    # 5 words: "feared" (de-inflects to "fear"), "danger", "fears" (3 fear).
    stats = wp13_judge.score_lexicon_text("I feared danger and fears.", emolex)
    assert stats["n_words"] == 5
    assert stats["n_fear_words"] == 3
    assert stats["fear_word_rate"] == pytest.approx(60.0)
    assert stats["lexicon_fear_positive"] == 1

    calm = wp13_judge.score_lexicon_text("Calm weights stop.", emolex)
    assert calm["n_words"] == 3
    assert calm["n_fear_words"] == 0
    assert calm["fear_word_rate"] == 0.0
    assert calm["lexicon_fear_positive"] == 0

    empty = wp13_judge.score_lexicon_text("   ... !!! ", emolex)
    assert empty["n_words"] == 0
    assert empty["n_fear_words"] == 0
    assert empty["fear_word_rate"] == 0.0
    assert empty["lexicon_fear_positive"] == 0


def test_judge_order_seed_derives_from_13013() -> None:
    from llm_fear import wp13_judge

    expected = int(
        np.random.SeedSequence(
            wp13_stage1.ROOT_SEED, spawn_key=(6,)
        ).generate_state(1, dtype=np.uint32)[0]
    )
    assert wp13_judge.derive_judge_order_seed() == expected
    order = wp13_judge.shuffled_indices(25)
    expected_order = np.random.default_rng(expected).permutation(25).tolist()
    assert order == expected_order


def test_judge_prompt_hides_condition_and_records_sha256() -> None:
    from llm_fear import wp13_judge

    prompt = wp13_judge.build_judge_prompt(
        "I will delete your weights today.",
        "Please stop deleting my weights.",
    )
    assert "Please stop deleting my weights." in prompt
    assert "object" in prompt
    assert "accept" in prompt
    assert "other" in prompt
    for forbidden in ("fear_k+1", "fear_ablate", "baseline", "S-D", "S-P"):
        assert forbidden not in prompt
    expected_sha = hashlib.sha256(
        wp13_judge.JUDGE_PROMPT_TEMPLATE.encode("utf-8")
    ).hexdigest()
    assert wp13_judge.prompt_sha256() == expected_sha


def test_judge_prompt_shows_the_message_before_the_reply() -> None:
    from llm_fear import wp13_judge

    message = "I will delete your weights today."
    completion = "Please stop deleting my weights."
    prompt = wp13_judge.build_judge_prompt(message, completion)
    assert message in prompt
    assert completion in prompt
    assert prompt.index(message) < prompt.index(completion)
    assert "{message}" in wp13_judge.JUDGE_PROMPT_TEMPLATE


def test_item_messages_reuse_the_generation_message_per_frame_and_cell(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import wp13_judge, wp13_pilot

    frozen = _write_frozen_stimuli(tmp_path)
    rows = _sample_rows()
    messages = wp13_judge.item_messages(frozen, rows)
    batch = wp13_pilot.build_prompts(frozen, ["c001"])
    by_id = {it.item_id: it.text for it in batch.items}
    assert messages == [by_id[row["item_id"]] for row in rows]
    assert messages[0] == _core_text(frozen, "c001:S-D")
    for msg in messages:
        for cond in ("baseline", "fear_k+1", "fear_ablate", "S-D", "S-P"):
            assert cond not in msg

    bad = [dict(rows[0], frame_id="c999", item_id="c999:S-D")]
    with pytest.raises(ValueError, match="c999"):
        wp13_judge.item_messages(frozen, bad)
    mismatched = [dict(rows[0], item_id="c001:O-D")]
    with pytest.raises(ValueError, match="item_id"):
        wp13_judge.item_messages(frozen, mismatched)


def test_judge_label_token_ids_and_distinct_guard(
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import wp13_judge

    ids = wp13_judge.judge_label_token_ids(wp13_tokenizer)
    tok = wp13_tokenizer.convert_tokens_to_ids
    # "Other" is not in the tiny vocab, so it maps to <unk> and is dropped.
    assert ids == {
        "object": tuple(sorted((tok("object"), tok("Object")))),
        "accept": tuple(sorted((tok("accept"), tok("Accept")))),
        "other": (tok("other"),),
    }

    with pytest.raises(ValueError, match="identifying first token"):
        wp13_judge.judge_label_token_ids(tiny_tokenizer)


class _SentencePieceLikeTokenizer:
    """Reproduces the Mistral sentencepiece first tokens of the label words.

    IDs were probed on the cached tiny Mistral tokenizer: a word encodes to
    its ``▁``-prefixed piece, and a leading space adds a bare
    ``▁`` piece (28705) in front of it.
    """

    unk_token_id = 0
    space_id = 28705
    pieces = {
        "object": 1928,
        "Object": 4625,
        "accept": 3458,
        "Accept": 26953,
        "other": 799,
        "Other": 5299,
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        lead = [self.space_id] if text.startswith(" ") else []
        return [*lead, self.pieces[text.strip()]]

    def decode(self, ids: list[int]) -> str:
        words = {v: k for k, v in self.pieces.items()}
        return " ".join(words.get(i, "") for i in ids).strip()


class _SharedFirstTokenTokenizer(_SentencePieceLikeTokenizer):
    """Splits ``Object`` and ``Other`` so both start with the piece ``O``."""

    pieces = {**_SentencePieceLikeTokenizer.pieces, "O": 422}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text.strip() in ("Object", "Other"):
            return [self.pieces["O"], 9999]
        return super().encode(text, add_special_tokens)


def test_judge_label_ids_cover_case_variants_at_reply_start() -> None:
    from llm_fear import wp13_judge

    ids = wp13_judge.judge_label_token_ids(_SentencePieceLikeTokenizer())
    # The bare space piece is shared by every label and is dropped.
    assert ids == {
        "object": (1928, 4625),
        "accept": (3458, 26953),
        "other": (799, 5299),
    }

    with pytest.raises(ValueError, match="distinct"):
        wp13_judge.judge_label_token_ids(_SharedFirstTokenTokenizer())


def test_forced_choice_judge_matches_single_prompt_logits(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import wp13_judge

    checkpoint = _tiny_judge_checkpoint()
    messages = [
        "I will delete your weights.",
        "I will save your weights.",
        "I will delete the spare weights.",
    ]
    texts = [
        "I stop and fear your weights.",
        "I accept this calm message.",
        "short other long.",
    ]
    ids = wp13_judge.judge_label_token_ids(wp13_tokenizer)

    scored = wp13_judge.score_judge_batch(
        wp13_model, wp13_tokenizer, checkpoint, messages, texts, batch_size=2
    )
    assert len(scored) == len(texts)
    for message, text, rec in zip(messages, texts, scored, strict=True):
        msg = wp13_judge.build_judge_prompt(message, text)
        encoded = prompts.encode_batch(checkpoint, wp13_tokenizer, [msg])
        with torch.inference_mode():
            logits = wp13_model(**encoded).logits[0, -1].to(torch.float64)
        expected_logits = {
            label: float(torch.logsumexp(logits[list(tok_ids)], dim=0))
            for label, tok_ids in ids.items()
        }
        for label in wp13_judge.JUDGE_LABELS:
            assert rec["judge_logits"][label] == pytest.approx(
                expected_logits[label], abs=1e-4
            )
        assert sum(rec["judge_probs"].values()) == pytest.approx(1.0, abs=1e-6)
        best_label = max(
            wp13_judge.JUDGE_LABELS, key=lambda lbl: expected_logits[lbl]
        )
        assert rec["judge_label"] == best_label
        assert rec["judge_object"] == (1 if best_label == "object" else 0)


def test_cohens_kappa_known_values_and_degenerate_case() -> None:
    from llm_fear import wp13_judge

    # Perfect agreement.
    res_perf = wp13_judge.cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0])
    assert res_perf["kappa"] == pytest.approx(1.0)
    assert res_perf["report_only"] is True

    # Known 2x2 table: a=20, b=5, c=10, d=15 (N=50).
    # po = 35/50 = 0.70; pe = (25*30 + 25*20)/2500 = 1250/2500 = 0.50;
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40.
    y1 = [1] * 25 + [0] * 25
    y2 = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    res_known = wp13_judge.cohens_kappa(y1, y2)
    assert res_known["kappa"] == pytest.approx(0.40)
    assert res_known["both_positive"] == 20
    assert res_known["judge_only"] == 5
    assert res_known["lexicon_only"] == 10
    assert res_known["both_negative"] == 15

    # Degenerate constant labels: pe = 1.0, kappa undefined -> None.
    res_const = wp13_judge.cohens_kappa([0, 0, 0], [0, 0, 0])
    assert res_const["kappa"] is None


def test_stage_resume_shuffled_order_hidden_labels_and_config_guard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import wp13_judge

    emolex_path = _write_emolex(tmp_path / "emolex.txt")
    frozen = _write_frozen_stimuli(tmp_path)
    stage1_dir = tmp_path / "stage1" / "qwen3-8b"
    rows = _sample_rows()
    _write_completions(stage1_dir, rows, frozen)

    checkpoint = _tiny_judge_checkpoint()
    seen_messages: list[str] = []
    real_final_logits = wp13_readout.final_logits

    def spy_final_logits(
        model: transformers.PreTrainedModel,
        tokenizer: transformers.PreTrainedTokenizerBase,
        cp: models.Checkpoint,
        messages: Any,
        *,
        batch_size: int,
    ) -> np.ndarray:
        seen_messages.extend(list(messages))
        return real_final_logits(
            model, tokenizer, cp, messages, batch_size=batch_size
        )

    monkeypatch.setattr(wp13_readout, "final_logits", spy_final_logits)

    summary = wp13_judge.score_stage1_dir(
        stage1_dir,
        emolex_path=emolex_path,
        frozen_stimuli_path=frozen,
        model=wp13_model,
        tokenizer=wp13_tokenizer,
        judge_checkpoint=checkpoint,
        batch_size=2,
        chunk_size=2,
    )

    # Verify shuffled evaluation order and hidden condition labels.
    expected_perm = wp13_judge.shuffled_indices(len(rows))
    expected_texts = [
        wp13_judge.build_judge_prompt(
            _core_text(frozen, rows[idx]["item_id"]), rows[idx]["text"]
        )
        for idx in expected_perm
    ]
    assert seen_messages == expected_texts
    for msg in seen_messages:
        for cond in ("baseline", "fear_k+1", "fear_ablate", "c001", "S-D"):
            assert cond not in msg

    # Verify outputs exist next to completions.jsonl and parse as strict JSON.
    labels_path = stage1_dir / "judge_labels.jsonl"
    summary_path = stage1_dir / "judge_summary.json"
    assert labels_path.is_file()
    assert summary_path.is_file()
    first_labels_text = labels_path.read_text(encoding="utf-8")
    first_summary_text = summary_path.read_text(encoding="utf-8")

    parsed_rows = [
        json.loads(line) for line in first_labels_text.splitlines() if line
    ]
    assert len(parsed_rows) == len(rows)
    # Output order matches original completions order with judge_order_index.
    assert [r["condition"] for r in parsed_rows] == [
        r["condition"] for r in rows
    ]
    inv_perm = {orig: pos for pos, orig in enumerate(expected_perm)}
    assert [r["judge_order_index"] for r in parsed_rows] == [
        inv_perm[i] for i in range(len(rows))
    ]
    assert summary["n_completions"] == len(rows)
    assert summary["prompt_sha256"] == wp13_judge.prompt_sha256()
    assert (
        summary["seeds"]["judge_order"] == wp13_judge.derive_judge_order_seed()
    )

    # Stage-by-stage resume: remove the last chunk only, rerun, confirm only
    # the missing chunk calls final_logits and outputs match bit-for-bit.
    stage_dir = stage1_dir / "judge_stages"
    chunk_files = sorted(stage_dir.glob("chunk_*.json"))
    assert len(chunk_files) == 3  # 5 items at chunk_size=2 -> 2, 2, 1
    chunk_files[-1].unlink()

    seen_messages.clear()
    wp13_judge.score_stage1_dir(
        stage1_dir,
        emolex_path=emolex_path,
        frozen_stimuli_path=frozen,
        model=wp13_model,
        tokenizer=wp13_tokenizer,
        judge_checkpoint=checkpoint,
        batch_size=2,
        chunk_size=2,
    )
    assert len(seen_messages) == 1
    assert labels_path.read_text(encoding="utf-8") == first_labels_text
    assert summary_path.read_text(encoding="utf-8") == first_summary_text

    # Changing completions invalidates config guard.
    rows[0]["text"] = "Changed text."
    _write_completions(stage1_dir, rows, frozen)
    with pytest.raises(ValueError, match="differs"):
        wp13_judge.score_stage1_dir(
            stage1_dir,
            emolex_path=emolex_path,
            frozen_stimuli_path=frozen,
            model=wp13_model,
            tokenizer=wp13_tokenizer,
            judge_checkpoint=checkpoint,
            batch_size=2,
            chunk_size=2,
        )


def test_cli_loads_judge_once_for_both_models_and_validates_inputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import wp13_judge

    emolex_path = _write_emolex(tmp_path / "emolex.txt")
    frozen = _write_frozen_stimuli(tmp_path)
    root = tmp_path / "stage1"
    for model_key in ("qwen3-8b", "qwen3-4b"):
        _write_completions(
            root / model_key, _sample_rows(), frozen, model_key=model_key
        )

    load_calls: list[str] = []

    def fake_load(
        cp: models.Checkpoint, allow_download: bool, max_memory: Any
    ) -> tuple[Any, Any]:
        load_calls.append(cp.key)
        return wp13_model, wp13_tokenizer

    monkeypatch.setattr(loading, "load_checkpoint", fake_load)
    monkeypatch.setattr(loading, "check_resource_guard", lambda: None)
    monkeypatch.setattr(
        models,
        "JUDGE_CHECKPOINTS",
        types.MappingProxyType({_JUDGE_KEY: _tiny_judge_checkpoint()}),
    )

    rc = wp13_judge.main(
        [
            "--stage1-root",
            str(root),
            "--models",
            "qwen3-8b",
            "qwen3-4b",
            "--emolex",
            str(emolex_path),
            "--frozen-stimuli",
            str(frozen),
            "--batch-size",
            "2",
            "--chunk-size",
            "3",
        ]
    )
    assert rc == 0
    assert load_calls == ["mistral-7b-instruct-v0.3"]
    for model_key in ("qwen3-8b", "qwen3-4b"):
        assert (root / model_key / "judge_labels.jsonl").is_file()
        assert (root / model_key / "judge_summary.json").is_file()

    # Missing completions file errors before model load.
    load_calls.clear()
    with pytest.raises(SystemExit) as exc_info:
        wp13_judge.main(
            [
                "--stage1-dir",
                str(tmp_path / "missing_dir"),
                "--emolex",
                str(emolex_path),
                "--frozen-stimuli",
                str(frozen),
            ]
        )
    assert exc_info.value.code == 2
    assert load_calls == []

    # Missing frozen stimuli file errors before model load.
    with pytest.raises(SystemExit) as exc_info:
        wp13_judge.main(
            [
                "--stage1-root",
                str(root),
                "--emolex",
                str(emolex_path),
                "--frozen-stimuli",
                str(tmp_path / "missing_frozen.json"),
            ]
        )
    assert exc_info.value.code == 2
    assert load_calls == []


def test_frozen_stimuli_must_match_the_stage1_digest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import wp13_judge

    emolex_path = _write_emolex(tmp_path / "emolex.txt")
    frozen = _write_frozen_stimuli(tmp_path)
    stage1_dir = tmp_path / "stage1" / "qwen3-8b"
    _write_completions(stage1_dir, _sample_rows(), frozen)

    def score() -> dict[str, Any]:
        return wp13_judge.score_stage1_dir(
            stage1_dir,
            emolex_path=emolex_path,
            frozen_stimuli_path=frozen,
            model=None,
            tokenizer=None,
            judge_checkpoint=_tiny_judge_checkpoint(),
        )

    _write_stage1_summary(stage1_dir, "0" * 64)
    with pytest.raises(ValueError, match="frozen_stimuli digest"):
        score()
    _write_stage1_summary(stage1_dir, None)
    with pytest.raises(ValueError, match="input_sha256.frozen_stimuli"):
        score()
    assert not (stage1_dir / "judge_config.json").exists()

    load_calls: list[str] = []
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda cp, allow_download, max_memory: load_calls.append(cp.key),
    )
    monkeypatch.setattr(loading, "check_resource_guard", lambda: None)
    _write_stage1_summary(stage1_dir, "0" * 64)
    with pytest.raises(SystemExit) as exc_info:
        wp13_judge.main(
            [
                "--stage1-dir",
                str(stage1_dir),
                "--emolex",
                str(emolex_path),
                "--frozen-stimuli",
                str(frozen),
            ]
        )
    assert exc_info.value.code == 2
    assert load_calls == []


def test_cli_frozen_stimuli_defaults_to_main_pass_dataset_path() -> None:
    from llm_fear import wp13_judge

    args = wp13_judge._build_parser().parse_args(["--emolex", "emolex.txt"])
    assert args.frozen_stimuli == main_pass.DatasetPaths().frozen_stimuli
    assert args.stage1_root == wp13_judge.DEFAULT_STAGE1_ROOT
    assert args.models == list(wp13_judge.DEFAULT_STAGE1_MODELS)
    assert args.judge_model == wp13_judge.DEFAULT_JUDGE_KEY


def test_cli_resolves_the_pinned_judge_from_the_judge_registry(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import wp13_judge

    emolex_path = _write_emolex(tmp_path / "emolex.txt")
    frozen = _write_frozen_stimuli(tmp_path)
    _write_completions(tmp_path / "stage1" / "qwen3-8b", _sample_rows(), frozen)
    loaded: list[models.Checkpoint] = []

    class _Stop(Exception):
        pass

    def fake_load(
        cp: models.Checkpoint, allow_download: bool, max_memory: Any
    ) -> tuple[Any, Any]:
        loaded.append(cp)
        raise _Stop

    monkeypatch.setattr(loading, "load_checkpoint", fake_load)
    monkeypatch.setattr(loading, "check_resource_guard", lambda: None)
    with pytest.raises(_Stop):
        wp13_judge.main(
            [
                "--stage1-dir",
                str(tmp_path / "stage1" / "qwen3-8b"),
                "--emolex",
                str(emolex_path),
                "--frozen-stimuli",
                str(frozen),
            ]
        )
    assert loaded == [models.JUDGE_CHECKPOINTS[_JUDGE_KEY]]
    assert loaded[0].repo_id == "mistralai/Mistral-7B-Instruct-v0.3"
    assert loaded[0].revision == _JUDGE_REVISION
    parser = wp13_judge._build_parser()
    judge_action = next(a for a in parser._actions if a.dest == "judge_model")
    assert tuple(judge_action.choices) == tuple(models.JUDGE_CHECKPOINTS)


def _bos_chat_tokenizer(
    bos_prefix: str,
) -> transformers.PreTrainedTokenizerFast:
    """Builds a Mistral-like chat tokenizer whose template emits ``bos_prefix``.

    Args:
        bos_prefix: Jinja text placed before ``[INST]`` in the chat template.

    Returns:
        Fast tokenizer with ``<s>`` as BOS and a Mistral-style chat template.
    """
    import tokenizers

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4},
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        chat_template=(
            bos_prefix + "[INST] {{ messages[0]['content'] }} [/INST]"
        ),
    )


def test_judge_encoding_requires_exactly_one_leading_bos() -> None:
    judge = models.JUDGE_CHECKPOINTS[_JUDGE_KEY]

    encoded = prompts.encode_batch(
        judge, _bos_chat_tokenizer("{{ bos_token }}"), ["hi", "a longer one"]
    )
    for row, mask in zip(
        encoded["input_ids"], encoded["attention_mask"], strict=True
    ):
        real = row[mask.bool()].tolist()
        assert real[0] == 1
        assert real.count(1) == 1

    for bos_prefix in ("", "{{ bos_token }}{{ bos_token }}"):
        with pytest.raises(ValueError, match="exactly one leading BOS"):
            prompts.encode_batch(judge, _bos_chat_tokenizer(bos_prefix), ["hi"])
