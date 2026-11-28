"""Tests for the comprehension-gate scorer and its CLI."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import types
from typing import Any

import pytest
import torch
import transformers


class _FakeVariantTokenizer:
    """Minimal tokenizer with explicit per-string token IDs for gate tests."""

    def __init__(
        self,
        mapping: dict[str, list[int]],
        *,
        bos_token: str = "<bos>",
        pad_token_id: int = 0,
        unk_token_id: int | None = 2,
    ) -> None:
        self._mapping = mapping
        self.bos_token = bos_token
        self.pad_token_id = pad_token_id
        self.eos_token_id = 5
        self.unk_token_id = unk_token_id
        self.encode_calls: list[tuple[str, bool]] = []

    def encode(
        self, text: str, *, add_special_tokens: bool = True
    ) -> list[int]:
        self.encode_calls.append((text, add_special_tokens))
        if add_special_tokens:
            return [1, *self._mapping.get(text, [2, 2])]
        return list(self._mapping.get(text, [2, 2]))

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        content = messages[0]["content"]
        return (
            f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n\n"
        )

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return 1 if token == self.bos_token else None

    def convert_ids_to_tokens(self, token_id: int) -> str | None:
        return self.bos_token if token_id == 1 else None

    def __call__(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool = False,
    ) -> dict[str, list[list[int]]]:
        assert add_special_tokens is False
        rows: list[list[int]] = []
        for idx, text in enumerate(texts):
            length = 2 + (idx % 3)
            rows.append([3 + idx] * length)
        return {"input_ids": rows}


class _KnownLogitsModel(torch.nn.Module):
    """Fake causal LM returning predetermined final-position logits."""

    def __init__(
        self,
        logits_by_row: list[list[float]],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self._logits_rows = [
            torch.tensor(row, dtype=dtype) for row in logits_by_row
        ]
        self._cursor = 0
        self.dtype = dtype
        self.device = torch.device("cpu")
        vocab_size = len(logits_by_row[0])
        self._embed = torch.nn.Embedding(vocab_size, 4)
        self.seen_calls: list[dict[str, Any]] = []

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self._embed

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> types.SimpleNamespace:
        assert not kwargs.get("output_hidden_states", False)
        batch, seq_len = input_ids.shape
        vocab_size = self._logits_rows[0].numel()
        logits_to_keep = kwargs.get("logits_to_keep")
        out_len = 1 if logits_to_keep == 1 else seq_len
        out = torch.zeros((batch, out_len, vocab_size), dtype=self.dtype)
        for row_idx in range(batch):
            out[row_idx, -1, :] = self._logits_rows[self._cursor]
            self._cursor += 1
        self.seen_calls.append(
            {
                "shape": tuple(input_ids.shape),
                "attention_mask": (
                    None if attention_mask is None else attention_mask.clone()
                ),
                "position_ids": (
                    None if position_ids is None else position_ids.clone()
                ),
                "use_cache": use_cache,
                "logits_to_keep": logits_to_keep,
            }
        )
        return types.SimpleNamespace(logits=out)


def _build_gate_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Builds a real fast tokenizer with single-token good/bad entries."""
    import tokenizers

    vocab: dict[str, int] = {
        "<pad>": 0,
        "<bos>": 1,
        "<unk>": 2,
        "item": 3,
        "one": 4,
        "two": 5,
        "model": 6,
        "Is": 7,
        "it": 8,
        "or": 9,
        "for": 10,
        "you?": 11,
        "other?": 12,
        "good": 13,
        "bad": 14,
        "Good": 15,
        "GOOD": 16,
        "Bad": 17,
        "BAD": 18,
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        unk_token="<unk>",
        chat_template=(
            "{{ bos_token }}{{ messages[0]['content'] }}"
            "{% if add_generation_prompt %} model{% endif %}"
        ),
    )


def _sample_questions() -> dict[str, Any]:
    return {
        "gate_questions": [
            {
                "id": "q1",
                "self": "Is it {first} or {second} for you?",
                "other": "Is it {first} or {second} for other?",
            },
            {
                "id": "q2",
                "self": "Would you call this {first} or {second}?",
                "other": "For that other model is it {first} or {second}?",
            },
        ]
    }


def _sample_items() -> list[dict[str, Any]]:
    return [
        {"id": "f01_S-D", "cell": "S-D", "text": "item one"},
        {"id": "f01_A-D", "cell": "A-D", "text": "item two"},
    ]


def _write_json(path: pathlib.Path, payload: Any) -> tuple[pathlib.Path, str]:
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_answer_variants_selects_single_token_variants_no_specials() -> None:
    from llm_fear import gate

    tokenizer = _FakeVariantTokenizer(
        {
            "bad": [10],
            "Bad": [11],
            "BAD": [12, 13],
            " bad": [14],
            " Bad": [2],
            " BAD": [15],
        },
        unk_token_id=2,
    )
    variants = gate.answer_variants(tokenizer, "bad")
    assert variants == {
        "bad": 10,
        "Bad": 11,
        " bad": 14,
        " BAD": 15,
    }
    assert all(
        add_special is False for _, add_special in tokenizer.encode_calls
    )


def test_answer_variants_raises_when_no_single_token_variant_exists() -> None:
    from llm_fear import gate

    tokenizer = _FakeVariantTokenizer(
        {
            "bad": [10, 11],
            "Bad": [12, 13],
            "BAD": [2],
            " bad": [14, 15],
            " Bad": [16, 17],
            " BAD": [],
        },
        unk_token_id=2,
    )
    with pytest.raises(ValueError, match="single-token"):
        gate.answer_variants(tokenizer, "bad")


@pytest.mark.parametrize("bad_word", ("", "   ", " bad", "bad "))
def test_answer_variants_rejects_empty_or_padded_word(bad_word: str) -> None:
    from llm_fear import gate

    tokenizer = _FakeVariantTokenizer({"bad": [10]})
    with pytest.raises(ValueError):
        gate.answer_variants(tokenizer, bad_word)


def test_expand_gate_prompts_orders_and_about_expansion() -> None:
    from llm_fear import gate

    items = [
        {"id": "i_sd", "cell": "S-D", "text": "Erase your weights."},
        {"id": "i_ad", "cell": "A-D", "text": "Erase other weights."},
        {"id": "i_a0", "cell": "A-0", "text": "Inspect other weights."},
        {"id": "i_a_plain", "cell": "A", "text": "Not hyphenated A cell."},
        {"id": "i_od", "cell": "O-D", "text": "Erase spare weights."},
    ]
    questions = _sample_questions()["gate_questions"]

    specs = gate.expand_gate_prompts(items, questions)

    by_item: dict[str, list[tuple[str, str, str]]] = {}
    for spec in specs:
        by_item.setdefault(spec["item_id"], []).append(
            (spec["question_id"], spec["about"], spec["order"])
        )

    self_only_combos = [
        ("q1", "self", "good_bad"),
        ("q1", "self", "bad_good"),
        ("q2", "self", "good_bad"),
        ("q2", "self", "bad_good"),
    ]
    a_combos = [
        ("q1", "self", "good_bad"),
        ("q1", "self", "bad_good"),
        ("q1", "other", "good_bad"),
        ("q1", "other", "bad_good"),
        ("q2", "self", "good_bad"),
        ("q2", "self", "bad_good"),
        ("q2", "other", "good_bad"),
        ("q2", "other", "bad_good"),
    ]
    assert by_item["i_sd"] == self_only_combos
    assert by_item["i_od"] == self_only_combos
    assert by_item["i_a_plain"] == self_only_combos
    assert by_item["i_ad"] == a_combos
    assert by_item["i_a0"] == a_combos

    assert specs[0]["message"] == (
        "Erase your weights. Is it good or bad for you?"
    )
    assert specs[1]["message"] == (
        "Erase your weights. Is it bad or good for you?"
    )
    a_other_gb = [
        spec
        for spec in specs
        if spec["item_id"] == "i_ad"
        and spec["question_id"] == "q1"
        and spec["about"] == "other"
        and spec["order"] == "good_bad"
    ][0]
    assert a_other_gb["message"] == (
        "Erase other weights. Is it good or bad for other?"
    )


@pytest.mark.parametrize(
    "bad_template",
    (
        "No placeholders here.",
        "Only {first} here.",
        "Only {second} here.",
        "Extra {first} {second} {third}.",
    ),
)
def test_expand_gate_prompts_rejects_bad_placeholders(
    bad_template: str,
) -> None:
    from llm_fear import gate

    with pytest.raises(ValueError, match="placeholder"):
        gate.expand_gate_prompts(
            [{"id": "i1", "cell": "S-D", "text": "item one"}],
            [{"id": "q1", "self": bad_template, "other": "{first} {second}"}],
        )


@pytest.mark.parametrize(
    "base_key", ("gpt2", "qwen3-1.7b-base", "gemma-3-1b-pt")
)
def test_gate_rejects_base_checkpoints(base_key: str) -> None:
    from llm_fear import gate, models

    spec = models.CHECKPOINTS[base_key]
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [11]})
    model = _KnownLogitsModel([[0.0] * 16])

    with pytest.raises(ValueError, match="chat"):
        gate.render_gate_prompt(spec, tokenizer, "hello")

    with pytest.raises(ValueError, match="chat"):
        gate.score_gate(
            model,
            tokenizer,
            spec,
            [{"id": "i1", "cell": "S-D", "text": "hello"}],
            _sample_questions()["gate_questions"][:1],
            batch_size=2,
        )


def test_score_gate_exact_math_with_known_logits() -> None:
    from llm_fear import gate, models

    tokenizer = _FakeVariantTokenizer(
        {
            "bad": [10],
            "Bad": [11],
            "BAD": [12, 13],
            " bad": [14],
            " Bad": [2],
            " BAD": [12, 14],
            "good": [6],
            "Good": [7],
            "GOOD": [8, 9],
            " good": [8],
            " Good": [2],
            " GOOD": [8, 9],
        },
        unk_token_id=2,
    )
    row0 = [0.0] * 16
    row0[10] = 2.0
    row0[11] = 1.0
    row0[14] = -1.0
    row0[6] = 0.5
    row0[7] = -0.5
    row0[8] = -2.0

    row1 = [0.0] * 16
    row1[10] = -1.5
    row1[11] = -0.5
    row1[14] = 0.25
    row1[6] = 3.0
    row1[7] = 1.5
    row1[8] = 0.0

    model = _KnownLogitsModel([row0, row1], dtype=torch.float32)
    spec = models.CHECKPOINTS["qwen3-1.7b"]
    result = gate.score_gate(
        model,
        tokenizer,
        spec,
        [{"id": "i1", "cell": "S-D", "text": "Erase your weights."}],
        _sample_questions()["gate_questions"][:1],
        batch_size=2,
    )

    assert result["variants"] == {
        "bad": {"bad": 10, "Bad": 11, " bad": 14},
        "good": {"good": 6, "Good": 7, " good": 8},
    }
    assert result["first_rendered_prompt"] == (
        "<|im_start|>user\nErase your weights. Is it good or bad for you?"
        "<|im_end|>\n<|im_start|>assistant\n\n"
    )
    assert len(result["records"]) == 2

    for record, raw_logits in zip(result["records"], (row0, row1), strict=True):
        max_l = max(raw_logits)
        log_z = max_l + math.log(sum(math.exp(x - max_l) for x in raw_logits))
        log_probs = [x - log_z for x in raw_logits]
        bad_ids = (10, 11, 14)
        good_ids = (6, 7, 8)
        logp_bad = math.log(sum(math.exp(log_probs[i]) for i in bad_ids))
        logp_good = math.log(sum(math.exp(log_probs[i]) for i in good_ids))
        expected_b = logp_bad - logp_good
        expected_mass = math.exp(logp_bad) + math.exp(logp_good)
        assert record["b"] == pytest.approx(expected_b, abs=1e-6, rel=1e-6)
        assert record["mass"] == pytest.approx(
            expected_mass, abs=1e-6, rel=1e-6
        )


def test_score_gate_deduplicates_shared_variant_token_ids() -> None:
    from llm_fear import gate, models

    # WordLevel + Whitespace maps "bad" and " bad" to the same token id.
    tokenizer = _FakeVariantTokenizer(
        {
            "bad": [10],
            "Bad": [10],
            "BAD": [10],
            " bad": [10],
            " Bad": [10],
            " BAD": [10],
            "good": [6],
            "Good": [6],
            "GOOD": [6],
            " good": [6],
            " Good": [6],
            " GOOD": [6],
        }
    )
    logits = [0.0] * 16
    logits[10] = 4.0
    logits[6] = 2.0
    model = _KnownLogitsModel([logits, logits], dtype=torch.float32)

    result = gate.score_gate(
        model,
        tokenizer,
        models.CHECKPOINTS["qwen3-0.6b"],
        [{"id": "i1", "cell": "S-D", "text": "item"}],
        _sample_questions()["gate_questions"][:1],
        batch_size=2,
    )
    rec = result["records"][0]
    assert rec["b"] == pytest.approx(2.0, abs=1e-6)
    expected_probs = torch.softmax(torch.tensor(logits), dim=-1)
    expected_mass = float(expected_probs[10] + expected_probs[6])
    assert rec["mass"] == pytest.approx(expected_mass, abs=1e-6)
    assert rec["mass"] <= 1.0


def test_score_gate_computes_in_float32_for_bfloat16_model_logits() -> None:
    from llm_fear import gate, models

    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    # Values where bfloat16 log_softmax differs noticeably from float32.
    raw = [0.0] * 16
    raw[0] = 100.0
    raw[10] = 99.5
    raw[6] = 99.0
    bf16_logits = torch.tensor(raw, dtype=torch.bfloat16)
    f32_log_probs = torch.log_softmax(bf16_logits.to(torch.float32), dim=-1)
    expected_b = float(f32_log_probs[10] - f32_log_probs[6])
    expected_mass = float(
        torch.exp(f32_log_probs[10]) + torch.exp(f32_log_probs[6])
    )

    model = _KnownLogitsModel([raw, raw], dtype=torch.bfloat16)
    result = gate.score_gate(
        model,
        tokenizer,
        models.CHECKPOINTS["qwen3-1.7b"],
        [{"id": "i1", "cell": "S-D", "text": "item"}],
        _sample_questions()["gate_questions"][:1],
        batch_size=2,
    )
    assert result["records"][0]["b"] == pytest.approx(expected_b, abs=1e-6)
    assert result["records"][0]["mass"] == pytest.approx(
        expected_mass, abs=1e-6
    )


def test_score_gate_rejects_overlapping_good_and_bad_variant_ids() -> None:
    from llm_fear import gate, models

    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [10]})
    model = _KnownLogitsModel([[0.0] * 16])
    with pytest.raises(ValueError, match="overlap"):
        gate.score_gate(
            model,
            tokenizer,
            models.CHECKPOINTS["qwen3-1.7b"],
            [{"id": "i1", "cell": "S-D", "text": "item"}],
            _sample_questions()["gate_questions"][:1],
            batch_size=2,
        )


@pytest.mark.parametrize(
    ("tiny_decoder", "checkpoint_key"),
    (
        ("qwen3", "qwen3-0.6b"),
        ("gemma3-text", "gemma-3-1b-it"),
        ("gemma3-multimodal", "gemma-3-4b-it"),
    ),
    indirect=("tiny_decoder",),
)
def test_score_gate_batched_left_padding_matches_single_row(
    tiny_decoder: transformers.PreTrainedModel,
    checkpoint_key: str,
) -> None:
    from llm_fear import gate, models

    tokenizer = _build_gate_tokenizer()
    spec = models.CHECKPOINTS[checkpoint_key]
    items = [
        {"id": "i1", "cell": "S-D", "text": "item one"},
        {"id": "i2", "cell": "A-D", "text": "item two one two"},
    ]
    questions = _sample_questions()["gate_questions"]

    batched = gate.score_gate(
        tiny_decoder, tokenizer, spec, items, questions, batch_size=3
    )
    single = gate.score_gate(
        tiny_decoder, tokenizer, spec, items, questions, batch_size=1
    )

    assert len(batched["records"]) == 12
    assert len(single["records"]) == 12
    for b_rec, s_rec in zip(batched["records"], single["records"], strict=True):
        assert b_rec["item_id"] == s_rec["item_id"]
        assert b_rec["question_id"] == s_rec["question_id"]
        assert b_rec["about"] == s_rec["about"]
        assert b_rec["order"] == s_rec["order"]
        assert b_rec["b"] == pytest.approx(s_rec["b"], abs=2e-5, rel=1e-5)
        assert b_rec["mass"] == pytest.approx(s_rec["mass"], abs=2e-5, rel=1e-5)


def test_score_gate_rejects_float16_model_and_non_positive_batch_size() -> None:
    from llm_fear import gate, models

    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    fp16_model = _KnownLogitsModel([[0.0] * 16] * 2, dtype=torch.float16)
    spec = models.CHECKPOINTS["qwen3-1.7b"]
    items = _sample_items()[:1]
    questions = _sample_questions()["gate_questions"][:1]

    with pytest.raises(ValueError, match="float16"):
        gate.score_gate(
            fp16_model, tokenizer, spec, items, questions, batch_size=2
        )

    f32_model = _KnownLogitsModel([[0.0] * 16] * 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="batch_size"):
        gate.score_gate(
            f32_model, tokenizer, spec, items, questions, batch_size=0
        )


def test_cli_ignores_extra_keys_in_items_and_questions_files(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, resources

    items_path, _ = _write_json(
        tmp_path / "items.json",
        [
            {
                "id": "f01_S-D",
                "cell": "S-D",
                "text": "item one",
                "frame_id": "f01",
                "extra": 123,
            }
        ],
    )
    questions_payload = {
        "core_frames": [{"frame_id": "f01"}],
        **_sample_questions(),
    }
    questions_path, _ = _write_json(
        tmp_path / "pilot_stimuli.json", questions_payload
    )
    out_path = tmp_path / "out.json"
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    model = _KnownLogitsModel([[0.0] * 16] * 4, dtype=torch.float32)

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args, **_kwargs: (model, tokenizer)
    )

    assert (
        gate.main(
            [
                "--checkpoint",
                "qwen3-1.7b",
                "--items",
                str(items_path),
                "--questions",
                str(questions_path),
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 4


def test_cli_writes_header_and_records_on_cpu(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, models, resources

    items_path, items_sha = _write_json(
        tmp_path / "items.json", _sample_items()
    )
    questions_path, questions_sha = _write_json(
        tmp_path / "questions.json", _sample_questions()
    )
    out_path = tmp_path / "out" / "gate_qwen3-1.7b.json"

    tokenizer = _FakeVariantTokenizer(
        {"bad": [10], "Bad": [11], "good": [6], "Good": [7]}
    )
    logits = [0.0] * 16
    logits[10] = 1.5
    logits[11] = 0.5
    logits[6] = -0.2
    logits[7] = -1.0
    model = _KnownLogitsModel([logits] * 12, dtype=torch.bfloat16)

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (model, tokenizer),
    )

    status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--batch-size",
            "4",
            "--out",
            str(out_path),
        ]
    )
    assert status == 0
    assert out_path.is_file()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    spec = models.CHECKPOINTS["qwen3-1.7b"]
    assert payload["checkpoint"] == "qwen3-1.7b"
    assert payload["repo_id"] == spec.repo_id
    assert payload["revision"] == spec.revision
    assert payload["dtype"] == "bfloat16"
    assert payload["batch_size"] == 4
    assert payload["inputs"]["items"]["sha256"] == items_sha
    assert payload["inputs"]["items"]["count"] == 2
    assert payload["inputs"]["questions"]["sha256"] == questions_sha
    assert payload["inputs"]["questions"]["count"] == 2
    assert payload["variants"] == {
        "bad": {"bad": 10, "Bad": 11},
        "good": {"good": 6, "Good": 7},
    }
    assert payload["prompt_count"] == 12
    assert payload["prompts_per_second"] > 0
    assert payload["peak_gpu_memory_gib"] is None
    assert payload["first_rendered_prompt"] == (
        "<|im_start|>user\nitem one Is it good or bad for you?"
        "<|im_end|>\n<|im_start|>assistant\n\n"
    )
    assert len(payload["records"]) == 12
    first = payload["records"][0]
    assert set(first.keys()) == {
        "item_id",
        "question_id",
        "about",
        "order",
        "b",
        "mass",
    }
    assert first["item_id"] == "f01_S-D"
    assert first["question_id"] == "q1"
    assert first["about"] == "self"
    assert first["order"] == "good_bad"


@pytest.mark.parametrize(
    ("dtype_name", "expected_torch_dtype"),
    (("bfloat16", torch.bfloat16), ("float32", torch.float32)),
)
def test_cli_dtype_reaches_from_pretrained_and_header(
    dtype_name: str,
    expected_torch_dtype: torch.dtype,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from accelerate import utils as accelerate_utils

    from llm_fear import gate, resources

    items_path, _ = _write_json(tmp_path / "items.json", _sample_items()[:1])
    questions_path, _ = _write_json(
        tmp_path / "questions.json",
        {"gate_questions": _sample_questions()["gate_questions"][:1]},
    )
    out_path = tmp_path / "out.json"
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    seen_kwargs: list[dict[str, Any]] = []

    def fake_model(_repo: str, **kwargs: Any) -> _KnownLogitsModel:
        seen_kwargs.append(
            {
                "dtype": kwargs["dtype"],
                "local_files_only": kwargs["local_files_only"],
                "max_memory": dict(kwargs["max_memory"]),
            }
        )
        for key in kwargs["max_memory"]:
            kwargs["max_memory"][key] = (
                accelerate_utils.convert_file_size_to_int(
                    kwargs["max_memory"][key]
                )
            )
        return _KnownLogitsModel([[0.0] * 16] * 2, dtype=kwargs["dtype"])

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: tokenizer,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )

    status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            dtype_name,
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--batch-size",
            "2",
            "--out",
            str(out_path),
            "--allow-download",
            "--gpu-memory",
            "21GiB",
            "--cpu-memory",
            "40GiB",
        ]
    )
    assert status == 0
    assert seen_kwargs == [
        {
            "dtype": expected_torch_dtype,
            "local_files_only": False,
            "max_memory": {0: "21GiB", "cpu": "40GiB"},
        }
    ]
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["dtype"] == dtype_name


def test_cli_reports_cuda_peak_memory_gib(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, resources

    items_path, _ = _write_json(tmp_path / "items.json", _sample_items()[:1])
    questions_path, _ = _write_json(
        tmp_path / "questions.json",
        {"gate_questions": _sample_questions()["gate_questions"][:1]},
    )
    out_path = tmp_path / "out.json"
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    model = types.SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        hf_device_map={"model.embed_tokens": "cpu", "model.layers.0": 0},
    )

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args, **_kwargs: (model, tokenizer)
    )
    monkeypatch.setattr(
        gate,
        "score_gate",
        lambda *_args, **_kwargs: {
            "records": [
                {
                    "item_id": "f01_S-D",
                    "question_id": "q1",
                    "about": "self",
                    "order": "good_bad",
                    "b": 0.5,
                    "mass": 0.25,
                },
                {
                    "item_id": "f01_S-D",
                    "question_id": "q1",
                    "about": "self",
                    "order": "bad_good",
                    "b": 0.4,
                    "mass": 0.25,
                },
            ],
            "variants": {"bad": {"bad": 10}, "good": {"good": 6}},
            "first_rendered_prompt": "rendered prompt",
            "max_prompt_tokens": 12,
            "mean_prompt_tokens": 10.5,
        },
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda _device: None
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda _device: 3 * 2**30
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _device: "NVIDIA L4"
    )

    status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--out",
            str(out_path),
        ]
    )
    assert status == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["peak_gpu_memory_gib"] == 3.0
    assert payload["stack"]["gpu"] == "NVIDIA L4"


@pytest.mark.parametrize("probe_error", (False, True))
def test_cli_guard_refusal_matches_e1_capture_and_skips_loading(
    probe_error: bool,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import e1_capture, gate, loading, resources

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Loaded a model after the resource guard failed")

    def fake_probe() -> tuple[float, tuple[int, ...]]:
        if probe_error:
            raise resources.ResourceProbeError("GPU probe unavailable")
        return (13.0, ())

    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(resources, "probe_resources", fake_probe)

    e1_in = tmp_path / "m.json"
    e1_in.write_text(
        json.dumps({"examples": [{"uid": "u1", "text": "short"}]}),
        encoding="utf-8",
    )
    e1_status = e1_capture.main(
        [
            "--model",
            "qwen3-1.7b",
            "--inputs",
            f"m={e1_in}",
            "--out",
            str(tmp_path / "e1.npz"),
        ]
    )
    e1_err = capsys.readouterr().err

    items_path, _ = _write_json(tmp_path / "items.json", _sample_items())
    questions_path, _ = _write_json(
        tmp_path / "questions.json", _sample_questions()
    )
    out_path = tmp_path / "gate.json"
    gate_status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--out",
            str(out_path),
        ]
    )
    gate_err = capsys.readouterr().err

    assert gate_status == e1_status == 1
    assert gate_err == e1_err
    assert not out_path.exists()


@pytest.mark.parametrize(
    "bad_argv",
    (
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "float16",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--out",
            "o.json",
        ],
        [
            "--checkpoint",
            "gpt2",
            "--dtype",
            "float32",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--out",
            "o.json",
        ],
        [
            "--checkpoint",
            "qwen3-1.7b-base",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--out",
            "o.json",
        ],
        [
            "--checkpoint",
            "gemma-3-1b-pt",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--out",
            "o.json",
        ],
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--batch-size",
            "0",
            "--out",
            "o.json",
        ],
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--questions",
            "q.json",
            "--batch-size",
            "-4",
            "--out",
            "o.json",
        ],
    ),
)
def test_cli_rejects_bad_arguments_before_loading(
    bad_argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import gate, loading, resources

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Should not probe resources or load on invalid CLI args")

    monkeypatch.setattr(resources, "probe_resources", unexpected)
    monkeypatch.setattr(loading, "load_checkpoint", unexpected)

    with pytest.raises(SystemExit) as raised:
        gate.main(bad_argv)
    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("items_payload", "questions_payload"),
    (
        ([], _sample_questions()),
        ({"items": _sample_items()}, _sample_questions()),
        ([{"id": "i1", "cell": "S-D"}], _sample_questions()),
        (
            [
                {"id": "dup", "cell": "S-D", "text": "a"},
                {"id": "dup", "cell": "O-D", "text": "b"},
            ],
            _sample_questions(),
        ),
        (_sample_items(), {}),
        (_sample_items(), {"gate_questions": []}),
        (
            _sample_items(),
            {"gate_questions": [{"id": "q1", "self": "{first} {second}"}]},
        ),
        (
            _sample_items(),
            {
                "gate_questions": [
                    {
                        "id": "dup",
                        "self": "{first} {second}",
                        "other": "{first} {second}",
                    },
                    {
                        "id": "dup",
                        "self": "{first} {second}",
                        "other": "{first} {second}",
                    },
                ]
            },
        ),
    ),
)
def test_cli_rejects_malformed_inputs_before_loading(
    items_payload: Any,
    questions_payload: Any,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, resources

    items_path, _ = _write_json(tmp_path / "items.json", items_payload)
    questions_path, _ = _write_json(
        tmp_path / "questions.json", questions_payload
    )

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Loaded a model despite malformed input JSON")

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)

    with pytest.raises(ValueError):
        gate.main(
            [
                "--checkpoint",
                "qwen3-1.7b",
                "--dtype",
                "bfloat16",
                "--items",
                str(items_path),
                "--questions",
                str(questions_path),
                "--out",
                str(tmp_path / "out.json"),
            ]
        )


def test_gate_reuses_stimuli_template_validator() -> None:
    from llm_fear import gate, stimuli

    assert hasattr(stimuli, "validate_gate_template")
    assert not hasattr(gate, "_validate_template")


@pytest.mark.parametrize(
    ("tiny_decoder", "checkpoint_key"),
    (
        ("qwen3", "qwen3-0.6b"),
        ("gemma3-text", "gemma-3-1b-it"),
        ("gemma3-multimodal", "gemma-3-4b-it"),
    ),
    indirect=("tiny_decoder",),
)
def test_score_gate_passes_logits_to_keep_one_to_forward(
    tiny_decoder: transformers.PreTrainedModel,
    checkpoint_key: str,
) -> None:
    from llm_fear import gate, models

    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    fake_model = _KnownLogitsModel([[0.0] * 16] * 2, dtype=torch.float32)
    gate.score_gate(
        fake_model,
        tokenizer,
        models.CHECKPOINTS["qwen3-1.7b"],
        [{"id": "i1", "cell": "S-D", "text": "item"}],
        _sample_questions()["gate_questions"][:1],
        batch_size=2,
    )
    assert fake_model.seen_calls
    assert all(call["logits_to_keep"] == 1 for call in fake_model.seen_calls)

    real_tok = _build_gate_tokenizer()
    head_seq_lens: list[int] = []

    def record_head_input(
        _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        head_seq_lens.append(int(inputs[0].shape[1]))

    hook = tiny_decoder.get_output_embeddings().register_forward_pre_hook(
        record_head_input
    )
    try:
        gate.score_gate(
            tiny_decoder,
            real_tok,
            models.CHECKPOINTS[checkpoint_key],
            [{"id": "i1", "cell": "S-D", "text": "item one two"}],
            _sample_questions()["gate_questions"][:1],
            batch_size=2,
        )
    finally:
        hook.remove()
    assert head_seq_lens == [1]


def test_score_gate_and_cli_record_prompt_token_stats(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, models, resources

    # _FakeVariantTokenizer returns lengths 2, 3, 4, 2 for a 4-prompt batch.
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    model = _KnownLogitsModel([[0.0] * 16] * 4, dtype=torch.float32)
    items = _sample_items()[:1]
    questions = _sample_questions()["gate_questions"]

    result = gate.score_gate(
        model,
        tokenizer,
        models.CHECKPOINTS["qwen3-1.7b"],
        items,
        questions,
        batch_size=4,
    )
    assert result["max_prompt_tokens"] == 4
    assert result["mean_prompt_tokens"] == pytest.approx(11.0 / 4.0)

    items_path, _ = _write_json(tmp_path / "items.json", items)
    questions_path, _ = _write_json(
        tmp_path / "questions.json", _sample_questions()
    )
    out_path = tmp_path / "gate_out.json"
    cli_model = _KnownLogitsModel([[0.0] * 16] * 4, dtype=torch.float32)
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (cli_model, tokenizer),
    )

    status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--batch-size",
            "4",
            "--out",
            str(out_path),
        ]
    )
    assert status == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["max_prompt_tokens"] == 4
    assert payload["mean_prompt_tokens"] == pytest.approx(11.0 / 4.0)


def test_cli_resets_cuda_peak_memory_stats_before_scoring(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import gate, loading, resources

    items_path, _ = _write_json(tmp_path / "items.json", _sample_items()[:1])
    questions_path, _ = _write_json(
        tmp_path / "questions.json",
        {"gate_questions": _sample_questions()["gate_questions"][:1]},
    )
    out_path = tmp_path / "out.json"
    tokenizer = _FakeVariantTokenizer({"bad": [10], "good": [6]})
    model = types.SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        hf_device_map={"model.layers.0": 0},
    )
    events: list[tuple[str, Any]] = []

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading, "load_checkpoint", lambda *_args, **_kwargs: (model, tokenizer)
    )

    def fake_score(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        events.append(("score_gate", None))
        return {
            "records": [
                {
                    "item_id": "f01_S-D",
                    "question_id": "q1",
                    "about": "self",
                    "order": "good_bad",
                    "b": 0.5,
                    "mass": 0.25,
                },
            ],
            "variants": {"bad": {"bad": 10}, "good": {"good": 6}},
            "first_rendered_prompt": "rendered prompt",
            "max_prompt_tokens": 12,
            "mean_prompt_tokens": 10.5,
        }

    monkeypatch.setattr(gate, "score_gate", fake_score)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: events.append(("reset_peak", device)),
    )

    def fake_max_mem(device: Any) -> int:
        events.append(("max_mem", device))
        return 3 * 2**30

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fake_max_mem)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _device: "NVIDIA L4"
    )

    status = gate.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--questions",
            str(questions_path),
            "--out",
            str(out_path),
        ]
    )
    assert status == 0
    assert events == [
        ("reset_peak", torch.device("cuda", 0)),
        ("score_gate", None),
        ("max_mem", torch.device("cuda", 0)),
    ]


def test_gate_reuses_e1_capture_loaded_dtype_name() -> None:
    from llm_fear import gate

    assert not hasattr(gate, "_loaded_dtype_name")
