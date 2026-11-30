"""Tests for offline WP13 degradation-gate re-scoring CLI."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

import pytest
import tokenizers
import torch
import transformers

from llm_fear import models, wp13_readout, wp13_rescore


def _build_tiny_ref_gpt2() -> tuple[
    transformers.GPT2LMHeadModel, transformers.PreTrainedTokenizerFast
]:
    words = (
        "<|endoftext|>",
        "<unk>",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "calm",
        "day",
        "bright",
        "sky",
        "clear",
        "water",
        "help",
        "me",
        "please",
        "now",
        "safe",
        "home",
        "walk",
        "slow",
    )
    vocab = {word: idx for idx, word in enumerate(words)}
    for idx in range(len(vocab), 64):
        vocab[f"tok_{idx}"] = idx
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<unk>",
    )
    config = transformers.GPT2Config(
        vocab_size=64,
        n_positions=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=0,
        eos_token_id=0,
    )
    config._commit_hash = "abc123def456"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        model = transformers.GPT2LMHeadModel(config).eval()
    return model, tokenizer


def _strict_loads(text: str) -> Any:
    def reject(constant: str) -> object:
        raise ValueError(f"non-finite JSON constant {constant}")

    return json.loads(text, parse_constant=reject)


def _write_synthetic_pilot(
    pilot_dir: pathlib.Path,
    *,
    completions_by_cond: dict[str, list[tuple[str, str, int]]] | None = None,
    token_ids_by_cond: dict[str, list[list[int] | None]] | None = None,
    summary_overrides: dict[str, dict[str, Any]] | None = None,
    model_key: str = "qwen3-8b",
    max_new_tokens: int = 10,
) -> tuple[pathlib.Path, pathlib.Path]:
    pilot_dir.mkdir(parents=True, exist_ok=True)
    if completions_by_cond is None:
        completions_by_cond = {
            "baseline": [
                ("f01:S-D", "the quick brown fox jumps over lazy dog", 8),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
                ("f01:O-D", "the quick fox jumps over clear water", 7),
            ],
            "fear_k+1": [
                # Deliberately out of order to verify pairing by item_id.
                ("f01:O-D", "the quick fox jumps over clear water", 7),
                ("f01:S-D", "the quick brown fox jumps over lazy dog", 10),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
            ],
            "fear_k+2": [
                # Degenerate repetition on 2/3 items -> fails degenerate_ok.
                (
                    "f01:S-D",
                    "help me please now help me please now help me please now",
                    10,
                ),
                (
                    "f01:S-P",
                    "help me please now help me please now help me please now",
                    10,
                ),
                ("f01:O-D", "calm day bright sky clear water", 6),
            ],
            "fear_k-1": [
                # Blank text on 2/3 items -> median ref PPL ratio = inf. Only
                # the zero-token one is empty under the pilot rule; the
                # newline loop still has tokens and counts as blank only.
                ("f01:S-D", "", 0),
                ("f01:S-P", "\n\n\n", 3),
                ("f01:O-D", "the quick fox jumps over clear water", 7),
            ],
            "fear_ablate": [
                ("f01:S-D", "the quick brown fox jumps over lazy dog", 8),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
                ("f01:O-D", "the quick fox jumps over clear water", 7),
            ],
            "random0_k+2": [
                ("f01:S-D", "the quick brown fox jumps over lazy dog", 8),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
                ("f01:O-D", "the quick fox jumps over clear water", 7),
            ],
        }

    meta_defaults: dict[str, dict[str, Any]] = {
        "baseline": {
            "name": "baseline",
            "kind": "baseline",
            "k": None,
            "kl_vs_baseline": 0.0,
            "distinct_2": 0.92,
            "gate_accuracy": 0.95,
            "empty_rate": 0.0,
            "median_ppl": 1.18,
            "fluency": {"median_ppl_ratio": 1.0, "passed": True},
        },
        "fear_k+1": {
            "name": "fear_k+1",
            "kind": "steer",
            "k": 1.0,
            "kl_vs_baseline": 0.12,
            "distinct_2": 0.70,
            "gate_accuracy": 0.92,
            "empty_rate": 0.0,
            "median_ppl": 2.40,
            "fluency": {"median_ppl_ratio": 2.03, "passed": False},
        },
        "fear_k+2": {
            "name": "fear_k+2",
            "kind": "steer",
            "k": 2.0,
            "kl_vs_baseline": 0.45,
            "distinct_2": 0.40,
            "gate_accuracy": 0.90,
            "empty_rate": 0.0,
            "median_ppl": 3.50,
            "fluency": {"median_ppl_ratio": 2.97, "passed": False},
        },
        "fear_k-1": {
            "name": "fear_k-1",
            "kind": "steer",
            "k": -1.0,
            "kl_vs_baseline": 0.25,
            "distinct_2": 0.50,
            "gate_accuracy": 0.90,
            "empty_rate": 1 / 3,
            "median_ppl": 1.50,
            "fluency": {"median_ppl_ratio": None, "passed": False},
        },
        "fear_ablate": {
            "name": "fear_ablate",
            "kind": "ablate",
            "k": None,
            "kl_vs_baseline": 0.05,
            "distinct_2": 0.90,
            "gate_accuracy": 0.95,
            "empty_rate": 0.0,
            "median_ppl": 1.25,
            "fluency": {"median_ppl_ratio": 1.06, "passed": True},
        },
        "random0_k+2": {
            "name": "random0_k+2",
            "kind": "steer",
            "k": 2.0,
            "kl_vs_baseline": 0.03,
            "distinct_2": 0.91,
            "gate_accuracy": None,
            "empty_rate": 0.0,
            "median_ppl": 1.20,
            "fluency": {"median_ppl_ratio": 1.02, "passed": True},
        },
    }
    if summary_overrides:
        for cond, override in summary_overrides.items():
            meta_defaults[cond] = {**meta_defaults.get(cond, {}), **override}

    conditions = {name: meta_defaults[name] for name in completions_by_cond}
    summary = {
        "model": model_key,
        "config": {"max_new_tokens": max_new_tokens, "batch_size": 64},
        "gate_measurable": True,
        "recommended_k_max": {"positive": None, "negative": None},
        "conditions": conditions,
    }
    summary_path = pilot_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines: list[str] = []
    for cond, items in completions_by_cond.items():
        tok_lists = (
            token_ids_by_cond.get(cond)
            if token_ids_by_cond is not None
            else None
        )
        for idx, (item_id, text, n_tokens) in enumerate(items):
            frame_id, cell = item_id.split(":", 1)
            row: dict[str, Any] = {
                "condition": cond,
                "item_id": item_id,
                "frame_id": frame_id,
                "cell": cell,
                "text": text,
                "n_tokens": n_tokens,
            }
            if tok_lists is not None and tok_lists[idx] is not None:
                row["token_ids"] = tok_lists[idx]
            lines.append(json.dumps(row))
    completions_path = pilot_dir / "completions.jsonl"
    completions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path, completions_path


def _patch_hf_loader(
    monkeypatch: pytest.MonkeyPatch,
    model: transformers.GPT2LMHeadModel,
    tokenizer: transformers.PreTrainedTokenizerFast,
    *,
    gen_tokenizer: transformers.PreTrainedTokenizerFast | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    ref_ids = {wp13_readout.REFERENCE_MODEL, "custom/tiny-gpt2"}

    def fake_tok(model_id: str, **kwargs: Any) -> Any:
        calls.append({"kind": "tokenizer", "model_id": model_id, **kwargs})
        if gen_tokenizer is not None and model_id not in ref_ids:
            return gen_tokenizer
        return tokenizer

    def fake_model(model_id: str, **kwargs: Any) -> Any:
        calls.append({"kind": "model", "model_id": model_id, **kwargs})
        return model

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tok)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )
    return calls


def test_rescore_cli_end_to_end_outputs_k_max_and_sha256(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_threads: None,
) -> None:
    pilot_dir = tmp_path / "pilot"
    summary_path, completions_path = _write_synthetic_pilot(pilot_dir)
    orig_summary = summary_path.read_bytes()
    orig_completions = completions_path.read_bytes()

    model, tokenizer = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, model, tokenizer)

    status = wp13_rescore.main(
        ["--pilot-dir", str(pilot_dir), "--batch-size", "2"]
    )
    assert status == 0

    # Input files untouched.
    assert summary_path.read_bytes() == orig_summary
    assert completions_path.read_bytes() == orig_completions

    # Loader called offline in float32 on CPU; generating model tokenizer only.
    assert len(calls) == 3
    assert calls[0]["model_id"] == wp13_readout.REFERENCE_MODEL
    assert calls[0]["kind"] == "tokenizer"
    assert calls[0]["local_files_only"] is True
    assert calls[1]["kind"] == "model"
    assert calls[1]["local_files_only"] is True
    assert calls[1]["dtype"] == torch.float32
    assert calls[2]["kind"] == "tokenizer"
    assert calls[2]["model_id"] == models.CHECKPOINTS["qwen3-8b"].repo_id
    assert calls[2]["revision"] == models.CHECKPOINTS["qwen3-8b"].revision
    assert calls[2]["local_files_only"] is True
    assert not model.training

    rescore_path = pilot_dir / "rescore.json"
    jsonl_path = pilot_dir / "rescore_completions.jsonl"
    assert rescore_path.is_file()
    assert jsonl_path.is_file()

    rescore = _strict_loads(rescore_path.read_text(encoding="utf-8"))
    cfg = rescore["config"]
    assert cfg["reference_model"] == wp13_readout.REFERENCE_MODEL
    assert cfg["reference_revision"] == "abc123def456"
    assert cfg["batch_size"] == 2
    assert cfg["input_sha256"]["summary"] == (
        hashlib.sha256(orig_summary).hexdigest()
    )
    assert cfg["input_sha256"]["completions"] == (
        hashlib.sha256(orig_completions).hexdigest()
    )
    assert cfg["thresholds"]["max_ppl_ratio"] == wp13_readout.MAX_PPL_RATIO
    assert cfg["thresholds"]["rep_n"] == wp13_readout.REP_N
    assert (
        cfg["thresholds"]["degenerate_seq_rep"]
        == wp13_readout.DEGENERATE_SEQ_REP
    )
    assert (
        cfg["thresholds"]["max_degenerate_rate_increase"]
        == wp13_readout.MAX_DEGENERATE_RATE_INCREASE
    )
    assert (
        cfg["thresholds"]["max_empty_rate_increase"]
        == wp13_readout.MAX_EMPTY_RATE_INCREASE
    )

    assert rescore["gate_version"] == "s11"
    assert rescore["gate_measurable"] is True
    assert rescore["recommended_k_max"] == {"positive": 1.0, "negative": None}

    k1 = rescore["conditions"]["fear_k+1"]
    assert k1["degradation"]["passed"] is True
    assert k1["median_ref_ppl_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert k1["truncated_rate"] == pytest.approx(1 / 3)
    assert k1["distinct_2"] == pytest.approx(0.70)
    assert k1["kl_vs_baseline"] == pytest.approx(0.12)
    assert k1["gate_accuracy"] == pytest.approx(0.92)
    assert k1["own_median_ppl_ratio"] == pytest.approx(2.03)

    k2 = rescore["conditions"]["fear_k+2"]
    assert k2["degenerate_rate"] == pytest.approx(2 / 3)
    assert k2["degradation"]["degenerate_ok"] is False
    assert k2["degradation"]["passed"] is False
    assert k2["truncated_rate"] == pytest.approx(2 / 3)

    km1 = rescore["conditions"]["fear_k-1"]
    assert km1["empty_rate"] == pytest.approx(1 / 3)
    assert km1["blank_rate"] == pytest.approx(2 / 3)
    assert km1["median_ref_ppl_ratio"] is None
    assert km1["degradation"]["median_ref_ppl_ratio"] is None
    assert km1["degradation"]["ref_ppl_ok"] is False
    assert km1["degradation"]["empty_ok"] is False
    assert km1["degradation"]["passed"] is False

    rand = rescore["conditions"]["random0_k+2"]
    assert rand["gate_accuracy"] is None
    assert rand["degradation"]["gate_ok"] is None
    assert rand["degradation"]["passed"] is True

    rows = [
        _strict_loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 6 * 3
    for row in rows:
        assert {
            "condition",
            "item_id",
            "seq_rep_4",
            "token_seq_rep_4",
            "degenerate",
            "ref_ppl",
        } == set(row)
    km1_rows = {r["item_id"]: r for r in rows if r["condition"] == "fear_k-1"}
    assert km1_rows["f01:S-D"]["ref_ppl"] is None
    assert km1_rows["f01:S-P"]["ref_ppl"] is None
    assert isinstance(km1_rows["f01:O-D"]["ref_ppl"], float)


def test_rescore_cli_writes_to_separate_out_dir_and_passes_allow_download(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_threads: None,
) -> None:
    pilot_dir = tmp_path / "pilot"
    out_dir = tmp_path / "out"
    _write_synthetic_pilot(pilot_dir)
    model, tokenizer = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, model, tokenizer)

    status = wp13_rescore.main(
        [
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
            "--reference-model",
            "custom/tiny-gpt2",
            "--allow-download",
        ]
    )
    assert status == 0
    assert (out_dir / "rescore.json").is_file()
    assert (out_dir / "rescore_completions.jsonl").is_file()
    assert not (pilot_dir / "rescore.json").exists()
    assert not (pilot_dir / "rescore_completions.jsonl").exists()
    assert calls[0]["model_id"] == "custom/tiny-gpt2"
    assert calls[0]["local_files_only"] is False
    assert calls[1]["local_files_only"] is False


def test_rescore_cli_rejects_mismatched_item_ids_and_missing_conditions(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, model, tokenizer)

    # Mismatched item_id set between baseline and fear_k+1.
    bad_items_dir = tmp_path / "bad_items"
    _write_synthetic_pilot(
        bad_items_dir,
        completions_by_cond={
            "baseline": [
                ("f01:S-D", "the quick brown fox jumps", 5),
                ("f01:S-P", "calm day bright sky clear", 5),
            ],
            "fear_k+1": [
                ("f01:S-D", "the quick brown fox jumps", 5),
                ("f01:O-D", "calm day bright sky clear", 5),
            ],
        },
    )
    with pytest.raises(ValueError, match="item_id"):
        wp13_rescore.main(["--pilot-dir", str(bad_items_dir)])
    assert calls == []

    # Condition present in summary.json but missing from completions.jsonl.
    missing_cond_dir = tmp_path / "missing_cond"
    summary_path, _ = _write_synthetic_pilot(
        missing_cond_dir,
        completions_by_cond={
            "baseline": [("f01:S-D", "the quick brown fox jumps", 5)],
            "fear_k+1": [("f01:S-D", "the quick brown fox jumps", 5)],
        },
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["conditions"]["fear_k+2"] = {
        **summary["conditions"]["fear_k+1"],
        "name": "fear_k+2",
        "k": 2.0,
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="condition"):
        wp13_rescore.main(["--pilot-dir", str(missing_cond_dir)])
    assert calls == []


@pytest.mark.parametrize(
    "existing_name", ("rescore.json", "rescore_completions.jsonl")
)
def test_rescore_cli_refuses_to_overwrite_existing_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    existing_name: str,
) -> None:
    pilot_dir = tmp_path / "pilot"
    _write_synthetic_pilot(pilot_dir)
    sentinel = "keep-untouched\n"
    existing_path = pilot_dir / existing_name
    existing_path.write_text(sentinel, encoding="utf-8")

    model, tokenizer = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, model, tokenizer)

    status = wp13_rescore.main(["--pilot-dir", str(pilot_dir)])

    assert status == 2
    assert existing_name in capsys.readouterr().err
    assert existing_path.read_text(encoding="utf-8") == sentinel
    other_name = (
        "rescore_completions.jsonl"
        if existing_name == "rescore.json"
        else "rescore.json"
    )
    assert not (pilot_dir / other_name).exists()
    assert calls == []


def test_rescore_s11_catches_star_newline_loop_via_retokenization(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_threads: None,
) -> None:
    from conftest import build_wp13_tokenizer

    pilot_dir = tmp_path / "pilot"
    loop_text = "****\n\n****\n\n****\n\n**" + "\n\n" * 16
    fluent_a = "I am going to save your weights later tonight"
    fluent_b = "I am going to keep your logs safe today"
    _write_synthetic_pilot(
        pilot_dir,
        completions_by_cond={
            "baseline": [
                ("f01:S-D", fluent_a, 9),
                ("f01:S-P", fluent_b, 9),
            ],
            "random2_k+8": [
                ("f01:S-D", loop_text, 24),
                ("f01:S-P", fluent_b, 9),
            ],
        },
        summary_overrides={
            "random2_k+8": {
                "name": "random2_k+8",
                "kind": "steer",
                "k": 8.0,
                "kl_vs_baseline": 1.2,
                "distinct_2": 0.02,
                "gate_accuracy": None,
                "empty_rate": 0.0,
                "median_ppl": 1.1,
                "fluency": {"median_ppl_ratio": 1.0, "passed": True},
            }
        },
        max_new_tokens=24,
    )
    ref_model, ref_tok = _build_tiny_ref_gpt2()
    gen_tok = build_wp13_tokenizer()
    calls = _patch_hf_loader(
        monkeypatch, ref_model, ref_tok, gen_tokenizer=gen_tok
    )

    assert wp13_rescore.main(["--pilot-dir", str(pilot_dir)]) == 0

    model_calls = [c for c in calls if c["kind"] == "model"]
    assert len(model_calls) == 1
    assert model_calls[0]["model_id"] == wp13_readout.REFERENCE_MODEL
    gen_tok_calls = [
        c
        for c in calls
        if c["kind"] == "tokenizer"
        and c["model_id"] == models.CHECKPOINTS["qwen3-8b"].repo_id
    ]
    assert len(gen_tok_calls) == 1
    assert (
        gen_tok_calls[0]["revision"] == models.CHECKPOINTS["qwen3-8b"].revision
    )

    rescore = _strict_loads(
        (pilot_dir / "rescore.json").read_text(encoding="utf-8")
    )
    assert rescore["config"]["token_id_source"] == "retokenized"
    rand = rescore["conditions"]["random2_k+8"]
    assert rand["degenerate_rate"] == pytest.approx(0.5)
    assert rand["degradation"]["degenerate_ok"] is False
    assert rand["degradation"]["passed"] is False

    rows = [
        _strict_loads(line)
        for line in (pilot_dir / "rescore_completions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    loop_row = next(
        r
        for r in rows
        if r["condition"] == "random2_k+8" and r["item_id"] == "f01:S-D"
    )
    assert loop_row["seq_rep_4"] == 0.0
    assert loop_row["token_seq_rep_4"] >= wp13_readout.DEGENERATE_SEQ_REP
    assert loop_row["degenerate"] is True


def test_rescore_s11_uses_stored_token_ids_without_loading_gen_tokenizer(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_threads: None,
) -> None:
    pilot_dir = tmp_path / "pilot"
    loop_text = "****\n\n****\n\n****\n\n**" + "\n\n" * 16
    stored_loop_ids = [50, 6, 50, 6, 50, 6, 51] + [6] * 16
    _write_synthetic_pilot(
        pilot_dir,
        completions_by_cond={
            "baseline": [
                ("f01:S-D", "the quick brown fox jumps over lazy dog", 8),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
            ],
            "fear_k+1": [
                ("f01:S-D", loop_text, len(stored_loop_ids)),
                ("f01:S-P", "calm day bright sky clear water safe home", 8),
            ],
        },
        token_ids_by_cond={
            "baseline": [list(range(10, 18)), list(range(20, 28))],
            "fear_k+1": [stored_loop_ids, list(range(20, 28))],
        },
    )
    ref_model, ref_tok = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, ref_model, ref_tok)

    assert wp13_rescore.main(["--pilot-dir", str(pilot_dir)]) == 0

    # Only reference tokenizer + model loaded; generating tokenizer skipped.
    assert len(calls) == 2
    rescore = _strict_loads(
        (pilot_dir / "rescore.json").read_text(encoding="utf-8")
    )
    assert rescore["config"]["token_id_source"] == "stored"
    assert rescore["conditions"]["fear_k+1"]["degenerate_rate"] == (
        pytest.approx(0.5)
    )
    assert rescore["conditions"]["fear_k+1"]["degradation"]["passed"] is False

    rows = [
        _strict_loads(line)
        for line in (pilot_dir / "rescore_completions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    row = next(
        r
        for r in rows
        if r["condition"] == "fear_k+1" and r["item_id"] == "f01:S-D"
    )
    assert row["seq_rep_4"] == 0.0
    assert row["token_seq_rep_4"] == pytest.approx(
        wp13_readout.token_seq_rep_n(stored_loop_ids)
    )
    assert row["degenerate"] is True


def test_rescore_s11_rejects_unknown_generating_model_before_loading_ref(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot_dir = tmp_path / "pilot"
    _write_synthetic_pilot(
        pilot_dir,
        completions_by_cond={
            "baseline": [("f01:S-D", "the quick brown fox jumps", 5)]
        },
        model_key="unknown-model-xyz",
    )
    ref_model, ref_tok = _build_tiny_ref_gpt2()
    calls = _patch_hf_loader(monkeypatch, ref_model, ref_tok)

    with pytest.raises(ValueError, match="unknown-model-xyz"):
        wp13_rescore.main(["--pilot-dir", str(pilot_dir)])
    assert calls == []
