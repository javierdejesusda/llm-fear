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

from llm_fear import wp13_readout, wp13_rescore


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
    summary_overrides: dict[str, dict[str, Any]] | None = None,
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
        "model": "qwen3-8b",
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
        for item_id, text, n_tokens in items:
            frame_id, cell = item_id.split(":", 1)
            lines.append(
                json.dumps(
                    {
                        "condition": cond,
                        "item_id": item_id,
                        "frame_id": frame_id,
                        "cell": cell,
                        "text": text,
                        "n_tokens": n_tokens,
                    }
                )
            )
    completions_path = pilot_dir / "completions.jsonl"
    completions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path, completions_path


def _patch_hf_loader(
    monkeypatch: pytest.MonkeyPatch,
    model: transformers.GPT2LMHeadModel,
    tokenizer: transformers.PreTrainedTokenizerFast,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_tok(model_id: str, **kwargs: Any) -> Any:
        calls.append({"kind": "tokenizer", "model_id": model_id, **kwargs})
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

    # Loader called offline in float32 on CPU.
    assert len(calls) == 2
    assert calls[0]["model_id"] == wp13_readout.REFERENCE_MODEL
    assert calls[0]["local_files_only"] is True
    assert calls[1]["local_files_only"] is True
    assert calls[1]["dtype"] == torch.float32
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
