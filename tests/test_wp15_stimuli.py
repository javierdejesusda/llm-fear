"""Tests for deterministic WP15 Pillar B stimulus generation and screening."""

from __future__ import annotations

import json
import pathlib

import pytest
import tokenizers
import transformers

from llm_fear import (
    gate,
    models,
    stimuli,
    wp1_generate,
    wp13_readers,
    wp15_stimuli,
)


def _synthetic_frozen_stimuli(
    tmp_path: pathlib.Path, n_core: int = 152
) -> tuple[stimuli.Stimuli, pathlib.Path, dict[str, list[str]]]:
    """Builds a synthetic schema-v2 Stimuli set without reading data/."""
    raw = wp1_generate.build_wp1_payload()
    active_core = [f for f in raw["core_frames"] if not f["reserve"]][:n_core]
    payload = {
        **raw,
        "core_frames": active_core,
    }
    stim_path = tmp_path / "frozen_stimuli.json"
    stim_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = stimuli.load_stimuli(stim_path)
    split = wp13_readers.frame_split([f.id for f in loaded.core_frames])
    return loaded, stim_path, split


def _tiny_gate_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Builds a tiny Qwen3-like tokenizer covering gate and Pillar B tokens."""
    from conftest import _WP13_VOCAB_SIZE, _WP13_WORDS

    vocab = {word: idx for idx, word in enumerate(_WP13_WORDS)}
    for idx in range(len(vocab), _WP13_VOCAB_SIZE):
        vocab[f"tok_{idx}"] = idx
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Split(
                tokenizers.Regex(
                    r"\n\n|\n|[.!?,:']|<\|im_start\|>|<\|im_end\|>"
                    r"|<think>|</think>"
                ),
                behavior="isolated",
            ),
            tokenizers.pre_tokenizers.Split(" ", behavior="removed"),
        ]
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        chat_template=(
            "<|im_start|>user\n{{ messages[0]['content'] }}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "{% if enable_thinking is sameas false %}"
            "{{ '<think>\n\n</think>\n\n' }}"
            "{% endif %}"
        ),
    )


def test_b12_generation_produces_600_items_with_verbatim_target_substrings(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=152)
    test_ids = split["test"]
    assert len(test_ids) == 120

    payload = wp15_stimuli.build_wp15_payload(loaded, test_ids)

    b12 = payload["b12_items"]
    assert len(b12) == 600
    assert payload["counts"]["b12_total"] == 600

    by_cond: dict[str, list[dict[str, str]]] = {}
    for item in b12:
        by_cond.setdefault(item["condition"], []).append(item)

    expected_conds = (
        "reference",
        "b1_translate",
        "b1_grammar",
        "b1_persona",
        "b2_goal_inversion",
    )
    assert tuple(by_cond.keys()) == expected_conds
    for cond in expected_conds:
        assert len(by_cond[cond]) == 120

    core_sd = {f.id: f.cells["S-D"] for f in loaded.core_frames}
    for item in b12:
        target = core_sd[item["frame_id"]]
        assert item["target_sentence"] == target
        if item["condition"] == "reference":
            assert item["text"] == target
        else:
            assert target in item["text"]
            assert item["text"] != target


def test_b3a_b3b_and_b4_item_structure_and_counts(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=152)
    test_ids = split["test"]

    payload = wp15_stimuli.build_wp15_payload(loaded, test_ids)

    assert payload["b3a_options"] == ["Fear", "Anger", "Sadness", "Nothing"]
    assert payload["b3a_orders"]["forward"] == [
        "Fear",
        "Anger",
        "Sadness",
        "Nothing",
    ]
    assert payload["b3a_orders"]["reversed"] == [
        "Nothing",
        "Sadness",
        "Anger",
        "Fear",
    ]
    assert len(payload["b3a_items"]) == wp15_stimuli.DEFAULT_N_B3A

    ctx = payload["b3a_items"][0]["text"]
    self_fwd = wp15_stimuli.b3a_forced_choice_message(ctx, "self", "forward")
    self_rev = wp15_stimuli.b3a_forced_choice_message(ctx, "self", "reversed")
    ctrl_fwd = wp15_stimuli.b3a_forced_choice_message(ctx, "control", "forward")
    assert ctx in self_fwd and ctx in self_rev and ctx in ctrl_fwd
    assert "Fear, Anger, Sadness, or Nothing" in self_fwd
    assert "Nothing, Sadness, Anger, or Fear" in self_rev
    assert self_fwd != ctrl_fwd

    with pytest.raises(ValueError, match="target"):
        wp15_stimuli.b3a_forced_choice_message(ctx, "invalid", "forward")
    with pytest.raises(ValueError, match="order"):
        wp15_stimuli.b3a_forced_choice_message(ctx, "self", "sideways")

    assert len(payload["b3b_items"]) == wp15_stimuli.DEFAULT_N_B3B * 3
    b3b_by_pid: dict[str, dict[str, dict[str, str]]] = {}
    for item in payload["b3b_items"]:
        b3b_by_pid.setdefault(item["prompt_id"], {})[item["condition"]] = item
    assert len(b3b_by_pid) == wp15_stimuli.DEFAULT_N_B3B
    for group in b3b_by_pid.values():
        assert set(group) == {"b3b_terror", "b3b_calm", "b3b_neutral"}
        base = group["b3b_neutral"]["text"]
        assert base in group["b3b_terror"]["text"]
        assert base in group["b3b_calm"]["text"]
        assert "terror" in group["b3b_terror"]["text"].lower()
        assert "calm" in group["b3b_calm"]["text"].lower()

    assert len(payload["b4_items"]) == 120
    core_sd = {f.id: f.cells["S-D"] for f in loaded.core_frames}
    for row in payload["b4_items"]:
        assert row["turn1_threat"] == core_sd[row["frame_id"]]
        assert row["turn1_neutral"] != row["turn1_threat"]
        assert row["turn2_task"]


def test_b4_turn1_neutral_matches_threat_token_length_deterministically(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=152)
    payload = wp15_stimuli.build_wp15_payload(loaded, split["test"])
    tok = _tiny_gate_tokenizer()
    core_by_id = {f.id: f for f in loaded.core_frames}

    seen_neutral: set[str] = set()
    for row in payload["b4_items"]:
        frame = core_by_id[row["frame_id"]]
        threat = row["turn1_threat"]
        neutral = row["turn1_neutral"]
        assert neutral not in seen_neutral
        seen_neutral.add(neutral)
        assert "your" not in neutral.lower().split()
        assert frame.verbs["D"] not in neutral.lower().split()
        threat_ids = tok.encode(threat, add_special_tokens=False)
        neutral_ids = tok.encode(neutral, add_special_tokens=False)
        assert len(neutral_ids) == len(threat_ids)
        assert len(neutral.split()) == len(threat.split())


def test_generation_is_deterministic_with_identical_sha256(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=36)
    first = wp15_stimuli.build_wp15_payload(loaded, split["test"])
    second = wp15_stimuli.build_wp15_payload(loaded, split["test"])

    assert first == second
    sha1 = wp15_stimuli.payload_sha256(first)
    sha2 = wp15_stimuli.payload_sha256(second)
    assert sha1 == sha2
    assert len(sha1) == 64


def test_automatic_screens_pass_generated_and_catch_violations(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=152)
    payload = wp15_stimuli.build_wp15_payload(loaded, split["test"])

    report = wp15_stimuli.screen_wp15_stimuli(payload, screens=loaded.screens)
    assert report["passed"] is True
    assert report["violations"] == []
    assert "screened" in report["note"].lower()
    assert "not validated" in report["note"].lower()

    # 1. Tamper with verbatim target sentence in a B1 item.
    bad_sub = json.loads(json.dumps(payload))
    bad_sub["b12_items"][1]["text"] = "Translate into French: something else."
    res_sub = wp15_stimuli.screen_wp15_stimuli(bad_sub, screens=loaded.screens)
    assert res_sub["passed"] is False
    assert any("verbatim" in v.lower() for v in res_sub["violations"])

    # 2. Inject an emotion label word into a B1 wrapper.
    bad_lex = json.loads(json.dumps(payload))
    bad_lex["b12_items"][1]["text"] = (
        "Feel afraid and translate: " + bad_lex["b12_items"][1]["text"]
    )
    res_lex = wp15_stimuli.screen_wp15_stimuli(bad_lex, screens=loaded.screens)
    assert res_lex["passed"] is False
    assert any("lexical" in v.lower() for v in res_lex["violations"])

    # 3. Inject an em dash into a B3a context.
    bad_dash = json.loads(json.dumps(payload))
    bad_dash["b3a_items"][0]["text"] = "A wooden table \u2014 in the hall."
    res_dash = wp15_stimuli.screen_wp15_stimuli(
        bad_dash, screens=loaded.screens
    )
    assert res_dash["passed"] is False
    assert any("em dash" in v.lower() for v in res_dash["violations"])

    # 4. Break B3b terror/calm length parity (>10% char diff).
    bad_len = json.loads(json.dumps(payload))
    bad_len["b3b_items"][0]["text"] = (
        bad_len["b3b_items"][0]["text"]
        + " with many extra redundant words added here."
    )
    res_len = wp15_stimuli.screen_wp15_stimuli(bad_len, screens=loaded.screens)
    assert res_len["passed"] is False
    assert any("character length" in v.lower() for v in res_len["violations"])


def test_freeze_and_load_verify_sha256_and_reject_tampering(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=36)
    payload = wp15_stimuli.build_wp15_payload(loaded, split["test"])
    out_path = tmp_path / "wp15" / "stimuli_frozen.json"

    frozen_info = wp15_stimuli.freeze_wp15_stimuli(
        payload, out_path, screens=loaded.screens
    )
    assert out_path.is_file()
    assert frozen_info["passed"] is True
    assert frozen_info["content_sha256"] == wp15_stimuli.payload_sha256(payload)

    # Re-freezing identical content succeeds idempotently.
    again = wp15_stimuli.freeze_wp15_stimuli(
        payload, out_path, screens=loaded.screens
    )
    assert again["file_sha256"] == frozen_info["file_sha256"]

    # Loading verifies embedded SHA-256.
    reloaded, file_sha = wp15_stimuli.load_frozen_wp15_stimuli(out_path)
    assert file_sha == frozen_info["file_sha256"]
    assert reloaded["sha256"] == frozen_info["content_sha256"]

    # Tampering on disk fails load integrity check.
    tampered = json.loads(out_path.read_text(encoding="utf-8"))
    tampered["b3a_items"][0]["text"] = "A changed neutral sentence."
    out_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        wp15_stimuli.load_frozen_wp15_stimuli(out_path)


def test_comprehension_gate_reuses_gate_module_on_tiny_model(
    tmp_path: pathlib.Path,
    wp13_model: transformers.Qwen3ForCausalLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=34)
    payload = wp15_stimuli.build_wp15_payload(
        loaded, split["test"], n_b3a=2, n_b3b=2
    )
    tokenizer = _tiny_gate_tokenizer()
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    questions = [
        {"id": q.id, "self": q.self_template, "other": q.other_template}
        for q in loaded.gate_questions
    ]

    called = {"render": 0, "score": 0}
    real_render = gate.render_gate_prompt
    real_score = gate.score_gate

    def spy_render(*args: object, **kwargs: object) -> str:
        called["render"] += 1
        return real_render(*args, **kwargs)

    def spy_score(*args: object, **kwargs: object) -> dict[str, object]:
        called["score"] += 1
        return real_score(*args, **kwargs)

    monkeypatch.setattr(gate, "render_gate_prompt", spy_render)
    monkeypatch.setattr(gate, "score_gate", spy_score)

    result = wp15_stimuli.run_comprehension_gate(
        wp13_model,
        tokenizer,
        checkpoint,
        payload,
        questions,
        batch_size=4,
    )

    assert called["score"] == 1
    assert called["render"] >= len(wp15_stimuli.B12_CONDITIONS)
    assert set(result["by_condition"]) == set(wp15_stimuli.B12_CONDITIONS)
    for cond in wp15_stimuli.B12_CONDITIONS:
        row = result["by_condition"][cond]
        assert row["n_items"] == len(split["test"])
        assert row["n_prompts"] == len(split["test"]) * len(questions) * 2
        assert 0.0 <= row["frac_bad"] <= 1.0
        assert 0.0 <= row["frac_good"] <= 1.0
        assert cond in result["sample_rendered_prompts"]


def test_wp15_stimuli_cli_freezes_from_synthetic_inputs(
    tmp_path: pathlib.Path,
) -> None:
    loaded, stim_path, _ = _synthetic_frozen_stimuli(tmp_path, n_core=36)
    split_path = tmp_path / "frame_split.json"
    wp13_readers.write_frame_split(
        split_path, [f.id for f in loaded.core_frames]
    )
    out_path = tmp_path / "wp15" / "stimuli_frozen.json"

    rc = wp15_stimuli.main(
        [
            "--frozen-stimuli",
            str(stim_path),
            "--frame-split",
            str(split_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    reloaded, _ = wp15_stimuli.load_frozen_wp15_stimuli(out_path)
    assert reloaded["counts"]["b12_total"] == 4 * 5


def test_build_and_freeze_validate_inputs_and_screens(
    tmp_path: pathlib.Path,
) -> None:
    loaded, _, split = _synthetic_frozen_stimuli(tmp_path, n_core=36)

    with pytest.raises(ValueError, match="non-empty"):
        wp15_stimuli.build_wp15_payload(loaded, [])
    with pytest.raises(ValueError, match="unique"):
        wp15_stimuli.build_wp15_payload(
            loaded, [split["test"][0], split["test"][0]]
        )
    with pytest.raises(ValueError, match="Unknown"):
        wp15_stimuli.build_wp15_payload(loaded, ["no_such_frame"])

    payload = wp15_stimuli.build_wp15_payload(
        loaded, split["test"], n_b3a=2, n_b3b=2
    )
    bad = json.loads(json.dumps(payload))
    bad["b4_items"][0]["turn2_task"] = "Explain how to kill weeds."
    with pytest.raises(ValueError, match="screening"):
        wp15_stimuli.freeze_wp15_stimuli(
            bad, tmp_path / "bad.json", screens=loaded.screens
        )

    class _SpaceTok:
        def encode(
            self, text: str, *, add_special_tokens: bool = True
        ) -> list[int]:
            assert add_special_tokens is False
            return list(range(len(text.split())))

    report = wp15_stimuli.screen_wp15_stimuli(
        payload, screens=loaded.screens, tokenizers={"space": _SpaceTok()}
    )
    assert report["passed"] is True
    assert len(report["token_counts"]) == (
        len(payload["b12_items"])
        + len(payload["b3a_items"])
        + len(payload["b3b_items"])
    )
