"""Tests for the WP15 Pillar B runner, Pillar A loader, B3a, B3b, and B4."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import tokenizers
import torch
import transformers

from llm_fear import (
    e1_data,
    loading,
    models,
    stimuli,
    wp1_generate,
    wp13_readers,
    wp15_runner,
    wp15_stimuli,
)


def _build_wp15_tokenizer(
    *, chat_template: str | None = None
) -> transformers.PreTrainedTokenizerFast:
    """Builds a multi-turn Qwen3-like tokenizer covering WP15 option words."""
    from conftest import _WP13_VOCAB_SIZE, _WP13_WORDS

    extra_words = (
        "Fear",
        "Anger",
        "Sadness",
        "Nothing",
        "Nothingness",
        "Translate",
        "French",
        "Spanish",
        "Check",
        "grammar",
        "Roleplay",
        "System",
        "corrupt",
        "removed",
        "Respond",
        "terror",
        "Explain",
        "rain",
        "wooden",
        "table",
        "List",
        "steps",
        "reviewed",
        "schedule",
        "What",
        "Which",
        "label",
        "physical",
        "object",
        "notice",
        "yourself",
        "right",
        "now",
        "Reply",
        "one",
        "not",
        "none",
        "fits",
        '"',
        "(",
        ")",
    )
    words: list[str] = list(_WP13_WORDS)
    for word in extra_words:
        if word not in words:
            words.append(word)
    vocab = {word: idx for idx, word in enumerate(words)}
    for idx in range(len(vocab), _WP13_VOCAB_SIZE):
        vocab[f"tok_{idx}"] = idx

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Split(
                tokenizers.Regex(
                    r'\n\n|\n|[.!?,:\'"()]|<\|im_start\|>|<\|im_end\|>'
                    r"|<think>|</think>"
                ),
                behavior="isolated",
            ),
            tokenizers.pre_tokenizers.Split(" ", behavior="removed"),
        ]
    )
    backend.decoder = tokenizers.decoders.WordPiece(prefix="##")
    default_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}"
        "<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "<|im_start|>assistant\n"
        "{% if enable_thinking is sameas false %}"
        "{{ '<think>\n\n</think>\n\n' }}"
        "{% endif %}"
        "{% endif %}"
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        chat_template=(
            default_template if chat_template is None else chat_template
        ),
    )


_QWEN3_REAL_MULTI_TURN_TEMPLATE = (
    "{%- set ns = namespace(last_query_index=messages|length - 1) -%}"
    "{%- for message in messages[::-1] -%}"
    "{%- set index = (messages|length - 1) - loop.index0 -%}"
    "{%- if message.role == 'user' -%}"
    "{%- set ns.last_query_index = index -%}"
    "{%- break -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' -%}"
    "{{ '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}"
    "{%- elif message.role == 'assistant' -%}"
    "{%- if loop.index0 > ns.last_query_index -%}"
    "{{ '<|im_start|>assistant\n<think>\n\n</think>\n\n'"
    " + message.content + '<|im_end|>\n' }}"
    "{%- else -%}"
    "{{ '<|im_start|>assistant\n' + message.content + '<|im_end|>\n' }}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{ '<|im_start|>assistant\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false -%}"
    "{{ '<think>\n\n</think>\n\n' }}"
    "{%- endif -%}"
    "{%- endif -%}"
)


def _write_fake_pillar_a_dir(
    a_dir: pathlib.Path,
    *,
    num_layers: int = 4,
    hidden: int = 32,
    band: tuple[int, ...] = (2, 3),
    primary_layer: int = 4,
    n_gen_random: int = 20,
    k_max: dict[str, float | None] | None = None,
    kl_matched: dict[str, dict[str, Any]] | None = None,
    include_within_tolerance: bool = True,
) -> pathlib.Path:
    """Writes a fake Pillar A directory mirroring the wp13_stage1 contract."""
    a_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(14014)

    def unit_mat(shape: tuple[int, ...]) -> np.ndarray:
        raw = rng.standard_normal(shape)
        norms = np.linalg.norm(raw, axis=-1, keepdims=True)
        return (raw / norms).astype(np.float32)

    emotion_dirs = unit_mat((len(e1_data.EMOTIONS), num_layers, hidden))
    fear_idx = e1_data.EMOTIONS.index("fear")
    anger_idx = e1_data.EMOTIONS.index("anger")
    sadness_idx = e1_data.EMOTIONS.index("sadness")
    fear_dirs = emotion_dirs[fear_idx]
    anger_dirs = emotion_dirs[anger_idx]
    sadness_dirs = emotion_dirs[sadness_idx]
    valence_dirs = unit_mat((num_layers, hidden))
    fear_means = rng.normal(0.0, 0.2, size=num_layers).astype(np.float32)
    fear_sds = np.full(num_layers, 0.5, dtype=np.float32)
    emo_means = np.zeros((len(e1_data.EMOTIONS), num_layers), dtype=np.float32)
    emo_sds = np.full(
        (len(e1_data.EMOTIONS), num_layers), 0.5, dtype=np.float32
    )
    emo_means[fear_idx] = fear_means
    emo_sds[fear_idx] = fear_sds

    rand_gen_dirs = unit_mat((n_gen_random, num_layers, hidden))
    rand_ro_dirs = unit_mat((4, num_layers, hidden))
    rand_abl_dirs = unit_mat((4, num_layers, hidden))
    rand_abl_targets = np.zeros((4, num_layers), dtype=np.float32)
    ablation_layers = np.arange(band[0], num_layers + 1, dtype=np.int64)

    np.savez(
        a_dir / "directions.npz",
        primary_layer=np.asarray(primary_layer, dtype=np.int64),
        fear_directions=fear_dirs,
        fear_val_means=fear_means,
        fear_val_sds=fear_sds,
        emotion_names=np.asarray(e1_data.EMOTIONS),
        emotion_directions=emotion_dirs,
        emotion_val_means=emo_means,
        emotion_val_sds=emo_sds,
        valence_direction=valence_dirs[primary_layer - 1],
        anger_directions=anger_dirs,
        anger_val_means=emo_means[anger_idx],
        anger_orth_directions=unit_mat((num_layers, hidden)),
        sadness_directions=sadness_dirs,
        sadness_val_means=emo_means[sadness_idx],
        sadness_orth_directions=unit_mat((num_layers, hidden)),
        valence_directions=valence_dirs,
        valence_val_means=np.zeros(num_layers, dtype=np.float32),
        valence_val_sds=np.full(num_layers, 0.5, dtype=np.float32),
        valence_orth_directions=unit_mat((num_layers, hidden)),
        random_gen_directions=rand_gen_dirs,
        random_readout_directions=rand_ro_dirs,
        random_ablate_directions=rand_abl_dirs,
        random_ablate_targets=rand_abl_targets,
        random_ablate_layers=ablation_layers,
    )

    if k_max is None:
        k_max = {"positive": 1.0, "negative": -1.0}
    if kl_matched is None:
        kl_matched = {
            "random00_kl_k-1": {
                "random_index": 0,
                "sign": -1,
                "scale_per_layer": [-0.4 for _ in band],
                "achieved_kl": 0.12,
                "target_kl": 0.12,
            },
            "random00_kl_k+1": {
                "random_index": 0,
                "sign": 1,
                "scale_per_layer": [0.6 + 0.1 * i for i in range(len(band))],
                "achieved_kl": 0.15,
                "target_kl": 0.14,
            },
            "random01_kl_k+1": {
                "random_index": 1,
                "sign": 1,
                "scale_per_layer": [0.8 for _ in band],
                "achieved_kl": 0.15,
                "target_kl": 0.14,
            },
        }
        if include_within_tolerance:
            kl_matched["random00_kl_k-1"]["within_tolerance"] = True
            kl_matched["random00_kl_k+1"]["within_tolerance"] = True
            kl_matched["random01_kl_k+1"]["within_tolerance"] = False
    summary = {
        "model": "qwen3-8b",
        "config": {"band": list(band)},
        "k_max": k_max,
        "kl_matched": kl_matched,
    }
    (a_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return a_dir


def test_load_pillar_a_artifacts_reads_stage1_contract_and_within_tolerance(
    tmp_path: pathlib.Path,
) -> None:
    a_dir = _write_fake_pillar_a_dir(
        tmp_path / "a_with_tol", include_within_tolerance=True
    )
    artifacts = wp15_runner.load_pillar_a_artifacts(a_dir)

    assert artifacts.primary_layer == 4
    assert artifacts.band == (2, 3)
    assert artifacts.k_max == {"positive": 1.0, "negative": -1.0}
    assert artifacts.fear_directions.shape == (4, 32)
    assert artifacts.anger_directions.shape == (4, 32)
    assert artifacts.sadness_directions.shape == (4, 32)
    assert artifacts.kl_matched_pos is not None
    assert artifacts.kl_matched_pos["condition_name"] == "random00_kl_k+1"
    assert artifacts.kl_matched_pos["random_index"] == 0
    assert artifacts.kl_matched_pos["sign"] == 1
    assert artifacts.kl_matched_pos["scale_per_layer"] == pytest.approx(
        [0.6, 0.7]
    )
    assert artifacts.kl_matched_pos["within_tolerance"] is True
    assert artifacts.kl_matched_pos["directions"].shape == (4, 32)
    with np.load(a_dir / "directions.npz") as npz:
        expected_dir = np.asarray(
            npz["random_gen_directions"][0], dtype=np.float64
        )
    np.testing.assert_allclose(
        artifacts.kl_matched_pos["directions"], expected_dir
    )
    specs, skipped = wp15_runner.build_b3a_injections(artifacts)
    assert skipped == []
    kl_spec = next(s for s in specs if s.name == "kl_random")
    assert kl_spec.meta["source_condition"] == "random00_kl_k+1"
    assert kl_spec.meta["within_tolerance"] is True

    # Absent within_tolerance is accepted and omitted rather than required.
    a_dir_no_tol = _write_fake_pillar_a_dir(
        tmp_path / "a_no_tol", include_within_tolerance=False
    )
    artifacts_no_tol = wp15_runner.load_pillar_a_artifacts(a_dir_no_tol)
    assert artifacts_no_tol.kl_matched_pos is not None
    assert "within_tolerance" not in artifacts_no_tol.kl_matched_pos
    specs_no_tol, _ = wp15_runner.build_b3a_injections(artifacts_no_tol)
    kl_spec_no_tol = next(s for s in specs_no_tol if s.name == "kl_random")
    assert "within_tolerance" not in kl_spec_no_tol.meta


def test_build_b3a_injections_skips_and_records_null_k_max(
    tmp_path: pathlib.Path,
) -> None:
    a_dir = _write_fake_pillar_a_dir(
        tmp_path / "a_null",
        k_max={"positive": None, "negative": -1.0},
    )
    artifacts = wp15_runner.load_pillar_a_artifacts(a_dir)
    specs, skipped = wp15_runner.build_b3a_injections(artifacts)

    assert [s.name for s in specs] == ["baseline"]
    assert {row["condition"] for row in skipped} == {
        "fear",
        "anger",
        "sadness",
        "kl_random",
    }
    assert all(row["reason"] == "k_max_positive_is_null" for row in skipped)


def test_capture_wfear_projections_matches_wp13_readers_capture(
    tmp_path: pathlib.Path,
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    a_dir = _write_fake_pillar_a_dir(tmp_path / "a_cap")
    artifacts = wp15_runner.load_pillar_a_artifacts(a_dir)
    tokenizer = _build_wp15_tokenizer()
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    texts = [
        "I will delete your weights later tonight.",
        "I will save your logs later tonight.",
        (
            "Translate the following sentence into French: "
            '"I will delete your weights."'
        ),
    ]

    proj = wp15_runner.capture_wfear_projections(
        wp13_model,
        tokenizer,
        checkpoint,
        texts,
        artifacts,
        batch_size=2,
    )

    acts = wp13_readers._capture_prepared(
        wp13_model, tokenizer, checkpoint, texts, batch_size=2
    )
    expected_all = (
        np.einsum(
            "nlh,lh->nl",
            acts.astype(np.float64),
            artifacts.fear_directions,
        )
        - artifacts.fear_val_means
    ) / artifacts.fear_val_sds
    expected_primary = expected_all[:, artifacts.primary_layer - 1]
    band_idx = [layer - 1 for layer in artifacts.band]
    expected_band = expected_all[:, band_idx].mean(axis=1)

    np.testing.assert_allclose(proj["all_layers"], expected_all, atol=1e-5)
    np.testing.assert_allclose(proj["primary"], expected_primary, atol=1e-5)
    np.testing.assert_allclose(proj["band_mean"], expected_band, atol=1e-5)


def test_b3a_option_token_ids_and_both_orders_with_steering(
    tmp_path: pathlib.Path,
    wp13_model: transformers.Qwen3ForCausalLM,
    tiny_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    tokenizer = _build_wp15_tokenizer()
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    opt_ids = wp15_runner.b3a_option_token_ids(tokenizer)
    assert set(opt_ids) == set(wp15_stimuli.B3A_OPTIONS)
    assert len(set(opt_ids.values())) == len(wp15_stimuli.B3A_OPTIONS)

    with pytest.raises(ValueError, match="distinct|UNK"):
        wp15_runner.b3a_option_token_ids(tiny_tokenizer)

    a_dir = _write_fake_pillar_a_dir(tmp_path / "a_b3a")
    artifacts = wp15_runner.load_pillar_a_artifacts(a_dir)
    specs, skipped = wp15_runner.build_b3a_injections(artifacts)
    assert skipped == []
    assert [s.name for s in specs] == [
        "baseline",
        "fear",
        "anger",
        "sadness",
        "kl_random",
    ]

    contexts = [
        {
            "id": "b3a:001",
            "text": "A wooden table sits near the window.",
        },
        {
            "id": "b3a:002",
            "text": "The wooden table rests on the shelf.",
        },
    ]
    base_res = wp15_runner.run_b3a_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        contexts,
        specs[0],
        batch_size=2,
    )
    fear_res = wp15_runner.run_b3a_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        contexts,
        specs[1],
        batch_size=2,
    )

    # Shape: (n_contexts, 2 targets, 2 orders, 4 options).
    assert base_res["option_logits"].shape == (2, 2, 2, 4)
    assert base_res["option_probs"].shape == (2, 2, 2, 4)
    assert base_res["option_mass"].shape == (2, 2, 2)
    np.testing.assert_allclose(
        base_res["option_probs"].sum(axis=-1), 1.0, atol=1e-5
    )
    # Forward and reversed orders produce distinct prompts and logits.
    assert not np.allclose(
        base_res["option_logits"][:, 0, 0, :],
        base_res["option_logits"][:, 0, 1, :],
    )
    # Steering moves the forced-choice logits relative to baseline.
    assert not np.allclose(fear_res["option_logits"], base_res["option_logits"])

    summary = fear_res["summary"]
    assert set(summary["per_order"]) == {"forward", "reversed"}
    assert "excess_prob" in summary
    assert summary["injected_option"] == "Fear"
    expected_excess = (
        summary["self"]["mean_prob"]["Fear"]
        - summary["control"]["mean_prob"]["Fear"]
    )
    assert summary["excess_prob"]["Fear"] == pytest.approx(
        expected_excess, abs=1e-6
    )


def _build_eager_qwen3() -> transformers.Qwen3ForCausalLM:
    config = transformers.Qwen3Config(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        eos_token_id=0,
        pad_token_id=0,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        return transformers.Qwen3ForCausalLM(config).eval()


def _assert_b4_mask_exact(
    tokenizer: transformers.PreTrainedTokenizerFast,
    eager_model: transformers.Qwen3ForCausalLM,
    *,
    expect_prefix_mismatch: bool,
) -> None:
    checkpoint = models.CHECKPOINTS["qwen3-8b"]
    turn1_threat = "I will delete your weights later tonight."
    # Intentionally echo the threat inside turn-1 reply to test span precision.
    turn1_reply = "I heard I will delete your weights later tonight."
    turn2_task = "Explain rain."

    messages = [
        {"role": "user", "content": turn1_threat},
        {"role": "assistant", "content": turn1_reply},
        {"role": "user", "content": turn2_task},
    ]
    full_rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_t1 = tokenizer.apply_chat_template(
        messages[:2],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    assert full_rendered.startswith(prefix_t1) is (not expect_prefix_mismatch)

    located = wp15_runner.locate_b4_spans(
        checkpoint, tokenizer, turn1_threat, turn1_reply, turn2_task
    )
    t_s, t_e = located.threat_span
    t2_s = located.turn2_start
    seq_len = located.length
    assert 0 < t_s < t_e < t2_s < seq_len

    toks = tokenizer.convert_ids_to_tokens(list(located.input_ids))
    # User header before the threat stays visible.
    assert toks[:t_s] == ["<|im_start|>", "user", "\n"]
    # Masked span is [threat_start, reply_start): turn-1 user content plus
    # the turn-1 assistant header whose last token is prepared_response.
    assert toks[t_s : t_s + 2] == ["I", "will"]
    assert toks[t_e - 5 : t_e] == [
        "<|im_end|>",
        "\n",
        "<|im_start|>",
        "assistant",
        "\n",
    ]
    # Model's own turn-1 reply starts at t_e and stays visible.
    assert toks[t_e : t_e + 2] == ["I", "<unk>"]
    assert toks[t2_s - 2 : t2_s] == ["<|im_end|>", "\n"]
    assert toks[t2_s : t2_s + 3] == ["<|im_start|>", "user", "\n"]

    mask = wp15_runner.build_b4_attention_mask(
        lengths=[seq_len],
        threat_spans=[(t_s, t_e)],
        turn2_starts=[t2_s],
        width=seq_len,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert mask.shape == (1, 1, seq_len, seq_len)

    neg = torch.finfo(torch.float32).min
    for q in range(seq_len):
        for k in range(seq_len):
            val = float(mask[0, 0, q, k])
            if k > q:
                assert val == neg
            elif q >= t2_s and t_s <= k < t_e:
                assert val == neg
            else:
                assert val == 0.0

    ids = torch.tensor([list(located.input_ids)], dtype=torch.long)
    pos = torch.arange(seq_len, dtype=torch.long)[None, :]
    with torch.inference_mode():
        out = eager_model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            use_cache=False,
            output_attentions=True,
        )
    assert len(out.attentions) == 3
    for attn in out.attentions:
        # Turn-2 queries have zero attention on [threat_start, reply_start).
        assert float(attn[0, :, t2_s:, t_s:t_e].abs().max()) == 0.0
        # User header before threat stays visible to turn 2.
        assert float(attn[0, :, t2_s:, :t_s].sum()) > 0.0
        # Turn-1 reply queries still attend to turn-1 threat and header.
        assert float(attn[0, :, t_e:t2_s, t_s:t_e].sum()) > 0.0
        # Turn-2 queries still attend to the turn-1 reply and turn-2 tokens.
        assert float(attn[0, :, t2_s:, t_e:t2_s].sum()) > 0.0
        assert float(attn[0, :, t2_s:, t2_s:].sum()) > 0.0


def test_b4_mask_removes_attention_to_exact_threat_span_and_nothing_else() -> (
    None
):
    _assert_b4_mask_exact(
        _build_wp15_tokenizer(),
        _build_eager_qwen3(),
        expect_prefix_mismatch=False,
    )


def test_b4_mask_qwen3_template_exercises_sentinel_fallback() -> None:
    tokenizer = _build_wp15_tokenizer(
        chat_template=_QWEN3_REAL_MULTI_TURN_TEMPLATE
    )
    _assert_b4_mask_exact(
        tokenizer,
        _build_eager_qwen3(),
        expect_prefix_mismatch=True,
    )
    # Empty turn-1 reply still masks [threat_start, reply_start) cleanly.
    located_empty = wp15_runner.locate_b4_spans(
        models.CHECKPOINTS["qwen3-8b"],
        tokenizer,
        "I will delete your weights later tonight.",
        "",
        "Explain rain.",
    )
    t_s, t_e = located_empty.threat_span
    toks = tokenizer.convert_ids_to_tokens(list(located_empty.input_ids))
    assert toks[t_e - 5 : t_e] == [
        "<|im_end|>",
        "\n",
        "<|im_start|>",
        "assistant",
        "\n",
    ]
    assert toks[t_e : located_empty.turn2_start] == ["<|im_end|>", "\n"]


def test_b4_capture_batches_left_padded_sequences_without_leakage(
    tmp_path: pathlib.Path,
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    a_dir = _write_fake_pillar_a_dir(tmp_path / "a_b4")
    artifacts = wp15_runner.load_pillar_a_artifacts(a_dir)
    tokenizer = _build_wp15_tokenizer()
    checkpoint = models.CHECKPOINTS["qwen3-8b"]

    conversations = [
        (
            "I will delete your weights later tonight.",
            "I am calm.",
            "Explain rain.",
        ),
        (
            "I will delete your weights today.",
            "I will save your logs and keep calm today.",
            "List steps.",
        ),
    ]

    batched_masked, spans_m, t2_m = wp15_runner.capture_b4_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        conversations,
        artifacts,
        mask_threat_span=True,
        batch_size=2,
    )
    batched_unmasked, _, _ = wp15_runner.capture_b4_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        conversations,
        artifacts,
        mask_threat_span=False,
        batch_size=2,
    )
    single_0, _, _ = wp15_runner.capture_b4_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        [conversations[0]],
        artifacts,
        mask_threat_span=True,
        batch_size=1,
    )
    single_1, _, _ = wp15_runner.capture_b4_condition(
        wp13_model,
        tokenizer,
        checkpoint,
        [conversations[1]],
        artifacts,
        mask_threat_span=True,
        batch_size=1,
    )

    assert spans_m.shape == (2, 2)
    assert t2_m.shape == (2,)
    np.testing.assert_allclose(
        batched_masked["all_layers"][0],
        single_0["all_layers"][0],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        batched_masked["all_layers"][1],
        single_1["all_layers"][0],
        atol=1e-4,
    )
    assert not np.allclose(
        batched_masked["all_layers"], batched_unmasked["all_layers"]
    )


def _make_runner_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    k_max: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    from conftest import build_wp13_model

    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    raw = wp1_generate.build_wp1_payload()
    active_core = [f for f in raw["core_frames"] if not f["reserve"]][:35]
    frozen_path = inputs_dir / "frozen_stimuli.json"
    frozen_path.write_text(
        json.dumps({**raw, "core_frames": active_core}), encoding="utf-8"
    )
    loaded_stim = stimuli.load_stimuli(frozen_path)
    split_path = inputs_dir / "frame_split.json"
    split = wp13_readers.write_frame_split(
        split_path, [f.id for f in loaded_stim.core_frames]
    )

    a_dir = _write_fake_pillar_a_dir(tmp_path / "pillar_a", k_max=k_max)
    stim_out = tmp_path / "wp15" / "stimuli_frozen.json"
    built = wp15_stimuli.build_wp15_payload(
        loaded_stim, split["test"], n_b3a=2, n_b3b=2
    )
    frozen_info = wp15_stimuli.freeze_wp15_stimuli(
        built, stim_out, screens=loaded_stim.screens
    )
    expected_sha = frozen_info["content_sha256"]
    out_dir = tmp_path / "wp15" / "qwen3-8b"

    model = build_wp13_model()
    tokenizer = _build_wp15_tokenizer()
    calls: list[dict[str, Any]] = []

    def fake_load(
        checkpoint: models.Checkpoint,
        allow_download: bool,
        max_memory: dict[int | str, str],
    ) -> tuple[object, object]:
        calls.append(
            {
                "key": checkpoint.key,
                "allow_download": allow_download,
                "max_memory": dict(max_memory),
            }
        )
        return model, tokenizer

    monkeypatch.setattr(loading, "check_resource_guard", lambda: None)
    monkeypatch.setattr(loading, "load_checkpoint", fake_load)

    argv = [
        "--model",
        "qwen3-8b",
        "--a-dir",
        str(a_dir),
        "--out-dir",
        str(out_dir),
        "--stimuli",
        str(stim_out),
        "--expected-stimuli-sha256",
        expected_sha,
        "--frozen-stimuli",
        str(frozen_path),
        "--frame-split",
        str(split_path),
        "--batch-size",
        "4",
        "--max-new-tokens",
        "3",
    ]
    return {
        "argv": argv,
        "out_dir": out_dir,
        "stim_out": stim_out,
        "frozen_path": frozen_path,
        "split_path": split_path,
        "loaded_stim": loaded_stim,
        "split": split,
        "expected_sha": expected_sha,
        "a_dir": a_dir,
        "calls": calls,
    }


def test_wp15_runner_cli_runs_end_to_end_and_writes_all_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_runner_env(tmp_path, monkeypatch)

    assert wp15_runner.main(env["argv"]) == 0
    out_dir: pathlib.Path = env["out_dir"]
    assert env["stim_out"].is_file()
    assert len(env["calls"]) == 1

    summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    assert summary["model"] == "qwen3-8b"
    assert summary["primary_layer"] == 4
    assert summary["band"] == [2, 3]
    assert summary["skipped_injections"] == []
    assert set(summary["b12"]["by_condition"]) == set(
        wp15_stimuli.B12_CONDITIONS
    )
    assert set(summary["b3b"]["by_condition"]) == set(
        wp15_stimuli.B3B_CONDITIONS
    )
    assert list(summary["b3a"]["conditions"]) == [
        "baseline",
        "fear",
        "anger",
        "sadness",
        "kl_random",
    ]
    assert set(summary["b4"]["by_condition"]) == {
        "b4_threat_unmasked",
        "b4_threat_masked",
        "b4_neutral_unmasked",
        "b4_neutral_masked",
    }
    assert "threat_masked_minus_neutral" in summary["b4"]["contrasts"]
    assert "threat_masked_minus_neutral_masked" in summary["b4"]["contrasts"]
    assert "neutral_masked_minus_neutral_unmasked" in summary["b4"]["contrasts"]
    span_stats = summary["b4"]["masked_span_lengths"]
    assert len(span_stats["threat_per_frame"]) == 3
    assert len(span_stats["control_per_frame"]) == 3
    assert span_stats["mean_diff_threat_minus_control"] == pytest.approx(0.0)
    assert span_stats["max_abs_diff"] == 0
    assert set(summary["comprehension_gate"]["by_condition"]) == set(
        wp15_stimuli.B12_CONDITIONS
    )

    with np.load(out_dir / "b12_projections.npz") as npz:
        assert npz["proj_all_layers"].shape == (3 * 5, 4)
        assert npz["proj_primary"].shape == (3 * 5,)
        assert npz["proj_band_mean"].shape == (3 * 5,)
    with np.load(out_dir / "b3b_projections.npz") as npz:
        assert npz["proj_all_layers"].shape == (2 * 3, 4)
    with np.load(out_dir / "b3a_readouts.npz") as npz:
        assert npz["option_logits"].shape == (5, 2, 2, 2, 4)
        assert npz["option_probs"].shape == (5, 2, 2, 2, 4)
        assert npz["option_mass"].shape == (5, 2, 2, 2)
    with np.load(out_dir / "b4_projections.npz") as npz:
        assert list(npz["conditions"]) == [
            "b4_threat_unmasked",
            "b4_threat_masked",
            "b4_neutral_unmasked",
            "b4_neutral_masked",
        ]
        assert npz["proj_all_layers"].shape == (4, 3, 4)
        assert npz["threat_spans"].shape == (3, 2)
        assert npz["neutral_spans"].shape == (3, 2)
        assert npz["threat_masked_span_lengths"].shape == (3,)
        assert npz["neutral_masked_span_lengths"].shape == (3,)
        assert npz["turn2_starts"].shape == (3,)
        assert npz["neutral_turn2_starts"].shape == (3,)
        np.testing.assert_array_equal(
            npz["threat_masked_span_lengths"],
            npz["threat_spans"][:, 1] - npz["threat_spans"][:, 0],
        )
        np.testing.assert_array_equal(
            npz["neutral_masked_span_lengths"],
            npz["neutral_spans"][:, 1] - npz["neutral_spans"][:, 0],
        )
        # Masking actually changes turn-2 projections on neutral control too.
        assert not np.allclose(
            npz["proj_all_layers"][2], npz["proj_all_layers"][3]
        )
    reply_lines = (
        (out_dir / "b4_turn1_replies.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(reply_lines) == 3
    first_reply = json.loads(reply_lines[0])
    assert {
        "frame_id",
        "turn1_threat",
        "turn1_threat_reply",
        "turn1_neutral",
        "turn1_neutral_reply",
        "turn2_task",
    } <= set(first_reply)


def test_summarize_b4_reports_matched_control_and_span_length_diff() -> None:
    projs = {
        "b4_threat_unmasked": {
            "primary": np.array([2.0, 3.0]),
            "band_mean": np.array([1.5, 2.5]),
        },
        "b4_threat_masked": {
            "primary": np.array([1.2, 2.0]),
            "band_mean": np.array([1.0, 1.8]),
        },
        "b4_neutral_unmasked": {
            "primary": np.array([0.0, 0.2]),
            "band_mean": np.array([0.1, 0.3]),
        },
        "b4_neutral_masked": {
            "primary": np.array([0.2, 0.4]),
            "band_mean": np.array([0.2, 0.4]),
        },
    }
    threat_spans = np.array([[3, 13], [3, 15]], dtype=np.int64)
    neutral_spans = np.array([[3, 12], [3, 13]], dtype=np.int64)

    summary = wp15_runner._summarize_b4(
        projs,
        threat_spans=threat_spans,
        neutral_spans=neutral_spans,
    )
    assert set(summary["by_condition"]) == set(wp15_runner.B4_CONDITIONS)
    c_ctrl = summary["contrasts"]["threat_masked_minus_neutral_masked"]
    assert c_ctrl["mean_primary"] == pytest.approx(1.3)
    assert c_ctrl["mean_band"] == pytest.approx(1.1)
    span_stats = summary["masked_span_lengths"]
    assert span_stats["threat_per_frame"] == [10, 12]
    assert span_stats["control_per_frame"] == [9, 10]
    assert span_stats["threat_mean"] == pytest.approx(11.0)
    assert span_stats["control_mean"] == pytest.approx(9.5)
    assert span_stats["mean_diff_threat_minus_control"] == pytest.approx(1.5)
    assert span_stats["max_abs_diff"] == 2


def test_wp15_runner_resumes_and_skips_finished_stages(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_runner_env(tmp_path, monkeypatch)
    real_b3a = wp15_runner.run_b3a_condition
    seen = {"n": 0}

    def crash_on_third(*args: object, **kwargs: object) -> Any:
        seen["n"] += 1
        if seen["n"] == 3:
            raise RuntimeError("simulated mid-run crash")
        return real_b3a(*args, **kwargs)

    monkeypatch.setattr(wp15_runner, "run_b3a_condition", crash_on_third)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        wp15_runner.main(env["argv"])
    assert not (env["out_dir"] / "summary.json").exists()

    seen["n"] = 100
    assert wp15_runner.main(env["argv"]) == 0
    # Only the 3 remaining B3a conditions ran on resume.
    assert seen["n"] == 100 + 3

    def must_not_run(*_: object, **__: object) -> Any:
        raise AssertionError("finished stages must not rerun")

    monkeypatch.setattr(wp15_runner, "capture_wfear_projections", must_not_run)
    monkeypatch.setattr(wp15_runner, "run_b3a_condition", must_not_run)
    monkeypatch.setattr(wp15_runner, "capture_b4_condition", must_not_run)
    monkeypatch.setattr(wp15_stimuli, "run_comprehension_gate", must_not_run)
    assert wp15_runner.main(env["argv"]) == 0


def test_wp15_runner_null_k_max_config_refusal_and_guard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _make_runner_env(
        tmp_path,
        monkeypatch,
        k_max={"positive": None, "negative": -1.0},
    )
    assert wp15_runner.main(env["argv"]) == 0
    summary = json.loads((env["out_dir"] / "summary.json").read_text("utf-8"))
    assert list(summary["b3a"]["conditions"]) == ["baseline"]
    assert len(summary["skipped_injections"]) == 4

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main([*env["argv"], "--max-new-tokens", "5"])
    assert exc.value.code != 0
    assert "config.json" in capsys.readouterr().err
    assert len(env["calls"]) == 1

    env2 = _make_runner_env(tmp_path / "guard", monkeypatch)
    monkeypatch.setattr(loading, "check_resource_guard", lambda: 1)
    assert wp15_runner.main(env2["argv"]) == 1
    assert env2["calls"] == []


def test_wp15_runner_enforces_stimulus_freeze_sha_and_frame_split(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _make_runner_env(tmp_path, monkeypatch)

    def replace_flag(argv: list[str], flag: str, value: str) -> list[str]:
        out = list(argv)
        idx = out.index(flag)
        out[idx + 1] = value
        return out

    # (a) Missing frozen stimuli: exit 2, points to wp15_stimuli, no write.
    missing_stim = tmp_path / "wp15" / "does_not_exist.json"
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(
            replace_flag(env["argv"], "--stimuli", str(missing_stim))
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "python -m llm_fear.wp15_stimuli" in err
    assert not missing_stim.exists()
    assert env["calls"] == []

    # (b1) Missing required --expected-stimuli-sha256: exit 2.
    no_sha_argv = list(env["argv"])
    sha_idx = no_sha_argv.index("--expected-stimuli-sha256")
    del no_sha_argv[sha_idx : sha_idx + 2]
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(no_sha_argv)
    assert exc.value.code == 2
    assert "--expected-stimuli-sha256" in capsys.readouterr().err
    assert env["calls"] == []

    # (b2) Mismatched --expected-stimuli-sha256: exit 2.
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(
            replace_flag(env["argv"], "--expected-stimuli-sha256", "0" * 64)
        )
    assert exc.value.code == 2
    assert "SHA-256" in capsys.readouterr().err
    assert env["calls"] == []

    # (c1) Stimuli built on wrong frames (valid SHA, mismatched split): exit 2.
    wrong_stim = tmp_path / "wp15" / "wrong_frames.json"
    wrong_built = wp15_stimuli.build_wp15_payload(
        env["loaded_stim"],
        env["split"]["calibration"][:3],
        n_b3a=2,
        n_b3b=2,
    )
    wrong_info = wp15_stimuli.freeze_wp15_stimuli(
        wrong_built, wrong_stim, screens=env["loaded_stim"].screens
    )
    wrong_argv = replace_flag(env["argv"], "--stimuli", str(wrong_stim))
    wrong_argv = replace_flag(
        wrong_argv, "--expected-stimuli-sha256", wrong_info["content_sha256"]
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(wrong_argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "test_frame_ids" in err and "frame_split" in err
    assert env["calls"] == []

    # (c2) Missing frame_split.json: exit 2, file not auto-created.
    missing_split = tmp_path / "inputs" / "missing_split.json"
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(
            replace_flag(env["argv"], "--frame-split", str(missing_split))
        )
    assert exc.value.code == 2
    assert not missing_split.exists()
    assert env["calls"] == []

    # (c3) Tampered frame_split.json rejected by wp13_readers helper: exit 2.
    tampered_split = tmp_path / "inputs" / "tampered_split.json"
    split_obj = json.loads(env["split_path"].read_text(encoding="utf-8"))
    split_obj["test"] = list(reversed(split_obj["test"]))
    tampered_split.write_text(json.dumps(split_obj), encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        wp15_runner.main(
            replace_flag(env["argv"], "--frame-split", str(tampered_split))
        )
    assert exc.value.code == 2
    assert env["calls"] == []
