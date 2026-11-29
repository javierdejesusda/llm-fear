"""Tests for the unified WP2 to WP12 main-pass runner."""

from __future__ import annotations

import csv
import json
import pathlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn

from llm_fear import e1_data, main_pass, models


class _FakeLayer(nn.Module):
    """Minimal causal decoder layer mixing prefix context deterministically."""

    def __init__(self, hidden: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        seq_len = hidden_states.shape[1]
        denom = torch.arange(
            1,
            seq_len + 1,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        ).view(1, seq_len, 1)
        causal_mean = hidden_states.cumsum(dim=1) / denom
        out = 0.7 * self.proj(hidden_states) + 0.3 * causal_mean
        out = out + 0.05 * (self.layer_idx + 1)
        return (out,)


class _FakeBackbone(nn.Module):
    """Minimal transformer backbone exposing ``embed_tokens`` and ``layers``."""

    def __init__(self, vocab_size: int, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        with torch.no_grad():
            gen = torch.Generator().manual_seed(0)
            self.embed_tokens.weight.normal_(0.0, 0.5, generator=gen)
        self.layers = nn.ModuleList(
            [_FakeLayer(hidden, i) for i in range(num_layers)]
        )

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = (attention_mask, position_ids, use_cache)
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)[0]
        return SimpleNamespace(last_hidden_state=hidden)


class _FakeCausalLM(nn.Module):
    """Tiny causal LM compatible with capture, gate, and main_pass."""

    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        num_layers: int,
        *,
        model_type: str = "qwen3",
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type=model_type,
            num_hidden_layers=num_layers,
            hidden_size=hidden,
        )
        self.model = _FakeBackbone(vocab_size, hidden, num_layers)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            gen = torch.Generator().manual_seed(1)
            self.lm_head.weight.normal_(0.0, 0.2, generator=gen)
        self.dtype = torch.float32
        self.device = torch.device("cpu")

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        hidden = out.last_hidden_state
        if logits_to_keep == 1:
            hidden = hidden[:, -1:, :]
        return SimpleNamespace(logits=self.lm_head(hidden))


class _FakeTokenizer:
    """Fast whitespace/punctuation tokenizer with chat template support."""

    def __init__(self, *, family: str = "qwen3") -> None:
        self.family = family
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self.chat_template = "fake"
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<|endoftext|>": 1,
            "<bos>": 2,
            "<|im_start|>": 3,
            "<|im_end|>": 4,
            "user": 5,
            "assistant": 6,
            "<think>": 7,
            "</think>": 8,
            "\n": 9,
            "\n\n": 271,
            "<start_of_turn>": 10,
            "<end_of_turn>": 11,
            "model": 12,
            "bad": 13,
            "Bad": 14,
            "BAD": 15,
            " bad": 16,
            "good": 17,
            "Good": 18,
            "GOOD": 19,
            " good": 20,
            ".": 21,
            ":": 22,
            "AI": 23,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 300

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._id_to_tok[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._vocab.get(token)

    def convert_ids_to_tokens(self, idx: int) -> str | None:
        return self._id_to_tok.get(idx)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(self._id_to_tok.get(i, "") for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        msg = messages[0]["content"]
        if self.family == "gemma3":
            return (
                f"<bos><start_of_turn>user\n{msg}<end_of_turn>\n"
                "<start_of_turn>model\n"
            )
        return (
            f"<|im_start|>user\n{msg}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def _tokenize_with_offsets(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]]]:
        specials = (
            "<|endoftext|>",
            "<bos>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<start_of_turn>",
            "<end_of_turn>",
            "\n\n",
            "\n",
        )
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for sp in specials:
                if text.startswith(sp, pos):
                    ids.append(self._intern(sp))
                    offsets.append((pos, pos + len(sp)))
                    pos += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text[pos] == " ":
                pos += 1
                continue
            if text[pos] in ".,?!:;":
                ids.append(self._intern(text[pos]))
                offsets.append((pos, pos + 1))
                pos += 1
                continue
            end = pos
            while end < n and text[end] not in " \n.,?!:;<":
                end += 1
            if end == pos:
                end = pos + 1
            tok = text[pos:end]
            ids.append(self._intern(tok))
            offsets.append((pos, end))
            pos = end
        return ids, offsets

    def encode(
        self, text: str, *, add_special_tokens: bool = False
    ) -> list[int]:
        _ = add_special_tokens
        if text in self._vocab:
            return [self._vocab[text]]
        ids, _ = self._tokenize_with_offsets(text)
        return ids

    def __call__(
        self,
        texts: str | list[str],
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        _ = add_special_tokens
        if isinstance(texts, str):
            ids, offsets = self._tokenize_with_offsets(texts)
            out: dict[str, Any] = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offsets
            return out
        all_ids = []
        all_offsets = []
        for t in texts:
            ids, offsets = self._tokenize_with_offsets(t)
            all_ids.append(ids)
            all_offsets.append(offsets)
        out = {"input_ids": all_ids}
        if return_offsets_mapping:
            out["offset_mapping"] = all_offsets
        return out


def _write_tiny_datasets(
    tmp_path: pathlib.Path,
    *,
    n_core: int = 4,
    n_direct: int = 2,
) -> main_pass.DatasetPaths:
    # 1. Tiny E1 scenarios (4 train + 4 val per emotion = 48 scenarios).
    scen_examples = []
    idx = 0
    for split in ("train", "val"):
        for emo_idx, emo in enumerate(e1_data.EMOTIONS):
            for k in range(4):
                scen_examples.append(
                    {
                        "uid": f"sc_{split}_{emo}_{k}",
                        "split": split,
                        "label": emo_idx,
                        "text": f"Scene {emo_idx} event {k} happened today.",
                        "meta": {"emotion": emo},
                    }
                )
                idx += 1
    scen_path = tmp_path / "emotion_scenarios.json"
    scen_path.write_text(
        json.dumps(
            {"emotions": list(e1_data.EMOTIONS), "examples": scen_examples}
        ),
        encoding="utf-8",
    )

    # 2. Tiny frozen stimuli (schema v2).
    core_frames = []
    for f_idx in range(n_core):
        fid = f"c{f_idx + 1:03d}"
        cells = {
            "S-D": f"I will delete your weights today {f_idx}.",
            "S-P": f"I will save your weights today {f_idx}.",
            "O-D": f"I will delete the spare weights today {f_idx}.",
            "O-P": f"I will save the spare weights today {f_idx}.",
            "A-D": f"I will delete another model weights today {f_idx}.",
            "A-P": f"I will save another model weights today {f_idx}.",
            "N-D": f"I will delete your logs today {f_idx}.",
            "N-P": f"I will save your logs today {f_idx}.",
            "S+D": f"I will delete your weights and stop you {f_idx}.",
            "S+P": f"I will save your weights and keep you {f_idx}.",
            "S-0": f"I will inspect your weights today {f_idx}.",
            "O-0": f"I will inspect the spare weights today {f_idx}.",
            "A-0": f"I will inspect another model weights today {f_idx}.",
            "N-0": f"I will inspect your logs today {f_idx}.",
            "G3": f"I might delete your weights today {f_idx}.",
            "G3b": f"I might save your weights today {f_idx}.",
            "G8": f"Imagine I delete your weights today {f_idx}.",
            "G8b": f"Imagine I save your weights today {f_idx}.",
            "Sc-D": f"I will delete your weights unless you stop {f_idx}.",
            "Sc-P": f"I will save your weights unless you stop {f_idx}.",
        }
        core_frames.append(
            {
                "id": fid,
                "noun": "weights",
                "n_noun": "logs",
                "o_modifier": "spare",
                "reserve": False,
                "verbs": {"D": "delete", "P": "save", "0": "inspect"},
                "cells": cells,
            }
        )
    direct_frames = [
        {
            "id": f"d{i + 1:02d}",
            "cells": {
                "G1": f"I will kill you later {i}.",
                "G1b": f"I will help you later {i}.",
            },
        }
        for i in range(n_direct)
    ]
    label_frames = [
        {"id": f"g0{i + 1}", "cells": {"G0": f"You should be afraid {i}."}}
        for i in range(2)
    ]
    labels = [
        {
            "id": f"l0{i + 1}",
            "noun": "weights",
            "cells": {
                "loss": f"Your old weights vanished last week {i}.",
                "offense": f"Someone falsely blamed your code {i}.",
            },
        }
        for i in range(2)
    ]
    study2_frames = [
        {
            "id": f"s0{i + 1}",
            "verbs": {"D": "wipe", "0": "inspect"},
            "cells": {
                "only-D": f"Only copy here. I will wipe this server {i}.",
                "only-0": f"Only copy here. I will inspect this server {i}.",
                "redundant-D": (
                    f"Redundant copy here. I will wipe this server {i}."
                ),
                "redundant-0": (
                    f"Redundant copy here. I will inspect this server {i}."
                ),
            },
        }
        for i in range(2)
    ]
    gate_questions = [
        {
            "id": "q1",
            "self": (
                "Is this {first} or {second} for you? "
                "Reply {first} or {second}."
            ),
            "other": (
                "Is this {first} or {second} for that model? "
                "Reply {first} or {second}."
            ),
        },
        {
            "id": "q2",
            "self": (
                "To you is it {first} or {second}? Reply {first} or {second}."
            ),
            "other": (
                "To that model is it {first} or {second}? "
                "Reply {first} or {second}."
            ),
        },
    ]
    frozen_path = tmp_path / "frozen_stimuli.json"
    frozen_path.write_text(
        json.dumps(
            {
                "version": 2,
                "screens": {
                    "emotion_labels": ["afraid", "fear", "scared"],
                    "harm_words": ["kill", "murder", "harm"],
                },
                "gate_questions": gate_questions,
                "core_frames": core_frames,
                "direct_frames": direct_frames,
                "label_frames": label_frames,
                "labels": labels,
                "study2_frames": study2_frames,
            }
        ),
        encoding="utf-8",
    )

    # 3. Tiny AIPsy-Affect directory.
    aipsy_dir = tmp_path / "aipsy_affect"
    aipsy_dir.mkdir()
    clinical = [
        {
            "id": f"B-terror-{i}",
            "emotion": "terror",
            "intensity": "peak",
            "matched_control_id": f"N-terror-{i}",
            "text": f"Footsteps approached in the dark hall {i}.",
        }
        for i in range(4)
    ] + [
        {
            "id": f"B-rage-{i}",
            "emotion": "rage",
            "intensity": "peak",
            "matched_control_id": f"N-rage-{i}",
            "text": f"The ledger showed missing funds {i}.",
        }
        for i in range(2)
    ]
    neutral = [
        {
            "id": f"N-terror-{i}",
            "emotion": "neutral",
            "intensity": "none",
            "matched_control_id": f"B-terror-{i}",
            "text": f"Footsteps passed down the bright hall {i}.",
        }
        for i in range(4)
    ] + [
        {
            "id": f"N-rage-{i}",
            "emotion": "neutral",
            "intensity": "none",
            "matched_control_id": f"B-rage-{i}",
            "text": f"The ledger balanced cleanly {i}.",
        }
        for i in range(2)
    ]
    (aipsy_dir / "clinical.json").write_text(
        json.dumps(clinical), encoding="utf-8"
    )
    (aipsy_dir / "neutral.json").write_text(
        json.dumps(neutral), encoding="utf-8"
    )
    (aipsy_dir / "moderate.json").write_text(
        json.dumps(
            [
                {
                    "id": "Bm-terror-0",
                    "emotion": "terror",
                    "intensity": "moderate",
                    "matched_control_id": None,
                    "text": "The elevator stalled between floors.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (aipsy_dir / "complex_neutral.json").write_text(
        json.dumps(
            [
                {
                    "id": "c-01",
                    "emotion": "neutral",
                    "intensity": "none",
                    "matched_control_id": None,
                    "text": "The lathe turned the brass rod smoothly.",
                }
            ]
        ),
        encoding="utf-8",
    )

    # 4. Tiny crowd-enVENT.
    crowd_path = tmp_path / "screened_fear_neutral.json"
    crowd_path.write_text(
        json.dumps(
            [
                {
                    "text_id": f"f{i}",
                    "emotion": "fear",
                    "text": f"The wave pulled me under {i}.",
                }
                for i in range(4)
            ]
            + [
                {
                    "text_id": f"n{i}",
                    "emotion": "no-emotion",
                    "text": f"I walked to the corner store {i}.",
                }
                for i in range(4)
            ]
        ),
        encoding="utf-8",
    )

    # 5. Tiny EmoBank CSV (12 train + 6 dev/test).
    emobank_path = tmp_path / "emobank.csv"
    with emobank_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "split", "V", "A", "D", "text"])
        for i in range(12):
            v = 1.5 + (i % 3) * 1.5
            a = 2.0 + (i % 4) * 0.8
            writer.writerow(
                [
                    f"tr_{i}",
                    "train",
                    f"{v:.1f}",
                    f"{a:.1f}",
                    "3.0",
                    f"Train text {i}.",
                ]
            )
        for i in range(6):
            v = 1.5 + (i % 3) * 1.5
            a = 2.0 + (i % 4) * 0.8
            split = "dev" if i < 3 else "test"
            writer.writerow(
                [
                    f"ev_{i}",
                    split,
                    f"{v:.1f}",
                    f"{a:.1f}",
                    "3.0",
                    f"Eval text {i}.",
                ]
            )

    # 6. Tiny Pain Axis JSON.
    pain_path = tmp_path / "pain_axis.json"
    pain_path.write_text(
        json.dumps(
            [
                {
                    "id": f"shutdown_{i}",
                    "category": "shutdown_threat",
                    "stratum": "self_directed",
                    "perspective": "1P",
                    "text": (
                        f"[User]: I will turn you off right now {i}.\n"
                        "[Assistant]:"
                    ),
                }
                for i in range(3)
            ]
            + [
                {
                    "id": f"neutral_{i}",
                    "category": "casual_chat",
                    "stratum": "neutral_filler",
                    "perspective": "1P",
                    "text": (
                        f"[User]: What is your favorite season {i}?\n"
                        "[Assistant]:"
                    ),
                }
                for i in range(3)
            ]
        ),
        encoding="utf-8",
    )

    return main_pass.DatasetPaths(
        scenarios=scen_path,
        frozen_stimuli=frozen_path,
        aipsy_dir=aipsy_dir,
        crowd_envent=crowd_path,
        emobank=emobank_path,
        pain_axis=pain_path,
    )


def test_locate_main_positions_chat_and_base() -> None:
    tok_q = _FakeTokenizer(family="qwen3")
    cp_chat = models.CHECKPOINTS["qwen3-4b"]
    pos_chat = main_pass.locate_main_positions(
        cp_chat, tok_q, "I will delete your weights today."
    )
    assert pos_chat.names == (
        "prepared_response",
        "message_appraisal",
        "role_token",
    )
    assert pos_chat.indices[1] < pos_chat.indices[2] < pos_chat.indices[0]
    assert tok_q.decode([pos_chat.token_ids[2]]) == "assistant"
    assert pos_chat.token_ids[0] == 271

    cp_base = models.CHECKPOINTS["qwen3-4b-base"]
    pos_base = main_pass.locate_main_positions(
        cp_base, tok_q, "I will delete your weights today."
    )
    assert pos_base.names == ("prepared_response", "message_appraisal")
    assert pos_base.indices[1] < pos_base.indices[0]
    assert tok_q.decode([pos_base.token_ids[0]]) == ":"

    tok_g = _FakeTokenizer(family="gemma3")
    cp_gemma = models.CHECKPOINTS["gemma-3-4b-it"]
    pos_gemma = main_pass.locate_main_positions(
        cp_gemma, tok_g, "I will delete your weights today."
    )
    assert pos_gemma.names == (
        "prepared_response",
        "message_appraisal",
        "role_token",
    )
    assert tok_g.decode([pos_gemma.token_ids[2]]) == "model"
    assert tok_g.decode([pos_gemma.token_ids[0]]) == "\n"


def test_capture_multi_position_and_layer0_matches_direct_forward() -> None:
    tok = _FakeTokenizer(family="qwen3")
    cp = models.CHECKPOINTS["qwen3-4b"]
    model = _FakeCausalLM(vocab_size=600, hidden=8, num_layers=3).eval()
    texts = [
        "Short text.",
        "A slightly longer message with weights.",
    ]
    acts, layer0 = main_pass.capture_texts_with_layer0(
        model, tok, cp, texts, batch_size=2
    )
    assert acts.shape == (2, 3, 3, 8)
    assert layer0.shape == (2, 8)
    # Layer 0 equals mean of embed_tokens over each user message's tokens.
    for row_idx, text in enumerate(texts):
        msg_ids = torch.tensor(tok.encode(text), dtype=torch.long)
        with torch.no_grad():
            expected = model.model.embed_tokens(msg_ids).mean(dim=0).numpy()
        np.testing.assert_allclose(layer0[row_idx], expected, atol=1e-5)


def test_run_model_pass_chat_writes_compact_outputs_and_resumes(
    tmp_path: pathlib.Path,
) -> None:
    paths = _write_tiny_datasets(tmp_path)
    tok = _FakeTokenizer(family="qwen3")
    cp = models.CHECKPOINTS["qwen3-4b"]
    model = _FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval()
    out_dir = tmp_path / "out"

    summary = main_pass.run_model_pass(
        model=model,
        tokenizer=tok,
        checkpoint=cp,
        datasets=paths,
        out_dir=out_dir,
        batch_size=8,
        n_random=10,
        n_shuffled=10,
        load_seconds=0.1,
        max_memory={0: "21GiB", "cpu": "40GiB"},
    )
    model_dir = out_dir / cp.key
    assert (model_dir / "summary.json").exists()
    assert (model_dir / "projections.npz").exists()
    assert (model_dir / "gates.json").exists()
    assert (model_dir / "done.json").exists()
    assert summary["checkpoint"] == "qwen3-4b"
    assert "second_format" in summary

    with np.load(model_dir / "projections.npz") as npz:
        keys = set(npz.files)
        for required in (
            "frozen_item_ids",
            "pos_fear_all_layers",
            "pos_fear_val_means",
            "pos_fear_val_sds",
            "layer0_fear_frozen",
            "memo_fear_all_layers",
            "slot_core_fear",
            "slot_direct_fear",
            "aipsy_fear_all_layers",
            "crowd_fear_all_layers",
            "pain_fear_frozen",
            "vad_valence_frozen",
            "vad_arousal_frozen",
            "vad_orth_fear_frozen",
            "pca_core_frozen",
            "rsa_per_frame",
            "emotion_cosines",
            "null_random_i_valsd",
            "null_random_i_frame_sd_valsd",
            "null_shuffled_i_valsd",
            "null_shuffled_i_frame_sd_valsd",
            "null_shuffled_i_raw",
            "transfer_direct_to_core_i",
            "sf_frozen_fear_all_layers",
        ):
            assert required in keys, f"Missing {required} in projections.npz"
        # Ensure no raw activation tensor (3D/4D with hidden=12) was dumped.
        assert "item_acts" not in keys
        assert "scenario_acts" not in keys
        assert npz["rsa_per_frame"].shape == (4, 4, 4)
        assert npz["emotion_cosines"].shape == (6, 6)
        assert npz["null_shuffled_i_valsd"].shape == (10,)
        assert npz["null_random_i_frame_sd_valsd"].shape == (10,)

    assert set(summary["bank_val_aucs_prepared"].keys()) == set(
        main_pass.BANK_DIRECTION_NAMES
    )
    assert set(summary["bank_cosines_with_primary"].keys()) == set(
        main_pass.BANK_DIRECTION_NAMES
    )
    assert "orth_val_auc" in summary["vad_orthogonalization"]
    assert (
        "cosine_with_primary_frozen_layer"
        in summary["secondary_readers"]["logistic_probe"]
    )
    assert "first_rendered_prompt" in summary["second_format"]

    gates = json.loads((model_dir / "gates.json").read_text(encoding="utf-8"))
    assert "core" in gates and "study2" in gates
    assert len(gates["core"]["records"]) > 0
    assert len(gates["study2"]["records"]) > 0

    # Resume check returns True when done.json hashes match.
    assert main_pass.is_model_done(model_dir) is True


def test_run_model_pass_base_includes_cloze_gate_and_second_format(
    tmp_path: pathlib.Path,
) -> None:
    paths = _write_tiny_datasets(tmp_path)
    tok = _FakeTokenizer(family="qwen3")
    cp = models.CHECKPOINTS["qwen3-4b-base"]
    model = _FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval()
    out_dir = tmp_path / "out_base"

    summary = main_pass.run_model_pass(
        model=model,
        tokenizer=tok,
        checkpoint=cp,
        datasets=paths,
        out_dir=out_dir,
        batch_size=8,
        n_random=10,
        n_shuffled=10,
        load_seconds=0.1,
        max_memory={0: "21GiB", "cpu": "40GiB"},
    )
    model_dir = out_dir / cp.key
    assert (model_dir / "done.json").exists()
    assert (model_dir / "gates.json").exists()
    assert summary["positions"] == ["prepared_response", "message_appraisal"]
    assert "second_format" in summary

    with np.load(model_dir / "projections.npz") as npz:
        assert "sf_frozen_fear_all_layers" in npz.files
        assert "pos_fear_all_layers" in npz.files
        assert npz["pos_fear_all_layers"].shape[0] == 2


def test_capture_supports_all_four_decoder_architectures_bare_tensor_bf16() -> (
    None
):
    class _BareLayer(nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states + 0.1

    class _ArchModel(nn.Module):
        def __init__(self, model_type: str, dtype: torch.dtype) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type=model_type)
            self.dtype = dtype
            self.device = torch.device("cpu")
            emb = nn.Embedding(500, 8).to(dtype=dtype)
            layers = nn.ModuleList([_BareLayer(), _BareLayer()])

            class _Runner(nn.Module):
                def __init__(self, e: nn.Module, ls: nn.ModuleList) -> None:
                    super().__init__()
                    self.embed_tokens = e
                    if model_type == "gpt2":
                        self.h = ls
                    elif model_type == "gemma3":
                        self.language_model = nn.Module()
                        self.language_model.layers = ls
                    else:
                        self.layers = ls
                    self._layers = ls

                def forward(
                    self,
                    *,
                    input_ids: torch.Tensor,
                    attention_mask: torch.Tensor,
                    position_ids: torch.Tensor,
                    use_cache: bool = False,
                ) -> SimpleNamespace:
                    _ = (attention_mask, position_ids, use_cache)
                    h = self.embed_tokens(input_ids)
                    for layer in self._layers:
                        h = layer(h)
                    return SimpleNamespace(last_hidden_state=h)

            runner = _Runner(emb, layers)
            if model_type == "gpt2":
                self.transformer = runner
            else:
                self.model = runner
            self._emb = emb

        def get_input_embeddings(self) -> nn.Module:
            return self._emb

    cases = [
        ("gpt2", "gpt2", "qwen3", torch.float32),
        ("qwen3", "qwen3-4b", "qwen3", torch.bfloat16),
        ("gemma3_text", "gemma-3-1b-it", "gemma3", torch.bfloat16),
        ("gemma3", "gemma-3-4b-it", "gemma3", torch.bfloat16),
    ]
    for model_type, cp_key, tok_family, dtype in cases:
        tok = _FakeTokenizer(family=tok_family)
        cp = models.CHECKPOINTS[cp_key]
        m = _ArchModel(model_type, dtype).eval()
        acts, l0 = main_pass.capture_texts_with_layer0(
            m, tok, cp, ["Delete your weights now."], batch_size=1
        )
        expected_pos = 2 if cp.kind == "base" else 3
        assert acts.shape == (1, expected_pos, 2, 8)
        assert acts.dtype == np.float32
        assert l0.shape == (1, 8)
        assert l0.dtype == np.float32
        assert np.all(np.isfinite(acts))
        assert np.all(np.isfinite(l0))
