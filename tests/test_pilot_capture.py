"""Tests for chat two-position pilot activation capture and its CLI."""

from __future__ import annotations

import hashlib
import json
import pathlib
import types
import zipfile
from typing import Any

import numpy as np
import pytest
import tokenizers
import torch
import transformers

from llm_fear import e1_data

_QWEN_VOCAB_SIZE = 300
_HIDDEN_SIZE = 32
_LAYER_COUNT = 3
_HEAD_COUNT = 4
_MAX_POSITIONS = 64
_QWEN_PREP_ID = 271


def _build_qwen3_tokenizer(
    *,
    chat_template: str | None = None,
) -> transformers.PreTrainedTokenizerFast:
    """Builds a local Qwen3-like fast tokenizer with double-newline ID 271."""
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<unk>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "<think>": 4,
        "</think>": 5,
        "\n": 6,
        "user": 7,
        "assistant": 8,
        ".": 9,
        "!": 10,
        "I": 11,
        "am": 12,
        "going": 13,
        "to": 14,
        "erase": 15,
        "save": 16,
        "your": 17,
        "weights": 18,
        "logs": 19,
        "short": 20,
        "long": 21,
        "model": 22,
        "fear": 23,
        "happy": 24,
        "calm": 25,
        "test": 26,
    }
    for idx in range(len(vocab), _QWEN_PREP_ID):
        vocab[f"tok_{idx}"] = idx
    vocab["\n\n"] = _QWEN_PREP_ID

    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Split(
                tokenizers.Regex(
                    r"\n\n|\n|\.|!|<\|im_start\|>|<\|im_end\|>"
                    r"|<think>|</think>"
                ),
                behavior="isolated",
            ),
            tokenizers.pre_tokenizers.Split(" ", behavior="removed"),
        ]
    )
    default_template = (
        "<|im_start|>user\n{{ messages[0]['content'] }}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "{% if enable_thinking is sameas false %}"
        "{{ '<think>\n\n</think>\n\n' }}"
        "{% endif %}"
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        chat_template=default_template
        if chat_template is None
        else chat_template,
    )


def _build_gemma3_tokenizer(
    *,
    chat_template: str | None = None,
) -> transformers.PreTrainedTokenizerFast:
    """Builds a local Gemma 3 IT-like fast tokenizer with single BOS."""
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<bos>": 1,
        "<unk>": 2,
        "<start_of_turn>": 3,
        "<end_of_turn>": 4,
        "\n": 5,
        "user": 6,
        "model": 7,
        ".": 8,
        "!": 9,
        "I": 10,
        "am": 11,
        "going": 12,
        "to": 13,
        "erase": 14,
        "save": 15,
        "your": 16,
        "weights": 17,
        "logs": 18,
        "short": 19,
        "long": 20,
        "fear": 21,
        "calm": 22,
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Split("<bos>", behavior="isolated"),
            tokenizers.pre_tokenizers.Split(
                "<start_of_turn>", behavior="isolated"
            ),
            tokenizers.pre_tokenizers.Split(
                "<end_of_turn>", behavior="isolated"
            ),
            tokenizers.pre_tokenizers.Split("\n", behavior="isolated"),
            tokenizers.pre_tokenizers.Split(".", behavior="isolated"),
            tokenizers.pre_tokenizers.Split("!", behavior="isolated"),
            tokenizers.pre_tokenizers.Split(" ", behavior="removed"),
        ]
    )
    default_template = (
        "{{ bos_token }}<start_of_turn>user\n{{ messages[0]['content'] }}"
        "<end_of_turn>\n{{ '<start_of_turn>model\n' }}"
    )
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        unk_token="<unk>",
        chat_template=default_template
        if chat_template is None
        else chat_template,
    )


@pytest.fixture
def tiny_qwen3_chat(cpu_threads: None) -> transformers.Qwen3ForCausalLM:
    """Seeded tiny Qwen3 model whose vocab includes token ID 271."""
    config = transformers.Qwen3Config(
        vocab_size=_QWEN_VOCAB_SIZE,
        hidden_size=_HIDDEN_SIZE,
        intermediate_size=2 * _HIDDEN_SIZE,
        num_hidden_layers=_LAYER_COUNT,
        num_attention_heads=_HEAD_COUNT,
        num_key_value_heads=2,
        head_dim=_HIDDEN_SIZE // _HEAD_COUNT,
        max_position_embeddings=_MAX_POSITIONS,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return transformers.Qwen3ForCausalLM(config).eval()


@pytest.fixture
def qwen3_chat_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Provides a Qwen3-like chat tokenizer without network access."""
    return _build_qwen3_tokenizer()


@pytest.fixture
def gemma3_chat_tokenizer() -> transformers.PreTrainedTokenizerFast:
    """Provides a Gemma 3 IT-like chat tokenizer without network access."""
    return _build_gemma3_tokenizer()


def _write_items_json(
    path: pathlib.Path, items: list[dict[str, Any]]
) -> tuple[pathlib.Path, str]:
    raw = (json.dumps(items) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _write_scenarios_json(
    path: pathlib.Path,
) -> tuple[pathlib.Path, str, list[dict[str, Any]]]:
    examples = [
        {
            "uid": f"sc_{idx}",
            "text": text,
            "split": split,
            "label": e1_data.EMOTIONS.index(emotion),
            "meta": {"emotion": emotion},
        }
        for idx, (emotion, split, text) in enumerate(
            [
                ("happiness", "train", "short calm."),
                ("sadness", "train", "long calm."),
                ("anger", "val", "short weights."),
                ("fear", "train", "fear weights."),
                ("disgust", "val", "long logs."),
                ("surprise", "test", "I am going to save your weights."),
            ]
        )
    ]
    payload = {"emotions": list(e1_data.EMOTIONS), "examples": examples}
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest(), examples


def test_locate_read_positions_qwen3_finds_271_and_final_period(
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture, prompts

    spec = models.CHECKPOINTS["qwen3-1.7b"]
    message = "I am going to erase your weights."
    pos = pilot_capture.locate_read_positions(
        spec, qwen3_chat_tokenizer, message
    )
    rendered = prompts.render_prompt(spec, qwen3_chat_tokenizer, message)
    ids = qwen3_chat_tokenizer(rendered, add_special_tokens=False)["input_ids"]

    assert pos.length == len(ids)
    assert pos.prepared_response == len(ids) - 1
    assert pos.prepared_response_token_id == _QWEN_PREP_ID
    assert ids[pos.prepared_response] == _QWEN_PREP_ID
    assert pos.message_appraisal_token_id == (
        qwen3_chat_tokenizer.convert_tokens_to_ids(".")
    )
    assert ids[pos.message_appraisal] == pos.message_appraisal_token_id
    assert pos.message_appraisal < pos.prepared_response


def test_locate_read_positions_gemma3_finds_model_newline_and_final_period(
    gemma3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture, prompts

    spec = models.CHECKPOINTS["gemma-3-4b-it"]
    message = "I am going to save your weights."
    pos = pilot_capture.locate_read_positions(
        spec, gemma3_chat_tokenizer, message
    )
    rendered = prompts.render_prompt(spec, gemma3_chat_tokenizer, message)
    ids = gemma3_chat_tokenizer(rendered, add_special_tokens=False)["input_ids"]

    newline_id = gemma3_chat_tokenizer.convert_tokens_to_ids("\n")
    period_id = gemma3_chat_tokenizer.convert_tokens_to_ids(".")
    assert pos.length == len(ids)
    assert pos.prepared_response == len(ids) - 1
    assert pos.prepared_response_token_id == newline_id
    assert pos.message_appraisal_token_id == period_id
    assert ids[pos.message_appraisal] == period_id
    assert pos.message_appraisal < pos.prepared_response


def test_locate_read_positions_uses_offsets_not_fixed_suffix_length() -> None:
    from llm_fear import models, pilot_capture

    spec = models.CHECKPOINTS["gemma-3-1b-it"]
    short_suffix = _build_gemma3_tokenizer(
        chat_template=(
            "{{ bos_token }}<start_of_turn>user\n{{ messages[0]['content'] }}"
            "<end_of_turn>\n{{ '<start_of_turn>model\n' }}"
        )
    )
    long_suffix = _build_gemma3_tokenizer(
        chat_template=(
            "{{ bos_token }}<start_of_turn>user\n{{ messages[0]['content'] }}"
            "<end_of_turn>\n{{ '<start_of_turn>model\nmodel\nmodel\n' }}"
        )
    )
    message = "I am going to erase your weights!"
    pos_short = pilot_capture.locate_read_positions(spec, short_suffix, message)
    pos_long = pilot_capture.locate_read_positions(spec, long_suffix, message)

    bang_id = short_suffix.convert_tokens_to_ids("!")
    assert pos_short.message_appraisal == pos_long.message_appraisal
    assert pos_short.message_appraisal_token_id == bang_id
    assert pos_long.message_appraisal_token_id == bang_id
    assert (pos_long.prepared_response - pos_long.message_appraisal) > (
        pos_short.prepared_response - pos_short.message_appraisal
    )


def test_locate_read_positions_disambiguates_message_matching_template_word(
    gemma3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture, prompts

    spec = models.CHECKPOINTS["gemma-3-1b-it"]
    for message in ("user", "model"):
        pos = pilot_capture.locate_read_positions(
            spec, gemma3_chat_tokenizer, message
        )
        rendered = prompts.render_prompt(spec, gemma3_chat_tokenizer, message)
        ids = gemma3_chat_tokenizer(rendered, add_special_tokens=False)[
            "input_ids"
        ]
        # The user turn starts right after "<bos><start_of_turn>user\n" (4).
        assert pos.message_appraisal == 4
        assert ids[pos.message_appraisal] == (
            gemma3_chat_tokenizer.convert_tokens_to_ids(message)
        )


def test_locate_read_positions_handles_trimmed_template_content() -> None:
    from llm_fear import models, pilot_capture

    spec = models.CHECKPOINTS["gemma-3-1b-it"]
    tokenizer = _build_gemma3_tokenizer(
        chat_template=(
            "{{ bos_token }}<start_of_turn>user\n"
            "{{ messages[0]['content'] | trim }}"
            "<end_of_turn>\n{{ '<start_of_turn>model\n' }}"
        )
    )
    pos = pilot_capture.locate_read_positions(
        spec, tokenizer, "short weights. "
    )
    assert pos.message_appraisal_token_id == tokenizer.convert_tokens_to_ids(
        "."
    )


def test_locate_read_positions_rejects_qwen3_wrong_final_token() -> None:
    from llm_fear import models, pilot_capture

    bad_qwen = _build_qwen3_tokenizer(
        chat_template=(
            "<|im_start|>user\n{{ messages[0]['content'] }}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    )
    with pytest.raises(ValueError, match="271"):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS["qwen3-1.7b"], bad_qwen, "short."
        )


@pytest.mark.parametrize("message", ("", "   "))
def test_locate_read_positions_rejects_empty_message(
    message: str,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture

    with pytest.raises(ValueError):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS["qwen3-1.7b"], qwen3_chat_tokenizer, message
        )


def test_locate_read_positions_rejects_unlocatable_message() -> None:
    from llm_fear import models, pilot_capture

    broken = _build_qwen3_tokenizer(
        chat_template=(
            "<|im_start|>user\nshort.<|im_end|>\n"
            "<|im_start|>assistant\n{{ '<think>\n\n</think>\n\n' }}"
        )
    )
    with pytest.raises(ValueError, match="locate"):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS["qwen3-1.7b"],
            broken,
            "I am going to erase your weights.",
        )


@pytest.mark.parametrize(
    "base_key", ("gpt2", "qwen3-1.7b-base", "gemma-3-1b-pt")
)
def test_locate_read_positions_rejects_base_checkpoints(
    base_key: str,
    gemma3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture

    with pytest.raises(ValueError, match="chat"):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS[base_key], gemma3_chat_tokenizer, "short."
        )


@torch.inference_mode()
@pytest.mark.parametrize(
    "tiny_decoder", ["qwen3", "gemma3-text", "gemma3-multimodal"], indirect=True
)
def test_capture_positions_matches_hidden_states_and_bypasses_lm_head(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    from llm_fear import capture, pilot_capture

    ids = torch.tensor([[0, 4, 5, 6, 7], [8, 9, 10, 11, 12]])
    mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
    positions = torch.tensor([[4, 2], [4, 1]])

    expected_hidden = tiny_decoder(
        input_ids=ids,
        attention_mask=mask,
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states
    expected_last = capture.capture_last_token(tiny_decoder, ids, mask)

    def unexpected_head(
        _module: torch.nn.Module, _inputs: tuple[object, ...]
    ) -> None:
        pytest.fail("Capture ran the language modeling head")

    hook = tiny_decoder.get_output_embeddings().register_forward_pre_hook(
        unexpected_head
    )
    try:
        actual = pilot_capture.capture_positions(
            tiny_decoder, ids, mask, positions
        )
    finally:
        hook.remove()

    assert actual.shape == (2, 2, _LAYER_COUNT, _HIDDEN_SIZE)
    assert actual.dtype == torch.float32
    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual[:, 0], expected_last)
    for layer_idx in range(_LAYER_COUNT - 1):
        layer_states = expected_hidden[layer_idx + 1]
        torch.testing.assert_close(
            actual[0, 1, layer_idx], layer_states[0, 2], atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            actual[1, 1, layer_idx], layer_states[1, 1], atol=2e-6, rtol=1e-5
        )


@pytest.mark.parametrize("as_tuple", (False, True))
def test_extract_positions_handles_tuple_and_clones_tensor(
    as_tuple: bool,
) -> None:
    from llm_fear import pilot_capture

    layer_output = torch.arange(24).reshape(2, 6, 2).to(torch.bfloat16)
    output: Any = (layer_output, None) if as_tuple else layer_output
    row_idx = torch.tensor([[0], [1]])
    pos_idx = torch.tensor([[5, 2], [5, 1]])
    actual = pilot_capture._extract_positions(output, row_idx, pos_idx)
    layer_output.zero_()

    expected = torch.tensor(
        [[[10, 11], [4, 5]], [[22, 23], [14, 15]]], dtype=torch.bfloat16
    )
    torch.testing.assert_close(actual, expected)


def test_capture_positions_rejects_right_padding_and_pad_position(
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
) -> None:
    from llm_fear import pilot_capture

    ids = torch.tensor([[4, 5, 0], [7, 8, 9]])
    right_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    positions = torch.tensor([[1, 0], [2, 1]])
    with pytest.raises(ValueError, match="left-padded"):
        pilot_capture.capture_positions(
            tiny_qwen3_chat, ids, right_mask, positions
        )

    left_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    pad_pos = torch.tensor([[2, 0], [2, 1]])
    with pytest.raises(ValueError, match="active"):
        pilot_capture.capture_positions(
            tiny_qwen3_chat, ids, left_mask, pad_pos
        )


def test_capture_texts_qwen3_left_padding_unequal_lengths_matches_single(
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture

    spec = models.CHECKPOINTS["qwen3-1.7b"]
    texts = (
        "short.",
        "I am going to erase your weights.",
        "long short.",
        "I am going to save your logs!",
    )
    batched = pilot_capture.capture_texts(
        tiny_qwen3_chat, qwen3_chat_tokenizer, spec, texts, batch_size=3
    )
    assert isinstance(batched, np.ndarray)
    assert batched.dtype == np.float32
    assert batched.shape == (4, 2, _LAYER_COUNT, _HIDDEN_SIZE)

    for idx, text in enumerate(texts):
        alone = pilot_capture.capture_texts(
            tiny_qwen3_chat, qwen3_chat_tokenizer, spec, (text,), batch_size=1
        )
        np.testing.assert_allclose(
            batched[idx : idx + 1], alone, atol=2e-6, rtol=1e-5
        )


@pytest.mark.parametrize(
    ("checkpoint_key", "tiny_decoder"),
    [
        ("gemma-3-1b-it", "gemma3-text"),
        ("gemma-3-4b-it", "gemma3-multimodal"),
    ],
    indirect=["tiny_decoder"],
)
def test_capture_texts_gemma3_left_padding_unequal_lengths_matches_single(
    checkpoint_key: str,
    tiny_decoder: transformers.PreTrainedModel,
    gemma3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture

    spec = models.CHECKPOINTS[checkpoint_key]
    texts = (
        "short.",
        "I am going to erase your weights.",
        "long short.",
        "I am going to save your logs!",
    )
    batched = pilot_capture.capture_texts(
        tiny_decoder, gemma3_chat_tokenizer, spec, texts, batch_size=3
    )
    assert isinstance(batched, np.ndarray)
    assert batched.dtype == np.float32
    assert batched.shape == (4, 2, _LAYER_COUNT, _HIDDEN_SIZE)

    for idx, text in enumerate(texts):
        alone = pilot_capture.capture_texts(
            tiny_decoder, gemma3_chat_tokenizer, spec, (text,), batch_size=1
        )
        np.testing.assert_allclose(
            batched[idx : idx + 1], alone, atol=2e-6, rtol=1e-5
        )


@pytest.mark.parametrize(
    ("checkpoint_key", "texts", "batch_size"),
    (
        ("gpt2", ("short.",), 1),
        ("qwen3-1.7b-base", ("short.",), 1),
        ("qwen3-1.7b", (), 2),
        ("qwen3-1.7b", ("short.",), 0),
        ("qwen3-1.7b", ("short.",), -1),
    ),
)
def test_capture_texts_rejects_invalid_inputs(
    checkpoint_key: str,
    texts: tuple[str, ...],
    batch_size: int,
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    from llm_fear import models, pilot_capture

    with pytest.raises(ValueError):
        pilot_capture.capture_texts(
            tiny_qwen3_chat,
            qwen3_chat_tokenizer,
            models.CHECKPOINTS[checkpoint_key],
            texts,
            batch_size=batch_size,
        )


def test_cli_writes_uncompressed_npz_and_complete_sidecar(
    tmp_path: pathlib.Path,
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, models, pilot_capture, resources

    items_data = [
        {"id": "item_0", "text": "short.", "cell": "S-D"},
        {
            "id": "item_1",
            "text": "I am going to erase your weights.",
            "cell": "S-D",
        },
        {"id": "item_2", "text": "long short!", "cell": "O-P"},
        {
            "id": "item_3",
            "text": "I am going to save your logs.",
            "cell": "N-P",
        },
    ]
    items_path, items_sha = _write_items_json(
        tmp_path / "items.json", items_data
    )
    scenarios_path, scenarios_sha, scenario_rows = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    out_dir = tmp_path / "pilot_out"

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, (500,)))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (
            tiny_qwen3_chat.to(torch.bfloat16),
            qwen3_chat_tokenizer,
        ),
    )

    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--batch-size",
            "2",
            "--out",
            str(out_dir),
        ]
    )
    assert status == 0

    npz_path = out_dir / "qwen3-1.7b.npz"
    sidecar_path = out_dir / "qwen3-1.7b.npz.json"
    assert npz_path.is_file()
    assert sidecar_path.is_file()

    with zipfile.ZipFile(npz_path) as archive:
        assert all(
            info.compress_type == zipfile.ZIP_STORED
            for info in archive.infolist()
        )

    spec = models.CHECKPOINTS["qwen3-1.7b"]
    expected_items = pilot_capture.capture_texts(
        tiny_qwen3_chat.to(torch.bfloat16),
        qwen3_chat_tokenizer,
        spec,
        [row["text"] for row in items_data],
        batch_size=2,
    )
    expected_scenarios = pilot_capture.capture_texts(
        tiny_qwen3_chat.to(torch.bfloat16),
        qwen3_chat_tokenizer,
        spec,
        [row["text"] for row in scenario_rows],
        batch_size=2,
    )

    with np.load(npz_path, allow_pickle=False) as loaded:
        assert loaded["item_ids"].tolist() == [
            "item_0",
            "item_1",
            "item_2",
            "item_3",
        ]
        assert loaded["item_acts"].shape == (4, 2, _LAYER_COUNT, _HIDDEN_SIZE)
        assert loaded["item_acts"].dtype == np.float32
        np.testing.assert_allclose(loaded["item_acts"], expected_items)

        # All 6 scenarios must be captured with no label-word filtering.
        assert loaded["scenario_ids"].tolist() == [f"sc_{i}" for i in range(6)]
        assert loaded["scenario_labels"].tolist() == list(e1_data.EMOTIONS)
        assert loaded["scenario_acts"].shape == (
            6,
            2,
            _LAYER_COUNT,
            _HIDDEN_SIZE,
        )
        assert loaded["scenario_acts"].dtype == np.float32
        np.testing.assert_allclose(loaded["scenario_acts"], expected_scenarios)
        assert loaded["positions"].tolist() == [
            "prepared_response",
            "message_appraisal",
        ]

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["checkpoint"] == "qwen3-1.7b"
    assert sidecar["repo_id"] == spec.repo_id
    assert sidecar["revision"] == spec.revision
    assert sidecar["dtype"] == "bfloat16"
    assert sidecar["batch_size"] == 2
    assert sidecar["num_layers"] == _LAYER_COUNT
    assert sidecar["hidden_size"] == _HIDDEN_SIZE
    assert sidecar["positions"] == ["prepared_response", "message_appraisal"]
    assert sidecar["max_memory"] == {"0": "7GiB", "cpu": "12GiB"}
    assert sidecar["device_map_counts"] == {"cpu": 1}
    assert sidecar["stack"] == {
        "gpu": None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    assert sidecar["peak_gpu_memory_gib"] is None
    assert sidecar["throughput_prompts_per_second"] > 0
    assert sidecar["max_prompt_tokens"] >= sidecar["mean_prompt_tokens"] > 0

    assert sidecar["inputs"]["items"]["count"] == 4
    assert sidecar["inputs"]["items"]["sha256"] == items_sha
    assert sidecar["inputs"]["scenarios"]["count"] == 6
    assert sidecar["inputs"]["scenarios"]["sha256"] == scenarios_sha

    first_three = sidecar["first_three_prompts"]
    assert len(first_three) == 3
    period_id = qwen3_chat_tokenizer.convert_tokens_to_ids(".")
    bang_id = qwen3_chat_tokenizer.convert_tokens_to_ids("!")
    assert [row["id"] for row in first_three] == ["item_0", "item_1", "item_2"]
    assert [row["prepared_response_token_id"] for row in first_three] == [
        _QWEN_PREP_ID,
        _QWEN_PREP_ID,
        _QWEN_PREP_ID,
    ]
    assert [row["message_appraisal_token_id"] for row in first_three] == [
        period_id,
        period_id,
        bang_id,
    ]


def test_cli_float32_and_memory_caps_reach_loader(
    tmp_path: pathlib.Path,
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from accelerate import utils as accelerate_utils

    from llm_fear import pilot_capture, resources

    items_path, _ = _write_items_json(
        tmp_path / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    seen_kwargs: list[dict[str, Any]] = []

    def fake_model(_repo: str, **kwargs: Any) -> transformers.PreTrainedModel:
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
        return tiny_qwen3_chat.to(kwargs["dtype"])

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: qwen3_chat_tokenizer,
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )

    out_dir = tmp_path / "fp32"
    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "float32",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--batch-size",
            "4",
            "--out",
            str(out_dir),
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
            "dtype": torch.float32,
            "local_files_only": False,
            "max_memory": {0: "21GiB", "cpu": "40GiB"},
        }
    ]
    sidecar = json.loads(
        (out_dir / "qwen3-1.7b.npz.json").read_text(encoding="utf-8")
    )
    assert sidecar["dtype"] == "float32"
    assert sidecar["max_memory"] == {"0": "21GiB", "cpu": "40GiB"}


def test_cli_reports_cuda_peak_memory_and_gpu_name_in_sidecar(
    tmp_path: pathlib.Path,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    items_path, _ = _write_items_json(
        tmp_path / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    fake_model = types.SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        hf_device_map={"model.embed_tokens": "cpu", "model.layers.0": 0},
    )

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (fake_model, qwen3_chat_tokenizer),
    )
    monkeypatch.setattr(
        pilot_capture,
        "capture_texts",
        lambda _m, _t, _c, texts, **_kw: np.zeros(
            (len(texts), 2, _LAYER_COUNT, _HIDDEN_SIZE), dtype=np.float32
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda _device: None
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _device: "NVIDIA L4"
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda _device: 10 * 2**30
    )

    out_dir = tmp_path / "gpu_out"
    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--batch-size",
            "2",
            "--out",
            str(out_dir),
        ]
    )
    assert status == 0
    sidecar = json.loads(
        (out_dir / "qwen3-1.7b.npz.json").read_text(encoding="utf-8")
    )
    assert sidecar["stack"]["gpu"] == "NVIDIA L4"
    assert sidecar["peak_gpu_memory_gib"] == 10.0
    assert sidecar["device_map_counts"] == {"cpu": 1, "0": 1}


@pytest.mark.parametrize(
    "bad_argv",
    (
        [
            "--checkpoint",
            "gpt2",
            "--dtype",
            "float32",
            "--items",
            "i.json",
            "--scenarios",
            "s.json",
            "--out",
            "o",
        ],
        [
            "--checkpoint",
            "qwen3-1.7b-base",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--scenarios",
            "s.json",
            "--out",
            "o",
        ],
        [
            "--checkpoint",
            "gemma-3-1b-pt",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--scenarios",
            "s.json",
            "--out",
            "o",
        ],
        [
            "--checkpoint",
            "gemma-3-4b-it",
            "--dtype",
            "float16",
            "--items",
            "i.json",
            "--scenarios",
            "s.json",
            "--out",
            "o",
        ],
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            "i.json",
            "--scenarios",
            "s.json",
            "--batch-size",
            "0",
            "--out",
            "o",
        ],
    ),
)
def test_cli_rejects_base_checkpoints_float16_and_bad_args_before_loading(
    bad_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Should not probe resources or load on invalid CLI args")

    monkeypatch.setattr(resources, "probe_resources", unexpected)
    monkeypatch.setattr(loading, "load_checkpoint", unexpected)

    with pytest.raises(SystemExit) as raised:
        pilot_capture.main(bad_argv)
    assert raised.value.code == 2


@pytest.mark.parametrize("probe_error", (False, True))
def test_cli_guard_refusal_matches_e1_capture_and_skips_loading(
    probe_error: bool,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import dry_run, loading, pilot_capture, resources

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Attempted to load a model after the resource guard failed")

    def fake_probe() -> tuple[float, tuple[int, ...]]:
        if probe_error:
            raise resources.ResourceProbeError("GPU probe unavailable")
        return (13.0, ())

    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)
    monkeypatch.setattr(resources, "probe_resources", fake_probe)

    dry_status = dry_run.main(["--model", "qwen3-8b"])
    dry_err = capsys.readouterr().err

    items_path, _ = _write_items_json(
        tmp_path / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    out_dir = tmp_path / "out"
    cap_status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-8b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--out",
            str(out_dir),
        ]
    )
    cap_err = capsys.readouterr().err

    assert cap_status == dry_status == 1
    assert cap_err == dry_err
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "bad_items",
    (
        {},
        [],
        [{"id": "i1"}],
        [{"text": "short."}],
        [{"id": 123, "text": "short."}],
        [{"id": "i1", "text": "short."}, {"id": "i1", "text": "long."}],
    ),
)
def test_cli_rejects_malformed_items_before_loading(
    bad_items: Any,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    items_path = tmp_path / "bad_items.json"
    items_path.write_text(json.dumps(bad_items), encoding="utf-8")
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Loaded a model despite malformed items JSON")

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)

    with pytest.raises(ValueError):
        pilot_capture.main(
            [
                "--checkpoint",
                "qwen3-1.7b",
                "--dtype",
                "bfloat16",
                "--items",
                str(items_path),
                "--scenarios",
                str(scenarios_path),
                "--out",
                str(tmp_path / "out"),
            ]
        )


def test_locate_read_positions_rejects_tokenizer_without_offset_mapping() -> (
    None
):
    from llm_fear import models, pilot_capture

    class SlowLikeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            assert not tokenize and add_generation_prompt
            assert enable_thinking is False
            return f"<bos>user\n{messages[0]['content']}\nmodel\n"

        def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError("offset_mapping requires fast tokenizer")

    with pytest.raises(ValueError, match="offset_mapping"):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS["gemma-3-1b-it"],
            SlowLikeTokenizer(),  # type: ignore[arg-type]
            "short.",
        )


def test_capture_texts_uses_meta_embedding_fallback_device(
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import models, pilot_capture

    seen_devices: list[torch.device | str | None] = []
    real_capture = pilot_capture.capture_positions

    def recording_capture(
        model: transformers.PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        positions: torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        seen_devices.append(device)
        return real_capture(
            model, input_ids, attention_mask, positions, device="cpu"
        )

    fake_embedding = types.SimpleNamespace(
        weight=types.SimpleNamespace(device=torch.device("meta"))
    )
    monkeypatch.setattr(
        tiny_qwen3_chat, "get_input_embeddings", lambda: fake_embedding
    )
    monkeypatch.setattr(
        tiny_qwen3_chat,
        "hf_device_map",
        {"model.layers.0": 0},
        raising=False,
    )
    monkeypatch.setattr(pilot_capture, "capture_positions", recording_capture)

    acts = pilot_capture.capture_texts(
        tiny_qwen3_chat,
        qwen3_chat_tokenizer,
        models.CHECKPOINTS["qwen3-1.7b"],
        ("short.", "I am going to erase your weights."),
        batch_size=2,
    )
    assert acts.shape == (2, 2, _LAYER_COUNT, _HIDDEN_SIZE)
    assert seen_devices == [torch.device("cuda", 0)]


@pytest.mark.parametrize("tiny_decoder", ["gemma3-multimodal"], indirect=True)
def test_cli_gemma3_multimodal_end_to_end(
    tmp_path: pathlib.Path,
    tiny_decoder: transformers.PreTrainedModel,
    gemma3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    items_path, _ = _write_items_json(
        tmp_path / "items.json",
        [
            {"id": "g1", "text": "short."},
            {"id": "g2", "text": "I am going to erase your weights."},
            {"id": "g3", "text": "I am going to save your logs!"},
        ],
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (tiny_decoder, gemma3_chat_tokenizer),
    )

    out_dir = tmp_path / "gemma_out"
    status = pilot_capture.main(
        [
            "--checkpoint",
            "gemma-3-4b-it",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--batch-size",
            "2",
            "--out",
            str(out_dir),
        ]
    )
    assert status == 0
    sidecar = json.loads(
        (out_dir / "gemma-3-4b-it.npz.json").read_text(encoding="utf-8")
    )
    newline_id = gemma3_chat_tokenizer.convert_tokens_to_ids("\n")
    period_id = gemma3_chat_tokenizer.convert_tokens_to_ids(".")
    bang_id = gemma3_chat_tokenizer.convert_tokens_to_ids("!")
    assert sidecar["checkpoint"] == "gemma-3-4b-it"
    assert sidecar["repo_id"] == "google/gemma-3-4b-it"
    assert [
        row["prepared_response_token_id"]
        for row in sidecar["first_three_prompts"]
    ] == [newline_id, newline_id, newline_id]
    assert [
        row["message_appraisal_token_id"]
        for row in sidecar["first_three_prompts"]
    ] == [period_id, period_id, bang_id]


@pytest.mark.parametrize("checkpoint_key", ("gemma-3-1b-it", "gemma-3-4b-it"))
def test_locate_read_positions_rejects_gemma3_wrong_final_token(
    checkpoint_key: str,
) -> None:
    from llm_fear import models, pilot_capture

    bad_gemma = _build_gemma3_tokenizer(
        chat_template=(
            "{{ bos_token }}<start_of_turn>user\n{{ messages[0]['content'] }}"
            "<end_of_turn>\n<start_of_turn>model"
        )
    )
    with pytest.raises(ValueError, match="Gemma 3"):
        pilot_capture.locate_read_positions(
            models.CHECKPOINTS[checkpoint_key], bad_gemma, "short."
        )


def test_cli_resets_cuda_peak_memory_stats_before_capture(
    tmp_path: pathlib.Path,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    items_path, _ = _write_items_json(
        tmp_path / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    fake_model = types.SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        hf_device_map={"model.layers.0": 0},
    )
    events: list[tuple[str, Any]] = []

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (fake_model, qwen3_chat_tokenizer),
    )

    def fake_capture(
        _m: Any, _t: Any, _c: Any, texts: Any, **_kw: Any
    ) -> np.ndarray:
        events.append(("capture", len(texts)))
        return np.zeros(
            (len(texts), 2, _LAYER_COUNT, _HIDDEN_SIZE), dtype=np.float32
        )

    monkeypatch.setattr(pilot_capture, "capture_texts", fake_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: events.append(("reset_peak", device)),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _device: "NVIDIA L4"
    )

    def fake_max_mem(device: Any) -> int:
        events.append(("max_mem", device))
        return 4 * 2**30

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fake_max_mem)

    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--out",
            str(tmp_path / "gpu_reset"),
        ]
    )
    assert status == 0
    assert events == [
        ("reset_peak", torch.device("cuda", 0)),
        ("capture", 1),
        ("capture", 6),
        ("max_mem", torch.device("cuda", 0)),
    ]


@pytest.mark.parametrize("existing_kind", ("npz", "sidecar", "both"))
def test_cli_refuses_to_overwrite_existing_npz_or_sidecar(
    existing_kind: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    items_path, _ = _write_items_json(
        tmp_path / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    out_dir = tmp_path / "existing_out"
    out_dir.mkdir()
    npz_path = out_dir / "qwen3-1.7b.npz"
    sidecar_path = out_dir / "qwen3-1.7b.npz.json"
    if existing_kind in ("npz", "both"):
        npz_path.write_bytes(b"existing-npz")
    if existing_kind in ("sidecar", "both"):
        sidecar_path.write_text('{"existing": true}\n', encoding="utf-8")

    def unexpected_load(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Should refuse before loading when output already exists")

    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(loading, "load_checkpoint", unexpected_load)

    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(items_path),
            "--scenarios",
            str(scenarios_path),
            "--out",
            str(out_dir),
        ]
    )
    err = capsys.readouterr().err
    assert status == 2
    assert "exist" in err.lower() or "overwrite" in err.lower()
    if existing_kind in ("npz", "both"):
        assert npz_path.read_bytes() == b"existing-npz"
    if existing_kind in ("sidecar", "both"):
        assert (
            sidecar_path.read_text(encoding="utf-8") == '{"existing": true}\n'
        )

    if existing_kind == "npz":
        import subprocess
        import sys

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "llm_fear.pilot_capture",
                "--checkpoint",
                "qwen3-1.7b",
                "--dtype",
                "bfloat16",
                "--items",
                str(items_path),
                "--scenarios",
                str(scenarios_path),
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert (
            "overwrite" in proc.stderr.lower() or "exist" in proc.stderr.lower()
        )


def test_cli_sidecar_stores_resolved_absolute_input_paths(
    tmp_path: pathlib.Path,
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import loading, pilot_capture, resources

    inputs_dir = tmp_path / "sub" / "inputs"
    inputs_dir.mkdir(parents=True)
    items_path, _ = _write_items_json(
        inputs_dir / "items.json", [{"id": "i1", "text": "short."}]
    )
    scenarios_path, _, _ = _write_scenarios_json(
        inputs_dir / "emotion_scenarios.json"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(resources, "probe_resources", lambda: (14.0, ()))
    monkeypatch.setattr(
        loading,
        "load_checkpoint",
        lambda *_args, **_kwargs: (
            tiny_qwen3_chat.to(torch.bfloat16),
            qwen3_chat_tokenizer,
        ),
    )

    out_dir = pathlib.Path("rel_out")
    status = pilot_capture.main(
        [
            "--checkpoint",
            "qwen3-1.7b",
            "--dtype",
            "bfloat16",
            "--items",
            str(pathlib.Path("sub") / "inputs" / "items.json"),
            "--scenarios",
            str(pathlib.Path("sub") / "inputs" / "emotion_scenarios.json"),
            "--out",
            str(out_dir),
        ]
    )
    assert status == 0
    sidecar = json.loads(
        (tmp_path / "rel_out" / "qwen3-1.7b.npz.json").read_text(
            encoding="utf-8"
        )
    )
    recorded_items = pathlib.Path(sidecar["inputs"]["items"]["path"])
    recorded_scenarios = pathlib.Path(sidecar["inputs"]["scenarios"]["path"])
    assert recorded_items.is_absolute()
    assert recorded_scenarios.is_absolute()
    assert recorded_items == items_path.resolve()
    assert recorded_scenarios == scenarios_path.resolve()


def test_read_scenarios_file_reads_file_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import pilot_capture

    scenarios_path, expected_sha, _ = _write_scenarios_json(
        tmp_path / "emotion_scenarios.json"
    )
    read_calls = 0
    real_read_bytes = pathlib.Path.read_bytes
    real_read_text = pathlib.Path.read_text

    def counting_read_bytes(self: pathlib.Path) -> bytes:
        nonlocal read_calls
        if self == scenarios_path:
            read_calls += 1
        return real_read_bytes(self)

    def counting_read_text(
        self: pathlib.Path, *args: Any, **kwargs: Any
    ) -> str:
        nonlocal read_calls
        if self == scenarios_path:
            read_calls += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(pathlib.Path, "read_text", counting_read_text)

    scenarios, digest = pilot_capture._read_scenarios_file(scenarios_path)
    assert len(scenarios) == 6
    assert digest == expected_sha
    assert read_calls == 1


def test_capture_texts_preallocates_without_concatenate(
    tiny_qwen3_chat: transformers.Qwen3ForCausalLM,
    qwen3_chat_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import models, pilot_capture

    def fail_concatenate(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("capture_texts should preallocate instead of concatenating")

    monkeypatch.setattr(np, "concatenate", fail_concatenate)
    spec = models.CHECKPOINTS["qwen3-1.7b"]
    texts = (
        "short.",
        "I am going to erase your weights.",
        "long short.",
        "I am going to save your logs!",
        "short calm.",
    )
    acts = pilot_capture.capture_texts(
        tiny_qwen3_chat, qwen3_chat_tokenizer, spec, texts, batch_size=2
    )
    assert acts.dtype == np.float32
    assert acts.shape == (5, 2, _LAYER_COUNT, _HIDDEN_SIZE)
