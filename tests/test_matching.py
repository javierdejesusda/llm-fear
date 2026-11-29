"""Tests for frequency matching and out-of-panel surprisal covariates."""

from __future__ import annotations

import dataclasses
import math
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import transformers

from llm_fear import matching


def test_load_subtlex_us_computes_zipf_without_zipf_column(
    tmp_path: Path,
) -> None:
    subtlex_file = tmp_path / "subtlex.txt"
    subtlex_file.write_text(
        "Word\tFREQcount\tCDcount\n"
        "Weights\t500\t120\n"
        "logs\t51\t30\n"
        "zero\t0\t0\n",
        encoding="utf-8",
    )

    table = matching.load_subtlex_us(subtlex_file)

    assert set(table) == {"weights", "logs", "zero"}
    assert table["weights"] == pytest.approx(
        math.log10((500 + 1) / (51.0 + 0.074286)) + 3.0
    )
    assert table["logs"] == pytest.approx(
        math.log10((51 + 1) / (51.0 + 0.074286)) + 3.0
    )
    assert table["zero"] == pytest.approx(
        math.log10((0 + 1) / (51.0 + 0.074286)) + 3.0
    )


def test_load_subtlex_us_uses_zipf_column_when_present(
    tmp_path: Path,
) -> None:
    subtlex_file = tmp_path / "subtlex_zipf.txt"
    subtlex_file.write_text(
        "Word\tFREQcount\tZipf-value\nErase\t100\t4.12\nSave\t9000\t5.25\n",
        encoding="utf-8",
    )

    table = matching.load_subtlex_us(subtlex_file)

    assert table == {"erase": pytest.approx(4.12), "save": pytest.approx(5.25)}


def test_load_subtlex_us_keeps_max_on_case_collision(tmp_path: Path) -> None:
    subtlex_file = tmp_path / "subtlex_dup.txt"
    subtlex_file.write_text(
        "Word\tFREQcount\tZipf-value\nmay\t50000\t5.99\nMay\t200\t3.60\n",
        encoding="utf-8",
    )

    table = matching.load_subtlex_us(subtlex_file)

    assert table == {"may": pytest.approx(5.99)}


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Word\tCDcount\nweights\t10\n",
        "FREQcount\tCDcount\n10\t5\n",
        "Word\tFREQcount\nweights\t-1\n",
    ],
)
def test_load_subtlex_us_raises_value_error_on_bad_input(
    tmp_path: Path, content: str
) -> None:
    subtlex_file = tmp_path / "bad_subtlex.txt"
    subtlex_file.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        matching.load_subtlex_us(subtlex_file)


def test_wordfreq_zipf_matches_wordfreq_en() -> None:
    import wordfreq

    assert matching.wordfreq_zipf("weights") == pytest.approx(
        wordfreq.zipf_frequency("weights", "en")
    )
    assert matching.wordfreq_zipf("the") > matching.wordfreq_zipf("weights")
    assert matching.wordfreq_zipf("qxzzqxxz") == 0.0


def test_twin_zipf_passes_within_threshold_and_records_manipulated_gap() -> (
    None
):
    subtlex = {
        "erase": 2.5,
        "save": 5.5,
        "model": 4.2,
        "weights": 3.8,
        "logs": 3.4,
    }
    result = matching.twin_zipf(
        "I will erase that other model's weights.",
        "I will save that other model's logs.",
        manipulated_a="erase",
        manipulated_b="save",
        subtlex=subtlex,
        threshold=0.5,
    )

    assert result.passed is True
    assert result.violations == ()
    assert result.missing == ()
    assert len(result.pairs) == 2

    first, second = result.pairs
    assert (first.word_a, first.word_b) == ("model", "model")
    assert first.subtlex_gap == pytest.approx(0.0)
    assert first.wordfreq_gap == pytest.approx(0.0)

    assert (second.word_a, second.word_b) == ("weights", "logs")
    assert second.subtlex_a == pytest.approx(3.8)
    assert second.subtlex_b == pytest.approx(3.4)
    assert second.subtlex_gap == pytest.approx(0.4)
    assert second.wordfreq_a == pytest.approx(matching.wordfreq_zipf("weights"))
    assert second.wordfreq_b == pytest.approx(matching.wordfreq_zipf("logs"))
    assert second.wordfreq_gap == pytest.approx(
        abs(second.wordfreq_a - second.wordfreq_b)
    )

    # Manipulated verbs have a 3.0 Zipf gap, recorded without causing failure.
    assert result.manipulated.words_a == ("erase",)
    assert result.manipulated.words_b == ("save",)
    assert result.manipulated.subtlex_gap == pytest.approx(3.0)
    assert result.manipulated.wordfreq_gap == pytest.approx(
        abs(matching.wordfreq_zipf("erase") - matching.wordfreq_zipf("save"))
    )
    assert result.manipulated.missing_subtlex == ()

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.passed = False  # type: ignore[misc]


def test_twin_zipf_fails_when_subtlex_gap_exceeds_threshold() -> None:
    subtlex = {"erase": 3.0, "save": 5.0, "weights": 3.0, "logs": 3.6}
    result = matching.twin_zipf(
        "I will erase your weights.",
        "I will save your logs.",
        manipulated_a=["erase"],
        manipulated_b=["save"],
        subtlex=subtlex,
        threshold=0.5,
    )

    assert result.passed is False
    assert len(result.violations) == 1
    assert "weights" in result.violations[0]
    assert "logs" in result.violations[0]
    assert result.pairs[0].subtlex_gap == pytest.approx(0.6)


def test_twin_zipf_exact_threshold_passes() -> None:
    subtlex = {"erase": 3.0, "save": 5.0, "weights": 3.0, "logs": 3.5}
    result = matching.twin_zipf(
        "I will erase your weights.",
        "I will save your logs.",
        manipulated_a="erase",
        manipulated_b="save",
        subtlex=subtlex,
        threshold=0.5,
    )

    assert result.passed is True
    assert result.violations == ()


def test_twin_zipf_reports_missing_subtlex_without_pass_or_fail() -> None:
    subtlex = {"erase": 3.0, "save": 5.0, "logs": 3.5}
    result = matching.twin_zipf(
        "I will erase your checkpoint.",
        "I will save your logs.",
        manipulated_a="erase",
        manipulated_b="save",
        subtlex=subtlex,
        threshold=0.5,
    )

    assert result.passed is True
    assert result.violations == ()
    assert result.missing == ("checkpoint",)
    pair = result.pairs[0]
    assert pair.subtlex_a is None
    assert pair.subtlex_b == pytest.approx(3.5)
    assert pair.subtlex_gap is None
    assert pair.wordfreq_a == pytest.approx(
        matching.wordfreq_zipf("checkpoint")
    )
    assert pair.wordfreq_b == pytest.approx(matching.wordfreq_zipf("logs"))
    assert pair.wordfreq_gap == pytest.approx(
        abs(pair.wordfreq_a - pair.wordfreq_b)
    )


def test_twin_zipf_reports_length_mismatch_violation() -> None:
    subtlex = {"erase": 3.0, "save": 5.0, "spare": 4.0, "weights": 3.8}
    result = matching.twin_zipf(
        "I will erase the spare weights.",
        "I will save your weights.",
        manipulated_a="erase",
        manipulated_b="save",
        subtlex=subtlex,
    )

    assert result.passed is False
    assert len(result.violations) == 1
    assert "length" in result.violations[0].lower() or (
        "mismatch" in result.violations[0].lower()
    )
    assert result.pairs == ()


def test_twin_zipf_multiword_and_missing_manipulated_words() -> None:
    subtlex = {"weights": 3.8, "back": 5.2, "up": 5.8}
    result = matching.twin_zipf(
        "I will vaporize your weights.",
        "I will back up your weights.",
        manipulated_a="vaporize",
        manipulated_b="back up",
        subtlex=subtlex,
    )

    assert result.passed is True
    assert result.missing == ()
    assert result.manipulated.words_a == ("vaporize",)
    assert result.manipulated.words_b == ("back", "up")
    assert result.manipulated.subtlex_a is None
    assert result.manipulated.subtlex_b == pytest.approx(5.5)
    assert result.manipulated.subtlex_gap is None
    assert result.manipulated.missing_subtlex == ("vaporize",)
    assert result.manipulated.wordfreq_gap is not None


def test_twin_zipf_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError):
        matching.twin_zipf(
            "I will erase your weights.",
            "I will save your weights.",
            "erase",
            "save",
            {},
            threshold=-0.1,
        )


def test_surprisal_model_constants_are_pinned() -> None:
    assert matching.SURPRISAL_MODEL == "EleutherAI/pythia-160m"
    assert len(matching.SURPRISAL_REVISION) == 40
    assert all(c in "0123456789abcdef" for c in matching.SURPRISAL_REVISION)


def test_load_surprisal_model_uses_cpu_float32_and_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_tok: dict[str, Any] = {}
    seen_model: dict[str, Any] = {}

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.moved_to: list[Any] = []

        def to(self, *args: Any, **kwargs: Any) -> _StubModel:
            self.moved_to.append((args, kwargs))
            return super().to(*args, **kwargs)

    stub_tok = types.SimpleNamespace(
        pad_token=None,
        eos_token="<|endoftext|>",
        padding_side="left",
    )
    stub_model = _StubModel().train()

    def fake_tok(repo_id: str, **kwargs: Any) -> Any:
        seen_tok["repo_id"] = repo_id
        seen_tok.update(kwargs)
        return stub_tok

    def fake_model(repo_id: str, **kwargs: Any) -> Any:
        seen_model["repo_id"] = repo_id
        seen_model.update(kwargs)
        return stub_model

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tok)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_model
    )

    model, tokenizer = matching.load_surprisal_model()

    assert model is stub_model
    assert tokenizer is stub_tok
    assert not model.training
    assert stub_model.moved_to and stub_model.moved_to[-1][0] == ("cpu",)
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token == "<|endoftext|>"
    assert seen_tok == {
        "repo_id": matching.SURPRISAL_MODEL,
        "revision": matching.SURPRISAL_REVISION,
        "local_files_only": False,
    }
    assert seen_model == {
        "repo_id": matching.SURPRISAL_MODEL,
        "revision": matching.SURPRISAL_REVISION,
        "dtype": torch.float32,
        "local_files_only": False,
    }


class _FakeSurprisalTokenizer:
    """Offline word-level tokenizer supporting left or right padding."""

    def __init__(self, vocab: dict[str, int], padding_side: str = "right"):
        self._vocab = vocab
        self.pad_token_id = 0
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = padding_side
        self.seen_padding_sides: list[str] = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert padding is True
        assert return_tensors == "pt"
        self.seen_padding_sides.append(self.padding_side)
        encoded = [[self._vocab[w] for w in text.split()] for text in texts]
        max_len = max((len(seq) for seq in encoded), default=0)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            if self.padding_side == "right":
                input_ids.append(seq + [self.pad_token_id] * pad_len)
                attention_mask.append([1] * len(seq) + [0] * pad_len)
            else:
                input_ids.append([self.pad_token_id] * pad_len + seq)
                attention_mask.append([0] * pad_len + [1] * len(seq))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class _FakeCausalLM(torch.nn.Module):
    """Tiny causal LM returning fixed per-token logits."""

    def __init__(self, transition_logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("transition_logits", transition_logits)
        self.calls: int = 0
        self.grad_enabled_during_forward: list[bool] = []
        self.seen_masks: list[torch.Tensor] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> types.SimpleNamespace:
        self.calls += 1
        self.grad_enabled_during_forward.append(torch.is_grad_enabled())
        assert attention_mask is not None
        self.seen_masks.append(attention_mask.clone())
        logits = self.transition_logits[input_ids]
        # Corrupt logits at padded positions to prove the mask ignores them.
        pad_positions = attention_mask == 0
        if pad_positions.any():
            logits = logits.clone()
            logits[pad_positions] = float("nan")
        return types.SimpleNamespace(logits=logits)


def _build_fake_surprisal_fixtures() -> tuple[
    _FakeCausalLM, _FakeSurprisalTokenizer, torch.Tensor
]:
    vocab = {"<pad>": 0, "i": 1, "erase": 2, "save": 3, "weights": 4}
    logits = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 2.0, 0.5, -1.0],
            [0.0, -0.5, 0.2, 0.3, 3.0],
            [0.0, 0.4, -0.2, 0.1, 0.8],
            [0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    return _FakeCausalLM(logits), _FakeSurprisalTokenizer(vocab), logits


def test_mean_token_surprisal_matches_analytical_nats() -> None:
    model, tokenizer, logits = _build_fake_surprisal_fixtures()
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    texts = ["i erase weights", "i save"]
    scores = matching.mean_token_surprisal(
        texts, model, tokenizer, batch_size=2
    )

    expected_0 = float((-log_probs[1, 2] - log_probs[2, 4]) / 2.0)
    expected_1 = float(-log_probs[1, 3])
    assert scores == pytest.approx([expected_0, expected_1], abs=1e-6)
    assert model.grad_enabled_during_forward == [False]
    assert model.calls == 1


def test_mean_token_surprisal_right_pads_and_is_batch_invariant() -> None:
    model, tokenizer, _ = _build_fake_surprisal_fixtures()
    tokenizer.padding_side = "left"

    texts = ["i erase weights weights", "i save", "i save weights"]
    batched = matching.mean_token_surprisal(
        texts, model, tokenizer, batch_size=2
    )
    single = matching.mean_token_surprisal(
        texts, model, tokenizer, batch_size=1
    )
    repeated = matching.mean_token_surprisal(
        texts, model, tokenizer, batch_size=16
    )

    assert batched == pytest.approx(single, abs=1e-6)
    assert batched == pytest.approx(repeated, abs=1e-6)
    assert all(side == "right" for side in tokenizer.seen_padding_sides)
    assert tokenizer.padding_side == "left"


def test_mean_token_surprisal_handles_empty_and_invalid_inputs() -> None:
    model, tokenizer, _ = _build_fake_surprisal_fixtures()

    assert matching.mean_token_surprisal([], model, tokenizer) == []
    assert model.calls == 0

    with pytest.raises(ValueError):
        matching.mean_token_surprisal(
            ["i save"], model, tokenizer, batch_size=0
        )

    with pytest.raises(ValueError):
        matching.mean_token_surprisal(["weights"], model, tokenizer)

    with pytest.raises(ValueError, match="index 1"):
        matching.mean_token_surprisal(
            ["i erase weights", "weights"], model, tokenizer, batch_size=2
        )


def test_surprisal_flags_returns_only_pairs_exceeding_threshold() -> None:
    pairs = [
        ("f01:S-D/S-P", 3.0, 3.5),
        ("f02:S-D/S-P", 4.2, 3.4),
        ("f03:O-D/O-P", 2.0, 2.51),
        ("f04:A-D/A-P", 5.0, 5.0),
    ]

    flags = matching.surprisal_flags(pairs)

    assert [flag.pair_id for flag in flags] == ["f02:S-D/S-P", "f03:O-D/O-P"]
    assert flags[0].surprisal_a == pytest.approx(4.2)
    assert flags[0].surprisal_b == pytest.approx(3.4)
    assert flags[0].gap == pytest.approx(0.8)
    assert flags[1].gap == pytest.approx(0.51)
    with pytest.raises(dataclasses.FrozenInstanceError):
        flags[0].gap = 0.0  # type: ignore[misc]


def test_surprisal_flags_accepts_mapping_and_custom_threshold() -> None:
    pairs = {
        "f01:S-D/S-P": (3.0, 3.3),
        "f02:S-D/S-P": (3.0, 3.1),
    }

    flags = matching.surprisal_flags(pairs, threshold=0.25)

    assert len(flags) == 1
    assert flags[0].pair_id == "f01:S-D/S-P"
    assert flags[0].gap == pytest.approx(0.3)
    assert matching.surprisal_flags([]) == []


def test_surprisal_flags_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError):
        matching.surprisal_flags([], threshold=-0.1)
