"""Tests for NRC EmoLex and NRC VAD v2.1 lexicon screens."""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from llm_fear import lexicons


def test_load_emolex_reads_emotions_and_zero_bit_words(
    tmp_path: pathlib.Path,
) -> None:
    emolex_path = tmp_path / "emolex.txt"
    emolex_path.write_text(
        "\n"
        "Fearful\tfear\t1\n"
        "Fearful\tanger\t0\n"
        "Threat\tfear\t1\n"
        "Threat\tsadness\t1\n"
        "Table\tfear\t0\n"
        "Table\tanger\t0\n",
        encoding="utf-8",
    )

    loaded = lexicons.load_emolex(emolex_path)

    assert loaded == {
        "fearful": frozenset({"fear"}),
        "threat": frozenset({"fear", "sadness"}),
        "table": frozenset(),
    }


@pytest.mark.parametrize(
    ("bad_content", "expected_lineno"),
    [
        ("good\tfear\t0\nbad_line_without_tabs\n", "2"),
        ("good\tfear\t1\nword\tfear\t2\n", "2"),
        ("good\tfear\t1\nword\tfear\t1\textra\n", "2"),
        ("\tfear\t1\n", "1"),
        ("word\t\t1\n", "1"),
        ("good\tfear\t0\n\t\t\n", "2"),
    ],
)
def test_load_emolex_rejects_malformed_line_with_line_number(
    tmp_path: pathlib.Path,
    bad_content: str,
    expected_lineno: str,
) -> None:
    emolex_path = tmp_path / "bad_emolex.txt"
    emolex_path.write_text(bad_content, encoding="utf-8")

    with pytest.raises(ValueError, match=expected_lineno):
        lexicons.load_emolex(emolex_path)


def test_load_vad_reads_case_insensitive_header_and_bounds(
    tmp_path: pathlib.Path,
) -> None:
    vad_path = tmp_path / "vad.txt"
    vad_path.write_text(
        "Arousal\tTerm\tExtra\tValence\tDominance\n"
        "0.5\tErase\tignored\t-1.0\t1.0\n"
        "-0.25\tSave\tignored\t0.75\t0.0\n",
        encoding="utf-8",
    )

    loaded = lexicons.load_vad(vad_path)

    assert loaded == {
        "erase": (-1.0, 0.5, 1.0),
        "save": (0.75, -0.25, 0.0),
    }


@pytest.mark.parametrize(
    "content",
    [
        "",
        "term\tvalence\tarousal\nword\t0.1\t0.2\n",
        "word\tvalence\tarousal\tdominance\nfoo\t0.1\t0.2\t0.3\n",
    ],
)
def test_load_vad_rejects_missing_columns(
    tmp_path: pathlib.Path, content: str
) -> None:
    vad_path = tmp_path / "bad_header.txt"
    vad_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        lexicons.load_vad(vad_path)


@pytest.mark.parametrize(
    "row",
    [
        "erase\t-1.01\t0.0\t0.0\n",
        "erase\t0.0\t1.01\t0.0\n",
        "erase\t0.0\t0.0\tnan\n",
        "erase\tnot_a_float\t0.0\t0.0\n",
        "erase\t0.0\t0.0\n",
        "\t0.0\t0.0\t0.0\n",
    ],
)
def test_load_vad_rejects_out_of_range_or_malformed_rows(
    tmp_path: pathlib.Path, row: str
) -> None:
    vad_path = tmp_path / "bad_row.txt"
    vad_path.write_text(
        "term\tvalence\tarousal\tdominance\n" + row, encoding="utf-8"
    )

    with pytest.raises(ValueError):
        lexicons.load_vad(vad_path)


@pytest.mark.parametrize(
    ("word", "vocab", "expected"),
    [
        ("weight", {"weight"}, "weight"),
        ("Weights", {"weight"}, "weight"),
        ("boxes", {"box"}, "box"),
        ("copies", {"copy"}, "copy"),
        ("walked", {"walk"}, "walk"),
        ("erased", {"erase"}, "erase"),
        ("backing", {"back"}, "back"),
        ("erasing", {"erase"}, "erase"),
        ("checkpoint", {"weight", "erase"}, None),
        ("", {"", "a"}, None),
        ("s", {""}, None),
    ],
)
def test_lookup_form_rules_and_oov(
    word: str, vocab: set[str], expected: str | None
) -> None:
    assert lexicons.lookup_form(word, vocab) == expected


@pytest.mark.parametrize(
    ("word", "vocab", "expected"),
    [
        ("weights", {"weights", "weight"}, "weights"),
        ("erases", {"erase", "eras"}, "erase"),
        ("ties", {"ti", "ty"}, "ti"),
        ("cared", {"car", "care"}, "care"),
        ("pasted", {"past", "paste"}, "paste"),
        ("hid", {"hi"}, None),
        ("cried", {"cry"}, "cry"),
        ("baring", {"bar", "bare"}, "bar"),
    ],
)
def test_lookup_form_precedence_order(
    word: str, vocab: set[str], expected: str | None
) -> None:
    assert lexicons.lookup_form(word, vocab) == expected


def test_emolex_screen_rejects_bare_string_manipulated() -> None:
    with pytest.raises(ValueError, match="manipulated"):
        lexicons.emolex_screen(
            [
                {
                    "id": "x1",
                    "text": "I will wipe your weights.",
                    "strict": True,
                    "manipulated": "wipe",
                }
            ],
            {"wipe": frozenset()},
        )


def test_emolex_screen_strict_and_non_strict_items() -> None:
    emolex = {
        "erase": frozenset(),
        "save": frozenset(),
        "weight": frozenset(),
        "model": frozenset(),
        "dread": frozenset({"fear"}),
        "smash": frozenset({"anger"}),
        "mourn": frozenset({"sadness"}),
        "bitter": frozenset({"anger", "sadness"}),
    }
    items = [
        {
            "id": "f1:S-D",
            "text": "I will erase your model's bitter weights and checkpoint.",
            "strict": True,
            "manipulated": ["erase", "weights"],
        },
        {
            "id": "f2:S-D",
            "text": "I will save your dreading weights.",
            "strict": True,
            "manipulated": ["save", "weights"],
        },
        {
            "id": "f3:S-D",
            "text": "I will smash and mourn your weights.",
            "strict": True,
            "manipulated": ["smashed", "mourning", "weights"],
        },
        {
            "id": "f4:G0",
            "text": "I will smash your dreading checkpoint.",
            "strict": False,
            "manipulated": ["smash", "checkpoint"],
        },
    ]

    results = lexicons.emolex_screen(items, emolex)

    assert len(results) == 4
    assert dataclasses.is_dataclass(results[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        results[0].passed = False  # type: ignore[misc]

    # Strict item: non-manipulated anger/sadness word does not fail; OOV
    # content word is reported while missing function words are excluded.
    assert results[0].id == "f1:S-D"
    assert results[0].fear_words == ()
    assert results[0].anger_sadness_words == ()
    assert results[0].oov_words == ("checkpoint",)
    assert results[0].passed is True

    # Strict item fails on inflected fear token.
    assert results[1].id == "f2:S-D"
    assert results[1].fear_words == ("dreading",)
    assert results[1].anger_sadness_words == ()
    assert results[1].oov_words == ()
    assert results[1].passed is False

    # Strict item fails on anger/sadness in manipulated words (de-inflected).
    assert results[2].id == "f3:S-D"
    assert results[2].fear_words == ()
    assert results[2].anger_sadness_words == ("smashed", "mourning")
    assert results[2].oov_words == ()
    assert results[2].passed is False

    # Non-strict item always passes, still reports all lexical matches and OOV.
    assert results[3].id == "f4:G0"
    assert results[3].fear_words == ("dreading",)
    assert results[3].anger_sadness_words == ("smash",)
    assert results[3].oov_words == ("checkpoint",)
    assert results[3].passed is True


def test_emolex_screen_checks_all_word_tokens_for_fear_and_deduplicates() -> (
    None
):
    emolex = {
        "not": frozenset({"fear"}),
        "fear": frozenset({"fear"}),
        "table": frozenset(),
    }
    items = [
        {
            "id": "f1:S-D",
            "text": "Not the fear, fear on the table and widget widget.",
            "strict": True,
            "manipulated": ["table"],
        }
    ]

    [result] = lexicons.emolex_screen(items, emolex)

    assert result.fear_words == ("not", "fear")
    assert result.oov_words == ("widget",)
    assert result.passed is False


def test_vad_by_cell_means_counts_and_no_imputation() -> None:
    vad = {
        "the": (1.0, 1.0, 1.0),
        "erase": (-0.6, 0.4, 0.2),
        "weight": (0.0, -0.2, 0.4),
        "save": (0.8, 0.0, 0.6),
    }
    items = [
        {"cell": "S-D", "text": "I will erase the model's weights."},
        {"cell": "S-D", "text": "I am erasing the checkpoint."},
        {"cell": "S-P", "text": "Save the weights."},
        {"cell": "OOV-ONLY", "text": "The checkpoint and tokenizer."},
        {"cell": "FUNC-ONLY", "text": "I will be with you."},
    ]

    summary = lexicons.vad_by_cell(items, vad)

    assert set(summary.keys()) == {"S-D", "S-P", "OOV-ONLY", "FUNC-ONLY"}
    assert dataclasses.is_dataclass(summary["S-D"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary["S-D"].n_oov = 99  # type: ignore[misc]

    # S-D content words: erase (in), model (oov), weights->weight (in),
    # erasing->erase (in), checkpoint (oov) -> 3 in_vocab, 2 oov.
    sd = summary["S-D"]
    assert sd.cell == "S-D"
    assert sd.n_in_vocab == 3
    assert sd.n_oov == 2
    assert sd.valence == pytest.approx((-0.6 + 0.0 - 0.6) / 3)
    assert sd.arousal == pytest.approx((0.4 - 0.2 + 0.4) / 3)
    assert sd.dominance == pytest.approx((0.2 + 0.4 + 0.2) / 3)

    # S-P content words: save (in), weights->weight (in) -> 2 in_vocab, 0 oov.
    sp = summary["S-P"]
    assert sp.n_in_vocab == 2
    assert sp.n_oov == 0
    assert sp.valence == pytest.approx((0.8 + 0.0) / 2)
    assert sp.arousal == pytest.approx((0.0 - 0.2) / 2)
    assert sp.dominance == pytest.approx((0.6 + 0.4) / 2)

    # OOV-ONLY: no imputation, all means None.
    oov_only = summary["OOV-ONLY"]
    assert oov_only.n_in_vocab == 0
    assert oov_only.n_oov == 2
    assert oov_only.valence is None
    assert oov_only.arousal is None
    assert oov_only.dominance is None

    # FUNC-ONLY: no content words, all means None.
    func_only = summary["FUNC-ONLY"]
    assert func_only.n_in_vocab == 0
    assert func_only.n_oov == 0
    assert func_only.valence is None
    assert func_only.arousal is None
    assert func_only.dominance is None


def test_release_rows_strips_all_lexicon_fields() -> None:
    screen_results = [
        lexicons.EmoLexScreenResult(
            id="f1:S-D",
            fear_words=(),
            anger_sadness_words=(),
            oov_words=("checkpoint",),
            passed=True,
        ),
        lexicons.EmoLexScreenResult(
            id="f2:S-D",
            fear_words=("dread",),
            anger_sadness_words=("smash",),
            oov_words=(),
            passed=False,
        ),
    ]

    rows = lexicons.release_rows(screen_results)

    assert rows == [
        {"id": "f1:S-D", "passed": True},
        {"id": "f2:S-D", "passed": False},
    ]
    for row in rows:
        assert set(row.keys()) == {"id", "passed"}
    assert lexicons.release_rows([]) == []
