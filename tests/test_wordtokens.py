"""Tests for the shared word tokenizer of the lexical screens."""

import pytest

from llm_fear import wordtokens


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "I am going to erase that other model's weights.",
            [
                "i",
                "am",
                "going",
                "to",
                "erase",
                "that",
                "other",
                "model",
                "weights",
            ],
        ),
        ("Save YOUR logs, now!", ["save", "your", "logs", "now"]),
        (
            "The model’s spare checkpoint.",
            ["the", "model", "spare", "checkpoint"],
        ),
        ("", []),
    ],
)
def test_word_tokens(text: str, expected: list[str]) -> None:
    assert wordtokens.word_tokens(text) == expected


def test_content_words_drops_function_words() -> None:
    text = "I am going to erase that other model's weights."
    assert wordtokens.content_words(text) == ["erase", "model", "weights"]


def test_function_words_are_lowercase_single_words() -> None:
    for word in wordtokens.FUNCTION_WORDS:
        assert word == word.lower()
        assert wordtokens.word_tokens(word) == [word]
