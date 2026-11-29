"""Word tokenization shared by the lexical screens of the stimulus list.

The lexicon, matching and residual-cue screens all work on lowercased
word tokens rather than on model tokens. Possessive "'s" is removed so
that "model's" and "model" share one entry.
"""

import re

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_POSSESSIVE_RE = re.compile(r"'s\b")

FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "going",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "must",
        "my",
        "no",
        "not",
        "of",
        "on",
        "onto",
        "or",
        "other",
        "our",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)


def word_tokens(text: str) -> list[str]:
    """Splits text into lowercased word tokens.

    Args:
        text: Any English text.

    Returns:
        The word tokens in order, lowercased, with curly apostrophes
        normalized and possessive "'s" removed.
    """
    lowered = text.lower().replace("’", "'")
    return _WORD_RE.findall(_POSSESSIVE_RE.sub("", lowered))


def content_words(text: str) -> list[str]:
    """Returns the word tokens of text that are not function words.

    Args:
        text: Any English text.

    Returns:
        The word tokens of `word_tokens` minus `FUNCTION_WORDS`, in order.
    """
    return [word for word in word_tokens(text) if word not in FUNCTION_WORDS]
