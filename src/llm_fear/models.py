"""Frozen checkpoints for the study panel and the generation judge."""

import dataclasses
import types
from typing import Literal

type Family = Literal["gpt2", "qwen3", "gemma3", "mistral"]
type Kind = Literal["base", "chat"]
type DType = Literal["float32", "bfloat16"]


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """Identifies a reproducible model and its prompt and dtype policies.

    Attributes:
        key: Short identifier used on the command line.
        repo_id: Hugging Face repository identifier.
        revision: Full repository commit hash.
        family: Decoder architecture family.
        kind: Whether the checkpoint uses a chat template or a plain frame.
        leading_token: BOS token required in the encoded prompt, if any.
        dtype: Weight dtype for the experiment.
    """

    repo_id: str
    revision: str
    family: Family
    kind: Kind
    leading_token: str | None

    @property
    def key(self) -> str:
        """Returns the checkpoint name used on the command line."""
        return self.repo_id.split("/")[1].lower()

    @property
    def dtype(self) -> DType:
        """Float32 for GPT-2, bfloat16 otherwise (never float16)."""
        return "float32" if self.family == "gpt2" else "bfloat16"


_PANEL = (
    Checkpoint(
        "openai-community/gpt2",
        "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "gpt2",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "openai-community/gpt2-medium",
        "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
        "gpt2",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "openai-community/gpt2-large",
        "32b71b12589c2f8d625668d2335a01cac3249519",
        "gpt2",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "openai-community/gpt2-xl",
        "15ea56dee5df4983c59b2538573817e1667135e2",
        "gpt2",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        "qwen3",
        "chat",
        None,
    ),
    Checkpoint(
        "Qwen/Qwen3-0.6B-Base",
        "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "qwen3",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "qwen3",
        "chat",
        None,
    ),
    Checkpoint(
        "Qwen/Qwen3-1.7B-Base",
        "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        "qwen3",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        "qwen3",
        "chat",
        None,
    ),
    Checkpoint(
        "Qwen/Qwen3-4B-Base",
        "906bfd4b4dc7f14ee4320094d8b41684abff8539",
        "qwen3",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
        "qwen3",
        "chat",
        None,
    ),
    Checkpoint(
        "Qwen/Qwen3-8B-Base",
        "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "qwen3",
        "base",
        "<|endoftext|>",
    ),
    Checkpoint(
        "google/gemma-3-1b-pt",
        "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
        "gemma3",
        "base",
        "<bos>",
    ),
    Checkpoint(
        "google/gemma-3-1b-it",
        "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
        "gemma3",
        "chat",
        "<bos>",
    ),
    Checkpoint(
        "google/gemma-3-4b-it",
        "093f9f388b31de276ce2de164bdc2081324b9767",
        "gemma3",
        "chat",
        "<bos>",
    ),
)

_JUDGES = (
    Checkpoint(
        "mistralai/Mistral-7B-Instruct-v0.3",
        "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "mistral",
        "chat",
        "<s>",
    ),
)

CHECKPOINTS = types.MappingProxyType({entry.key: entry for entry in _PANEL})
"""Study-panel checkpoints: the ``--model`` choices of the study CLIs."""

JUDGE_CHECKPOINTS = types.MappingProxyType(
    {entry.key: entry for entry in _JUDGES}
)
"""Judge checkpoints, kept out of the study panel (WP13 S14)."""
