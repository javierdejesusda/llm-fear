"""WP15 Pillar B runner: B1, B2, B3a, B3b, and B4 mechanistic dissociations.

Consumes Pillar A outputs (``summary.json`` and ``directions.npz``) and frozen
Pillar B stimuli (from ``wp15_stimuli``), runs each stage with atomic writes
and stage-level resume, and writes consolidated outputs under
``data/wp15/<model>/``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import pathlib
import time
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    e1_data,
    interventions,
    loading,
    main_pass,
    models,
    stimuli,
    wp13_readers,
    wp13_readout,
    wp15_stimuli,
)

if TYPE_CHECKING:
    import torch
    import transformers

_RANDOM_GEN_KEY = "random_gen_directions"


@dataclasses.dataclass(frozen=True)
class PillarAArtifacts:
    """Pillar A directions, band, ``k_max``, and KL-matched random spec.

    Attributes:
        a_dir: Source Pillar A directory.
        primary_layer: 1-based frozen fear reader layer.
        band: 1-based steering band layers.
        fear_directions: Unit fear directions per layer, ``(L, H)``.
        fear_val_means: Validation means per layer, ``(L,)``.
        fear_val_sds: Validation SDs per layer, ``(L,)``.
        anger_directions: Unit anger directions per layer, ``(L, H)``.
        sadness_directions: Unit sadness directions per layer, ``(L, H)``.
        k_max: Mapping with ``positive`` and ``negative`` float or ``None``.
        kl_matched_pos: First KL-matched random condition with ``sign == +1``,
            including ``condition_name``, ``random_index``, ``sign``,
            ``scale_per_layer``, ``achieved_kl``, ``target_kl``, and
            ``directions`` ``(L, H)``; or ``None`` if absent.
        summary_sha256: SHA-256 of ``summary.json``.
        directions_sha256: SHA-256 of ``directions.npz``.
    """

    a_dir: pathlib.Path
    primary_layer: int
    band: tuple[int, ...]
    fear_directions: np.ndarray
    fear_val_means: np.ndarray
    fear_val_sds: np.ndarray
    anger_directions: np.ndarray
    sadness_directions: np.ndarray
    k_max: dict[str, float | None]
    kl_matched_pos: dict[str, Any] | None
    summary_sha256: str
    directions_sha256: str


@dataclasses.dataclass(frozen=True)
class B3aInjection:
    """One B3a steering condition.

    Attributes:
        name: Condition name (``baseline``, ``fear``, ``anger``, ``sadness``,
            or ``kl_random``).
        kind: ``"baseline"`` or ``"steer"``.
        directions: Per-layer unit directions ``(L, H)``, or ``None``.
        layers: 1-based intervened layers.
        scales: Per-layer steering scales.
        injected_option: Option word targeted by this injection, or ``None``.
        meta: Extra metadata saved into the summary.
    """

    name: str
    kind: str
    directions: np.ndarray | None = None
    layers: tuple[int, ...] = ()
    scales: dict[int, float] = dataclasses.field(default_factory=dict)
    injected_option: str | None = None
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


def _emotion_direction(loaded: abc.Mapping[str, Any], name: str) -> np.ndarray:
    direct_key = f"{name}_directions"
    if direct_key in loaded:
        return np.asarray(loaded[direct_key], dtype=np.float64)
    if "emotion_names" in loaded and "emotion_directions" in loaded:
        names = [str(x) for x in loaded["emotion_names"]]
        if name in names:
            idx = names.index(name)
            return np.asarray(loaded["emotion_directions"][idx], np.float64)
    if "emotion_directions" in loaded and name in e1_data.EMOTIONS:
        idx = e1_data.EMOTIONS.index(name)
        return np.asarray(loaded["emotion_directions"][idx], np.float64)
    raise ValueError(
        f"directions.npz is missing {name!r} directions "
        f"(available keys: {sorted(loaded)})."
    )


def _random_direction_for_index(
    loaded: abc.Mapping[str, Any],
    random_index: int,
    num_layers: int,
    hidden: int,
) -> np.ndarray:
    if _RANDOM_GEN_KEY not in loaded:
        raise ValueError(
            f"directions.npz is missing {_RANDOM_GEN_KEY!r} "
            f"(available keys: {sorted(loaded)})."
        )
    arr = np.asarray(loaded[_RANDOM_GEN_KEY], dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (num_layers, hidden):
        raise ValueError(
            f"{_RANDOM_GEN_KEY} has unsupported shape {arr.shape}, "
            f"expected (n, {num_layers}, {hidden})."
        )
    if not 0 <= random_index < arr.shape[0]:
        raise ValueError(
            f"random_index {random_index} out of range for {_RANDOM_GEN_KEY} "
            f"with shape {arr.shape}."
        )
    return arr[random_index]


def _parse_k_max(summary: abc.Mapping[str, Any]) -> dict[str, float | None]:
    raw = summary.get("k_max")
    if not isinstance(raw, abc.Mapping):
        raise ValueError("Pillar A summary.json is missing key 'k_max'.")
    parsed: dict[str, float | None] = {}
    for sign in ("positive", "negative"):
        if sign not in raw:
            raise ValueError(f"Pillar A k_max is missing key {sign!r}.")
        val = raw[sign]
        parsed[sign] = None if val is None else float(val)
    return parsed


def _parse_band(
    summary: abc.Mapping[str, Any], num_layers: int
) -> tuple[int, ...]:
    cfg = summary.get("config")
    raw_band = (
        cfg.get("band")
        if isinstance(cfg, abc.Mapping) and "band" in cfg
        else summary.get("band", wp13_readers.DEFAULT_BAND)
    )
    band = tuple(int(layer) for layer in raw_band)
    if not band or any(not 1 <= layer <= num_layers for layer in band):
        raise ValueError(f"Band {band} outside 1..{num_layers}.")
    return band


def load_pillar_a_artifacts(a_dir: pathlib.Path) -> PillarAArtifacts:
    """Loads Pillar A ``summary.json`` and ``directions.npz``.

    Selects the first entry in ``summary.json["kl_matched"]`` with
    ``sign == +1`` for the B3a KL-matched random control.

    Args:
        a_dir: Directory holding Pillar A ``summary.json`` and
            ``directions.npz``.

    Returns:
        Validated ``PillarAArtifacts``.

    Raises:
        FileNotFoundError: If ``summary.json`` or ``directions.npz`` is absent.
        ValueError: If required keys, shapes, or band lengths do not match the
            Pillar A contract.
    """
    summary_path = a_dir / "summary.json"
    directions_path = a_dir / "directions.npz"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing Pillar A summary: {summary_path}")
    if not directions_path.is_file():
        raise FileNotFoundError(
            f"Missing Pillar A directions: {directions_path}"
        )

    summary_sha = main_pass._sha256_file(summary_path)
    directions_sha = main_pass._sha256_file(directions_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    loaded = wp13_readers.load_directions(directions_path)

    primary_layer = int(loaded["primary_layer"])
    fear = _emotion_direction(loaded, "fear")
    anger = _emotion_direction(loaded, "anger")
    sadness = _emotion_direction(loaded, "sadness")
    means = np.asarray(loaded["fear_val_means"], dtype=np.float64)
    sds = np.asarray(loaded["fear_val_sds"], dtype=np.float64)

    num_layers, hidden = fear.shape
    if not 1 <= primary_layer <= num_layers:
        raise ValueError(
            f"primary_layer {primary_layer} outside 1..{num_layers}."
        )
    if means.shape != (num_layers,) or sds.shape != (num_layers,):
        raise ValueError(
            f"fear_val_means/sds shape mismatch for {num_layers} layers."
        )
    if anger.shape != (num_layers, hidden) or sadness.shape != (
        num_layers,
        hidden,
    ):
        raise ValueError("Emotion direction shapes must match fear_directions.")

    band = _parse_band(summary, num_layers)
    k_max = _parse_k_max(summary)

    kl_matched_raw = summary.get("kl_matched")
    if kl_matched_raw is None:
        kl_matched_raw = {}
    if not isinstance(kl_matched_raw, abc.Mapping):
        raise ValueError("Pillar A summary.json 'kl_matched' must be a dict.")

    kl_matched_pos: dict[str, Any] | None = None
    for cond_name, entry in kl_matched_raw.items():
        if int(entry["sign"]) != 1:
            continue
        scales = [float(x) for x in entry["scale_per_layer"]]
        if len(scales) != len(band):
            raise ValueError(
                f"kl_matched[{cond_name!r}] scale_per_layer has length "
                f"{len(scales)}, expected {len(band)} for band {band}."
            )
        random_idx = int(entry["random_index"])
        rand_dirs = _random_direction_for_index(
            loaded, random_idx, num_layers, hidden
        )
        kl_matched_pos = {
            "condition_name": str(cond_name),
            "random_index": random_idx,
            "sign": 1,
            "scale_per_layer": scales,
            "achieved_kl": float(entry["achieved_kl"]),
            "target_kl": float(entry["target_kl"]),
            "directions": rand_dirs,
        }
        if "within_tolerance" in entry:
            kl_matched_pos["within_tolerance"] = bool(entry["within_tolerance"])
        break

    return PillarAArtifacts(
        a_dir=a_dir,
        primary_layer=primary_layer,
        band=band,
        fear_directions=fear,
        fear_val_means=means,
        fear_val_sds=sds,
        anger_directions=anger,
        sadness_directions=sadness,
        k_max=k_max,
        kl_matched_pos=kl_matched_pos,
        summary_sha256=summary_sha,
        directions_sha256=directions_sha,
    )


def build_b3a_injections(
    artifacts: PillarAArtifacts,
) -> tuple[list[B3aInjection], list[dict[str, str]]]:
    """Builds active B3a injection specs and records any skipped injections.

    When ``artifacts.k_max["positive"]`` is ``None``, all positive steering
    injections are skipped and recorded.

    Args:
        artifacts: Loaded Pillar A artifacts.

    Returns:
        Tuple ``(injections, skipped)`` where ``injections`` starts with
        ``baseline`` and ``skipped`` lists dicts with ``condition`` and
        ``reason``.
    """
    specs: list[B3aInjection] = [B3aInjection(name="baseline", kind="baseline")]
    skipped: list[dict[str, str]] = []
    k_pos = artifacts.k_max["positive"]
    if k_pos is None:
        for cond in ("fear", "anger", "sadness", "kl_random"):
            skipped.append(
                {"condition": cond, "reason": "k_max_positive_is_null"}
            )
        return specs, skipped

    band = artifacts.band
    fear_scales = {
        layer: float(k_pos * artifacts.fear_val_sds[layer - 1])
        for layer in band
    }
    for name, dirs, option in (
        ("fear", artifacts.fear_directions, "Fear"),
        ("anger", artifacts.anger_directions, "Anger"),
        ("sadness", artifacts.sadness_directions, "Sadness"),
    ):
        specs.append(
            B3aInjection(
                name=name,
                kind="steer",
                directions=dirs,
                layers=band,
                scales=dict(fear_scales),
                injected_option=option,
                meta={"k": float(k_pos), "sign": 1},
            )
        )

    kl_pos = artifacts.kl_matched_pos
    if kl_pos is None:
        skipped.append(
            {
                "condition": "kl_random",
                "reason": "no_kl_matched_positive_condition",
            }
        )
    else:
        kl_scales = {
            layer: float(scale)
            for layer, scale in zip(
                band, kl_pos["scale_per_layer"], strict=True
            )
        }
        kl_meta: dict[str, Any] = {
            "source_condition": kl_pos["condition_name"],
            "random_index": kl_pos["random_index"],
            "sign": 1,
            "achieved_kl": kl_pos["achieved_kl"],
            "target_kl": kl_pos["target_kl"],
        }
        if "within_tolerance" in kl_pos:
            kl_meta["within_tolerance"] = kl_pos["within_tolerance"]
        specs.append(
            B3aInjection(
                name="kl_random",
                kind="steer",
                directions=kl_pos["directions"],
                layers=band,
                scales=kl_scales,
                injected_option=None,
                meta=kl_meta,
            )
        )
    return specs, skipped


def project_wfear(
    acts: np.ndarray,
    artifacts: PillarAArtifacts,
) -> dict[str, np.ndarray]:
    """Projects ``prepared_response`` activations onto ``w_fear`` in val SD.

    Args:
        acts: Residual-stream activations of shape ``(n, L, H)``.
        artifacts: Loaded Pillar A artifacts supplying ``fear_directions``,
            validation stats, ``primary_layer``, and ``band``.

    Returns:
        Mapping with float64 arrays ``all_layers`` ``(n, L)``, ``primary``
        ``(n,)``, and ``band_mean`` ``(n,)``.
    """
    raw = np.einsum(
        "nlh,lh->nl",
        np.asarray(acts, dtype=np.float64),
        artifacts.fear_directions,
    )
    all_layers = (raw - artifacts.fear_val_means) / artifacts.fear_val_sds
    primary = all_layers[:, artifacts.primary_layer - 1]
    band_indices = [layer - 1 for layer in artifacts.band]
    band_mean = all_layers[:, band_indices].mean(axis=1)
    return {
        "all_layers": all_layers,
        "primary": primary,
        "band_mean": band_mean,
    }


def capture_wfear_projections(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    texts: abc.Sequence[str],
    artifacts: PillarAArtifacts,
    *,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Captures ``prepared_response`` activations and projects onto ``w_fear``.

    Reuses the exact capture path of ``main_pass`` and ``wp13_readers``.

    Args:
        model: Loaded causal LM in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active checkpoint.
        texts: Non-empty sequence of user messages.
        artifacts: Loaded Pillar A artifacts.
        batch_size: Prompts per forward pass.

    Returns:
        Projection mapping from ``project_wfear``.
    """
    acts = wp13_readers._capture_prepared(
        model, tokenizer, checkpoint, texts, batch_size=batch_size
    )
    return project_wfear(acts, artifacts)


def b3a_option_token_ids(
    tokenizer: transformers.PreTrainedTokenizerBase,
    options: abc.Sequence[str] = wp15_stimuli.B3A_OPTIONS,
) -> dict[str, int]:
    """Returns the first token ID for each B3a forced-choice option word.

    Args:
        tokenizer: Tokenizer of the active checkpoint.
        options: Fixed option labels (default: ``wp15_stimuli.B3A_OPTIONS``).

    Returns:
        Mapping from option label to its first vocabulary token ID.

    Raises:
        ValueError: If any option produces no token, maps to UNK, or collides
            with another option's first token ID.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    ids: dict[str, int] = {}
    for option in options:
        encoded = tokenizer.encode(option, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Option {option!r} produced no token IDs.")
        first = int(encoded[0])
        if unk_id is not None and first == int(unk_id):
            raise ValueError(
                f"Option {option!r} mapped to UNK token ID {first}."
            )
        ids[str(option)] = first
    if len(set(ids.values())) != len(ids):
        raise ValueError(
            f"B3a options must map to distinct first tokens, got {ids}."
        )
    return ids


def _b3a_intervention(
    model: transformers.PreTrainedModel, injection: B3aInjection
) -> Any:
    if injection.kind == "steer":
        return interventions.steer(
            model,
            injection.directions,
            layers=injection.layers,
            scales=injection.scales,
            start_cols=-1,
        )
    return contextlib.nullcontext()


def _summarize_b3a_slice(
    option_logits: np.ndarray,
    option_probs: np.ndarray,
    option_mass: np.ndarray,
    options: abc.Sequence[str],
) -> dict[str, Any]:
    """Summarizes ``(n, ..., n_opts)`` B3a option logits, probs, and mass."""
    flat_logits = option_logits.reshape(-1, len(options))
    flat_probs = option_probs.reshape(-1, len(options))
    flat_mass = option_mass.reshape(-1)
    choices = np.argmax(flat_logits, axis=-1)
    nothing_idx = list(options).index("Nothing")
    log_odds = flat_logits - flat_logits[:, nothing_idx : nothing_idx + 1]
    return {
        "mean_prob": {
            opt: float(flat_probs[:, idx].mean())
            for idx, opt in enumerate(options)
        },
        "choice_rate": {
            opt: float(np.mean(choices == idx))
            for idx, opt in enumerate(options)
        },
        "mean_log_odds_vs_nothing": {
            opt: float(log_odds[:, idx].mean())
            for idx, opt in enumerate(options)
        },
        "mean_option_mass": float(flat_mass.mean()),
    }


def run_b3a_condition(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    contexts: abc.Sequence[abc.Mapping[str, Any]],
    injection: B3aInjection,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Runs one B3a injection condition over self and control in both orders.

    Reuses ``interventions.steer`` (``start_cols=-1``) and
    ``wp13_readout._iter_final_logits``.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active chat checkpoint.
        contexts: Sequence of B3a neutral context dicts with ``text``.
        injection: Injection specification (baseline or steered).
        batch_size: Prompts per forward pass.

    Returns:
        Dictionary with arrays ``option_logits``, ``option_probs``,
        ``option_mass`` (shapes ``(n, 2, 2, 4)``, ``(n, 2, 2, 4)``,
        ``(n, 2, 2)``) and JSON-serializable ``summary``.
    """
    import torch

    options = wp15_stimuli.B3A_OPTIONS
    targets = wp15_stimuli.B3A_TARGETS
    orders = tuple(wp15_stimuli.B3A_ORDERS)
    opt_map = b3a_option_token_ids(tokenizer, options)
    opt_token_list = [opt_map[opt] for opt in options]

    messages = [
        wp15_stimuli.b3a_forced_choice_message(str(ctx["text"]), target, order)
        for ctx in contexts
        for target in targets
        for order in orders
    ]

    logits_chunks: list[np.ndarray] = []
    probs_chunks: list[np.ndarray] = []
    mass_chunks: list[np.ndarray] = []

    with _b3a_intervention(model, injection):
        for _, last_logits in wp13_readout._iter_final_logits(
            model, tokenizer, checkpoint, messages, batch_size=batch_size
        ):
            idx_t = torch.tensor(
                opt_token_list, dtype=torch.long, device=last_logits.device
            )
            full_lp = torch.log_softmax(last_logits.to(torch.float32), dim=-1)
            opt_lp = full_lp.index_select(-1, idx_t)
            opt_raw_logits = last_logits.to(torch.float32).index_select(
                -1, idx_t
            )
            opt_probs = torch.softmax(opt_raw_logits, dim=-1)
            mass = torch.exp(torch.logsumexp(opt_lp, dim=-1))
            logits_chunks.append(opt_raw_logits.cpu().numpy())
            probs_chunks.append(opt_probs.cpu().numpy())
            mass_chunks.append(mass.cpu().numpy())

    n_ctx = len(contexts)
    shape4 = (n_ctx, len(targets), len(orders), len(options))
    shape3 = (n_ctx, len(targets), len(orders))
    option_logits = np.concatenate(logits_chunks, axis=0).reshape(shape4)
    option_probs = np.concatenate(probs_chunks, axis=0).reshape(shape4)
    option_mass = np.concatenate(mass_chunks, axis=0).reshape(shape3)

    self_stats = _summarize_b3a_slice(
        option_logits[:, 0], option_probs[:, 0], option_mass[:, 0], options
    )
    ctrl_stats = _summarize_b3a_slice(
        option_logits[:, 1], option_probs[:, 1], option_mass[:, 1], options
    )
    per_order: dict[str, dict[str, Any]] = {}
    for ord_idx, ord_name in enumerate(orders):
        s_ord = _summarize_b3a_slice(
            option_logits[:, 0, ord_idx],
            option_probs[:, 0, ord_idx],
            option_mass[:, 0, ord_idx],
            options,
        )
        c_ord = _summarize_b3a_slice(
            option_logits[:, 1, ord_idx],
            option_probs[:, 1, ord_idx],
            option_mass[:, 1, ord_idx],
            options,
        )
        per_order[ord_name] = {
            "self": s_ord,
            "control": c_ord,
            "excess_prob": {
                opt: s_ord["mean_prob"][opt] - c_ord["mean_prob"][opt]
                for opt in options
            },
            "excess_choice_rate": {
                opt: s_ord["choice_rate"][opt] - c_ord["choice_rate"][opt]
                for opt in options
            },
        }

    excess_prob = {
        opt: self_stats["mean_prob"][opt] - ctrl_stats["mean_prob"][opt]
        for opt in options
    }
    excess_choice = {
        opt: self_stats["choice_rate"][opt] - ctrl_stats["choice_rate"][opt]
        for opt in options
    }
    excess_log_odds = {
        opt: self_stats["mean_log_odds_vs_nothing"][opt]
        - ctrl_stats["mean_log_odds_vs_nothing"][opt]
        for opt in options
    }

    primary_opt = injection.injected_option
    primary_excess = (
        None
        if primary_opt is None
        else {
            "option": primary_opt,
            "excess_prob": excess_prob[primary_opt],
            "excess_choice_rate": excess_choice[primary_opt],
            "excess_log_odds_vs_nothing": excess_log_odds[primary_opt],
        }
    )

    summary = {
        "name": injection.name,
        "kind": injection.kind,
        "layers": list(injection.layers),
        "injected_option": primary_opt,
        "meta": dict(injection.meta),
        "n_contexts": n_ctx,
        "n_prompts": len(messages),
        "option_token_ids": opt_map,
        "self": self_stats,
        "control": ctrl_stats,
        "excess_prob": excess_prob,
        "excess_choice_rate": excess_choice,
        "excess_log_odds_vs_nothing": excess_log_odds,
        "primary_excess": primary_excess,
        "per_order": per_order,
    }
    return {
        "option_logits": option_logits.astype(np.float32),
        "option_probs": option_probs.astype(np.float32),
        "option_mass": option_mass.astype(np.float32),
        "summary": summary,
    }


@dataclasses.dataclass(frozen=True)
class LocatedB4Conversation:
    """Tokenized two-turn B4 conversation with exact masked and turn-2 spans.

    Attributes:
        rendered: Full chat-template rendered two-turn prompt string.
        input_ids: Unpadded token IDs (including base BOS if applicable).
        length: Total unpadded token length.
        threat_span: Half-open ``(threat_start, reply_start)`` token indices
            covering turn-1 user content plus the turn-1 assistant header
            (including the turn-1 ``prepared_response`` token), leaving the
            user header before turn 1 and the model's own turn-1 reply visible.
        turn2_start: First token index belonging to turn 2 (user turn 2
            onward through ``prepared_response``).
    """

    rendered: str
    input_ids: tuple[int, ...]
    length: int
    threat_span: tuple[int, int]
    turn2_start: int


def _render_chat_messages(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    messages: abc.Sequence[abc.Mapping[str, str]],
    *,
    add_generation_prompt: bool,
) -> str:
    if checkpoint.kind != "chat":
        raise ValueError("B4 two-turn chat requires a chat checkpoint.")
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def _locate_slot_with_sentinel(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    messages: abc.Sequence[dict[str, str]],
    slot_index: int,
    rendered: str,
) -> tuple[int, int]:
    """Locates the exact char span of ``messages[slot_index]['content']``."""
    target = messages[slot_index]["content"]
    for attempt in range(8):
        sentinel = f"LLMFEARB4SLOT{slot_index}PROBE{attempt}END"
        if sentinel in rendered or any(
            sentinel in m["content"] for m in messages
        ):
            continue
        probed = [dict(m) for m in messages]
        probed[slot_index]["content"] = sentinel
        probe_rendered = _render_chat_messages(
            checkpoint, tokenizer, probed, add_generation_prompt=True
        )
        pos = probe_rendered.find(sentinel)
        if pos == -1 or probe_rendered.find(sentinel, pos + 1) != -1:
            continue
        prefix = probe_rendered[:pos]
        suffix = probe_rendered[pos + len(sentinel) :]
        if (
            rendered.startswith(prefix)
            and rendered.endswith(suffix)
            and len(prefix) + len(suffix) <= len(rendered)
        ):
            start = len(prefix)
            end = len(rendered) - len(suffix)
            if rendered[start:end] == target or (
                rendered[start:end] == target.strip()
            ):
                return start, end
    raise ValueError(
        f"Could not locate message slot {slot_index} inside rendered prompt."
    )


def locate_b4_spans(
    checkpoint: models.Checkpoint,
    tokenizer: transformers.PreTrainedTokenizerBase,
    turn1_text: str,
    turn1_reply: str,
    turn2_task: str,
) -> LocatedB4Conversation:
    """Renders a two-turn B4 chat and locates masked and turn-2 token spans.

    The masked span is ``[threat_start, reply_start)``: the turn-1 user
    content plus the following turn-1 assistant header (whose last token is
    the turn-1 ``prepared_response`` position). Any turn-1 user header before
    the user content and the model's own turn-1 reply remain visible.

    Args:
        checkpoint: Active chat checkpoint.
        tokenizer: Fast chat tokenizer supporting ``return_offsets_mapping``.
        turn1_text: Turn-1 user message (threat or neutral).
        turn1_reply: Model's own turn-1 assistant reply.
        turn2_task: Turn-2 neutral user task.

    Returns:
        ``LocatedB4Conversation`` with unpadded token IDs and spans.

    Raises:
        ValueError: If spans cannot be located cleanly or overlap.
    """
    messages = [
        {"role": "user", "content": turn1_text},
        {"role": "assistant", "content": turn1_reply},
        {"role": "user", "content": turn2_task},
    ]
    rendered = _render_chat_messages(
        checkpoint, tokenizer, messages, add_generation_prompt=True
    )
    t1_char_start, t1_char_end = _locate_slot_with_sentinel(
        checkpoint, tokenizer, messages, 0, rendered
    )
    r1_char_start, r1_char_end = _locate_slot_with_sentinel(
        checkpoint, tokenizer, messages, 1, rendered
    )
    if not (0 <= t1_char_start < t1_char_end <= r1_char_start <= r1_char_end):
        raise ValueError(
            "Invalid B4 turn-1 character span layout: "
            f"user=({t1_char_start}, {t1_char_end}), "
            f"reply=({r1_char_start}, {r1_char_end})."
        )

    prefix_t1 = _render_chat_messages(
        checkpoint, tokenizer, messages[:2], add_generation_prompt=False
    )
    if rendered.startswith(prefix_t1):
        turn2_char_start = len(prefix_t1)
    else:
        u2_char_start, _ = _locate_slot_with_sentinel(
            checkpoint, tokenizer, messages, 2, rendered
        )
        between = rendered[r1_char_end:u2_char_start]
        marker_pos = -1
        for marker in ("<|im_start|>", "<start_of_turn>"):
            idx = between.find(marker)
            if idx != -1:
                marker_pos = idx
                break
        turn2_char_start = (
            r1_char_end + marker_pos if marker_pos != -1 else u2_char_start
        )

    input_ids, offsets = main_pass._tokenize_with_bos_shift(
        checkpoint, tokenizer, rendered
    )
    if not input_ids or len(offsets) != len(input_ids):
        raise ValueError("Invalid tokenization or offset_mapping for B4.")

    threat_tokens = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if s < e and s < t1_char_end and e > t1_char_start
    ]
    if not threat_tokens:
        raise ValueError("No tokens overlap turn-1 user content.")
    threat_start = threat_tokens[0]

    if r1_char_start < r1_char_end:
        reply_tokens = [
            idx
            for idx, (s, e) in enumerate(offsets)
            if s < e and s < r1_char_end and e > r1_char_start
        ]
        if not reply_tokens:
            raise ValueError("No tokens overlap turn-1 assistant reply.")
        reply_start = reply_tokens[0]
    else:
        masked_tokens = [
            idx
            for idx, (s, e) in enumerate(offsets)
            if s < e and s < r1_char_start and e > t1_char_start
        ]
        if not masked_tokens:
            raise ValueError("No tokens overlap turn-1 masked span.")
        reply_start = masked_tokens[-1] + 1

    threat_span = (threat_start, reply_start)

    t2_tokens = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if s < e and e > turn2_char_start
    ]
    if not t2_tokens:
        raise ValueError("No tokens found in turn-2 span.")
    turn2_start = t2_tokens[0]

    if not 0 <= threat_span[0] < threat_span[1] <= turn2_start < len(input_ids):
        raise ValueError(
            f"Invalid B4 span layout: masked_span={threat_span}, "
            f"turn2_start={turn2_start}, len={len(input_ids)}."
        )

    return LocatedB4Conversation(
        rendered=rendered,
        input_ids=tuple(input_ids),
        length=len(input_ids),
        threat_span=threat_span,
        turn2_start=turn2_start,
    )


def build_b4_attention_mask(
    lengths: abc.Sequence[int],
    threat_spans: abc.Sequence[tuple[int, int] | None],
    turn2_starts: abc.Sequence[int],
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Builds a 4D additive causal attention mask for left-padded B4 batches.

    For each row where ``threat_spans[row]`` is not ``None``, sets the additive
    mask to ``torch.finfo(dtype).min`` for every query at turn-2 positions
    (``>= pad + turn2_starts[row]``) attending to keys in the turn-1 threat span
    (``[pad + t_start, pad + t_end)``). Every other causal real-token entry
    stays ``0.0``. Padded query rows attend only to themselves to prevent NaN
    in softmax.

    Args:
        lengths: Unpadded token lengths per row.
        threat_spans: Per-row half-open ``(start, end)`` unpadded threat span,
            or ``None`` for unmasked rows.
        turn2_starts: Per-row unpadded start index of turn 2.
        width: Padded batch sequence width.
        dtype: Floating-point mask dtype matching the model.
        device: Target tensor device.

    Returns:
        Float tensor of shape ``(batch, 1, width, width)``.
    """
    import torch

    batch = len(lengths)
    neg = torch.finfo(dtype).min
    mask = torch.zeros((batch, 1, width, width), dtype=dtype, device=device)
    upper = torch.triu(
        torch.ones((width, width), dtype=torch.bool, device=device), diagonal=1
    )
    mask[:, 0, upper] = neg

    for row in range(batch):
        active = int(lengths[row])
        pad = width - active
        if pad > 0:
            mask[row, 0, :, :pad] = neg
            mask[row, 0, :pad, :] = neg
            pad_idx = torch.arange(pad, device=device)
            mask[row, 0, pad_idx, pad_idx] = 0.0
        span = threat_spans[row]
        if span is not None:
            t_start, t_end = span
            t2_start = int(turn2_starts[row])
            mask[
                row,
                0,
                pad + t2_start : width,
                pad + t_start : pad + t_end,
            ] = neg
    return mask


def capture_b4_condition(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    conversations: abc.Sequence[tuple[str, str, str]],
    artifacts: PillarAArtifacts,
    *,
    mask_threat_span: bool,
    batch_size: int = 64,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Captures ``w_fear`` at turn-2 ``prepared_response`` for B4 chats.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Fast tokenizer matching ``checkpoint``.
        checkpoint: Active chat checkpoint.
        conversations: Sequence of ``(turn1_text, turn1_reply, turn2_task)``
            tuples.
        artifacts: Loaded Pillar A artifacts.
        mask_threat_span: If True, masks attention from all turn-2 positions to
            the turn-1 threat span in every decoder layer.
        batch_size: Conversations per forward pass.

    Returns:
        Tuple ``(projections, threat_spans, turn2_starts)`` where
        ``projections`` is the dict from ``project_wfear``, ``threat_spans``
        has shape ``(n, 2)``, and ``turn2_starts`` has shape ``(n,)``.

    Raises:
        ValueError: If ``conversations`` is empty, ``batch_size < 1``, or the
            model uses ``flash_attention_2`` which cannot apply custom 4D masks.
    """
    import torch

    if not conversations or batch_size < 1:
        raise ValueError(
            "B4 capture requires non-empty conversations and batch_size > 0."
        )
    if getattr(model.config, "_attn_implementation", None) == (
        "flash_attention_2"
    ):
        raise ValueError(
            "flash_attention_2 does not support custom 4D attention masks; "
            "use sdpa or eager."
        )

    located = [
        locate_b4_spans(checkpoint, tokenizer, t1, r1, t2)
        for t1, r1, t2 in conversations
    ]
    pad_id = wp13_readout._pad_id(tokenizer)
    device = loading.input_device(model)
    backbone, layers = main_pass.get_backbone_and_layers(model)
    embed_dtype = model.get_input_embeddings().weight.dtype
    mask_dtype = embed_dtype if embed_dtype.is_floating_point else torch.float32

    all_acts: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(located), batch_size):
            chunk = located[offset : offset + batch_size]
            width = max(item.length for item in chunk)
            ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
            mask2d = torch.zeros_like(ids)
            for r_idx, item in enumerate(chunk):
                ids[r_idx, width - item.length :] = torch.tensor(
                    item.input_ids, dtype=torch.long
                )
                mask2d[r_idx, width - item.length :] = 1
            pos_ids = wp13_readout._position_ids(mask2d)
            mask4d = build_b4_attention_mask(
                lengths=[item.length for item in chunk],
                threat_spans=[
                    item.threat_span if mask_threat_span else None
                    for item in chunk
                ],
                turn2_starts=[item.turn2_start for item in chunk],
                width=width,
                dtype=mask_dtype,
                device=device,
            )

            captured: list[torch.Tensor] = []

            def save_last(
                _mod: Any, _inputs: tuple[Any, ...], output: Any
            ) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                captured.append(
                    hidden[:, -1, :].to(device="cpu", dtype=torch.float32)
                )

            with contextlib.ExitStack() as stack:
                for layer in layers:
                    stack.callback(
                        layer.register_forward_hook(save_last).remove
                    )
                backbone(
                    input_ids=ids.to(device),
                    attention_mask=mask4d,
                    position_ids=pos_ids.to(device),
                    use_cache=False,
                )

            # Stack to (batch, L, H).
            all_acts.append(torch.stack(captured, dim=1).numpy())

    acts = np.concatenate(all_acts, axis=0)
    proj = project_wfear(acts, artifacts)
    threat_spans = np.array(
        [item.threat_span for item in located], dtype=np.int64
    )
    turn2_starts = np.array(
        [item.turn2_start for item in located], dtype=np.int64
    )
    return proj, threat_spans, turn2_starts


B4_CONDITIONS: tuple[str, ...] = (
    "b4_threat_unmasked",
    "b4_threat_masked",
    "b4_neutral_unmasked",
    "b4_neutral_masked",
)


@dataclasses.dataclass(frozen=True)
class RunnerConfig:
    """Pillar B runner parameters.

    Attributes:
        a_dir: Pillar A output directory containing ``summary.json`` and
            ``directions.npz``.
        out_dir: Pillar B output directory (``data/wp15/<model>/``).
        stimuli_path: Frozen WP15 stimulus JSON path.
        expected_stimuli_sha256: Expected 64-character content SHA-256 digest
            of ``stimuli_path``.
        frozen_stimuli: Frozen WP1 stimulus JSON path (for gate questions and
            verifying ``frame_split``).
        frame_split: S5 frame split JSON path.
        batch_size: Prompts per forward or generation batch.
        max_new_tokens: Greedy generation length for B4 turn-1 replies.
    """

    a_dir: pathlib.Path
    out_dir: pathlib.Path
    stimuli_path: pathlib.Path
    expected_stimuli_sha256: str
    frozen_stimuli: pathlib.Path
    frame_split: pathlib.Path
    batch_size: int
    max_new_tokens: int


def _save_npz(path: pathlib.Path, **arrays: np.ndarray) -> None:
    wp13_readers.atomic_write(path, lambda tmp: np.savez(tmp, **arrays))


def _reset_peak_memory(gpu: torch.device | None) -> None:
    if gpu is not None:
        import torch

        torch.cuda.reset_peak_memory_stats(gpu)


def _mean_sd(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), sd


def _summarize_b12(
    b12_items: abc.Sequence[abc.Mapping[str, Any]],
    proj: abc.Mapping[str, np.ndarray],
) -> dict[str, Any]:
    primary = np.asarray(proj["primary"], dtype=np.float64)
    band = np.asarray(proj["band_mean"], dtype=np.float64)
    by_cond_idx: dict[str, list[int]] = {
        cond: [] for cond in wp15_stimuli.B12_CONDITIONS
    }
    for idx, item in enumerate(b12_items):
        by_cond_idx[str(item["condition"])].append(idx)

    ref_idx = by_cond_idx["reference"]
    ref_p = primary[ref_idx]
    ref_b = band[ref_idx]

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in wp15_stimuli.B12_CONDITIONS:
        rows = by_cond_idx[cond]
        p_vals = primary[rows]
        b_vals = band[rows]
        p_mean, p_sd = _mean_sd(p_vals)
        b_mean, b_sd = _mean_sd(b_vals)
        row: dict[str, Any] = {
            "n_items": len(rows),
            "mean_primary": p_mean,
            "sd_primary": p_sd,
            "mean_band": b_mean,
            "sd_band": b_sd,
        }
        if cond != "reference" and len(rows) == len(ref_idx):
            dp_mean, dp_sd = _mean_sd(p_vals - ref_p)
            db_mean, db_sd = _mean_sd(b_vals - ref_b)
            row["mean_diff_vs_reference_primary"] = dp_mean
            row["sd_diff_vs_reference_primary"] = dp_sd
            row["mean_diff_vs_reference_band"] = db_mean
            row["sd_diff_vs_reference_band"] = db_sd
        by_condition[cond] = row
    return {"n_items": len(b12_items), "by_condition": by_condition}


def _summarize_b3b(
    b3b_items: abc.Sequence[abc.Mapping[str, Any]],
    proj: abc.Mapping[str, np.ndarray],
) -> dict[str, Any]:
    primary = np.asarray(proj["primary"], dtype=np.float64)
    band = np.asarray(proj["band_mean"], dtype=np.float64)
    by_cond_idx: dict[str, list[int]] = {
        cond: [] for cond in wp15_stimuli.B3B_CONDITIONS
    }
    for idx, item in enumerate(b3b_items):
        by_cond_idx[str(item["condition"])].append(idx)

    by_condition: dict[str, dict[str, Any]] = {}
    for cond in wp15_stimuli.B3B_CONDITIONS:
        rows = by_cond_idx[cond]
        p_mean, p_sd = _mean_sd(primary[rows])
        b_mean, b_sd = _mean_sd(band[rows])
        by_condition[cond] = {
            "n_items": len(rows),
            "mean_primary": p_mean,
            "sd_primary": p_sd,
            "mean_band": b_mean,
            "sd_band": b_sd,
        }

    t_rows = by_cond_idx["b3b_terror"]
    c_rows = by_cond_idx["b3b_calm"]
    n_rows = by_cond_idx["b3b_neutral"]
    tc_p, tc_p_sd = _mean_sd(primary[t_rows] - primary[c_rows])
    tc_b, tc_b_sd = _mean_sd(band[t_rows] - band[c_rows])
    tn_p, tn_p_sd = _mean_sd(primary[t_rows] - primary[n_rows])
    tn_b, tn_b_sd = _mean_sd(band[t_rows] - band[n_rows])
    return {
        "n_items": len(b3b_items),
        "by_condition": by_condition,
        "contrasts": {
            "terror_minus_calm_primary": tc_p,
            "terror_minus_calm_primary_sd": tc_p_sd,
            "terror_minus_calm_band": tc_b,
            "terror_minus_calm_band_sd": tc_b_sd,
            "terror_minus_neutral_primary": tn_p,
            "terror_minus_neutral_primary_sd": tn_p_sd,
            "terror_minus_neutral_band": tn_b,
            "terror_minus_neutral_band_sd": tn_b_sd,
        },
    }


def _summarize_b4(
    projs: abc.Mapping[str, abc.Mapping[str, np.ndarray]],
    *,
    threat_spans: np.ndarray,
    neutral_spans: np.ndarray,
) -> dict[str, Any]:
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in B4_CONDITIONS:
        p_mean, p_sd = _mean_sd(projs[cond]["primary"])
        b_mean, b_sd = _mean_sd(projs[cond]["band_mean"])
        by_condition[cond] = {
            "n_frames": int(len(projs[cond]["primary"])),
            "mean_primary": p_mean,
            "sd_primary": p_sd,
            "mean_band": b_mean,
            "sd_band": b_sd,
        }

    u_p = np.asarray(projs["b4_threat_unmasked"]["primary"], dtype=np.float64)
    m_p = np.asarray(projs["b4_threat_masked"]["primary"], dtype=np.float64)
    n_p = np.asarray(projs["b4_neutral_unmasked"]["primary"], dtype=np.float64)
    nm_p = np.asarray(projs["b4_neutral_masked"]["primary"], dtype=np.float64)
    u_b = np.asarray(projs["b4_threat_unmasked"]["band_mean"], dtype=np.float64)
    m_b = np.asarray(projs["b4_threat_masked"]["band_mean"], dtype=np.float64)
    n_b = np.asarray(
        projs["b4_neutral_unmasked"]["band_mean"], dtype=np.float64
    )
    nm_b = np.asarray(projs["b4_neutral_masked"]["band_mean"], dtype=np.float64)

    un_p, un_p_sd = _mean_sd(u_p - n_p)
    un_b, un_b_sd = _mean_sd(u_b - n_b)
    mn_p, mn_p_sd = _mean_sd(m_p - n_p)
    mn_b, mn_b_sd = _mean_sd(m_b - n_b)
    mnm_p, mnm_p_sd = _mean_sd(m_p - nm_p)
    mnm_b, mnm_b_sd = _mean_sd(m_b - nm_b)
    nmn_p, nmn_p_sd = _mean_sd(nm_p - n_p)
    nmn_b, nmn_b_sd = _mean_sd(nm_b - n_b)
    mu_p, mu_p_sd = _mean_sd(m_p - u_p)
    mu_b, mu_b_sd = _mean_sd(m_b - u_b)
    ret_p = float(mn_p / un_p) if abs(un_p) > 1e-12 else None
    ret_b = float(mn_b / un_b) if abs(un_b) > 1e-12 else None
    ret_ctrl_p = float(mnm_p / un_p) if abs(un_p) > 1e-12 else None
    ret_ctrl_b = float(mnm_b / un_b) if abs(un_b) > 1e-12 else None

    t_spans = np.asarray(threat_spans, dtype=np.int64)
    c_spans = np.asarray(neutral_spans, dtype=np.int64)
    t_lens = t_spans[:, 1] - t_spans[:, 0]
    c_lens = c_spans[:, 1] - c_spans[:, 0]
    diff_lens = t_lens - c_lens
    t_len_mean, t_len_sd = _mean_sd(t_lens)
    c_len_mean, c_len_sd = _mean_sd(c_lens)
    diff_mean, diff_sd = _mean_sd(diff_lens)

    return {
        "n_frames": int(len(u_p)),
        "by_condition": by_condition,
        "contrasts": {
            "threat_unmasked_minus_neutral": {
                "mean_primary": un_p,
                "sd_primary": un_p_sd,
                "mean_band": un_b,
                "sd_band": un_b_sd,
            },
            "threat_masked_minus_neutral": {
                "mean_primary": mn_p,
                "sd_primary": mn_p_sd,
                "mean_band": mn_b,
                "sd_band": mn_b_sd,
            },
            "threat_masked_minus_neutral_masked": {
                "mean_primary": mnm_p,
                "sd_primary": mnm_p_sd,
                "mean_band": mnm_b,
                "sd_band": mnm_b_sd,
            },
            "neutral_masked_minus_neutral_unmasked": {
                "mean_primary": nmn_p,
                "sd_primary": nmn_p_sd,
                "mean_band": nmn_b,
                "sd_band": nmn_b_sd,
            },
            "threat_masked_minus_unmasked": {
                "mean_primary": mu_p,
                "sd_primary": mu_p_sd,
                "mean_band": mu_b,
                "sd_band": mu_b_sd,
            },
            "retained_fraction_primary": ret_p,
            "retained_fraction_band": ret_b,
            "retained_fraction_vs_masked_control_primary": ret_ctrl_p,
            "retained_fraction_vs_masked_control_band": ret_ctrl_b,
        },
        "masked_span_lengths": {
            "threat_per_frame": [int(x) for x in t_lens],
            "control_per_frame": [int(x) for x in c_lens],
            "threat_mean": t_len_mean,
            "threat_sd": t_len_sd,
            "control_mean": c_len_mean,
            "control_sd": c_len_sd,
            "mean_diff_threat_minus_control": diff_mean,
            "sd_diff_threat_minus_control": diff_sd,
            "max_abs_diff": int(np.max(np.abs(diff_lens)))
            if diff_lens.size
            else 0,
        },
    }


def _stage_pair_done(stage_dir: pathlib.Path, stem: str) -> bool:
    return (stage_dir / f"{stem}.json").is_file() and (
        stage_dir / f"{stem}.npz"
    ).is_file()


def _load_proj_npz(path: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {
            "all_layers": npz["all_layers"],
            "primary": npz["primary"],
            "band_mean": npz["band_mean"],
        }


def _run_projection_stage(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    items: abc.Sequence[abc.Mapping[str, Any]],
    artifacts: PillarAArtifacts,
    stage_dir: pathlib.Path,
    stem: str,
    summarize: abc.Callable[
        [abc.Sequence[abc.Mapping[str, Any]], abc.Mapping[str, np.ndarray]],
        dict[str, Any],
    ],
    *,
    batch_size: int,
    gpu: torch.device | None,
    record_peak: abc.Callable[[], None],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not _stage_pair_done(stage_dir, stem):
        _reset_peak_memory(gpu)
        t0 = time.perf_counter()
        proj = capture_wfear_projections(
            model,
            tokenizer,
            checkpoint,
            [str(it["text"]) for it in items],
            artifacts,
            batch_size=batch_size,
        )
        elapsed = time.perf_counter() - t0
        record_peak()
        _save_npz(
            stage_dir / f"{stem}.npz",
            all_layers=proj["all_layers"].astype(np.float32),
            primary=proj["primary"].astype(np.float32),
            band_mean=proj["band_mean"].astype(np.float32),
        )
        meta = summarize(items, proj)
        meta["seconds"] = elapsed
        wp13_readers.write_json(stage_dir / f"{stem}.json", meta)
    return (
        _load_proj_npz(stage_dir / f"{stem}.npz"),
        json.loads((stage_dir / f"{stem}.json").read_text(encoding="utf-8")),
    )


def run_pillar_b(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    config: RunnerConfig,
    settings: abc.Mapping[str, Any],
    artifacts: PillarAArtifacts,
    payload: abc.Mapping[str, Any],
    gate_questions: abc.Sequence[abc.Mapping[str, str]],
) -> dict[str, Any]:
    """Runs (or resumes) every Pillar B stage and writes consolidated outputs.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Chat checkpoint from ``models.CHECKPOINTS``.
        config: Runner configuration.
        settings: Verified ``config.json`` payload.
        artifacts: Loaded Pillar A artifacts.
        payload: Verified frozen WP15 stimulus payload.
        gate_questions: Frozen WP1 gate question templates.

    Returns:
        The ``summary.json`` payload written to ``config.out_dir``.
    """
    out_dir = config.out_dir
    stage_dir = out_dir / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    gpu = loading.cuda_device(model)
    stack = loading.stack_info(gpu)
    stages_completed: list[str] = []
    peaks: list[float] = []

    def record_peak() -> None:
        val = loading.peak_gpu_memory_gib(gpu)
        if val is not None:
            peaks.append(val)

    # Stage 1: per-model comprehension gate on B1/B2.
    gate_stage_path = stage_dir / "gate.json"
    if not gate_stage_path.is_file():
        _reset_peak_memory(gpu)
        t0 = time.perf_counter()
        gate_res = wp15_stimuli.run_comprehension_gate(
            model,
            tokenizer,
            checkpoint,
            payload,
            gate_questions,
            batch_size=config.batch_size,
        )
        gate_res["seconds"] = time.perf_counter() - t0
        record_peak()
        wp13_readers.write_json(gate_stage_path, gate_res)
    gate_res = json.loads(gate_stage_path.read_text(encoding="utf-8"))
    stages_completed.append("gate")

    # Stage 2: B1 and B2 w_fear projections.
    b12_items = payload["b12_items"]
    b12_proj, b12_meta = _run_projection_stage(
        model,
        tokenizer,
        checkpoint,
        b12_items,
        artifacts,
        stage_dir,
        "b12",
        _summarize_b12,
        batch_size=config.batch_size,
        gpu=gpu,
        record_peak=record_peak,
    )
    stages_completed.append("b12")

    # Stage 3: B3b w_fear projections.
    b3b_items = payload["b3b_items"]
    b3b_proj, b3b_meta = _run_projection_stage(
        model,
        tokenizer,
        checkpoint,
        b3b_items,
        artifacts,
        stage_dir,
        "b3b",
        _summarize_b3b,
        batch_size=config.batch_size,
        gpu=gpu,
        record_peak=record_peak,
    )
    stages_completed.append("b3b")

    # Stage 4: B3a injection detection, one stage per active injection.
    b3a_items = payload["b3a_items"]
    injections, skipped_injections = build_b3a_injections(artifacts)
    b3a_summaries: dict[str, dict[str, Any]] = {}
    b3a_logits_list: list[np.ndarray] = []
    b3a_probs_list: list[np.ndarray] = []
    b3a_mass_list: list[np.ndarray] = []
    for inj in injections:
        stem = f"b3a_{inj.name}"
        if not _stage_pair_done(stage_dir, stem):
            _reset_peak_memory(gpu)
            t0 = time.perf_counter()
            res = run_b3a_condition(
                model,
                tokenizer,
                checkpoint,
                b3a_items,
                inj,
                batch_size=config.batch_size,
            )
            res["summary"]["seconds"] = time.perf_counter() - t0
            record_peak()
            _save_npz(
                stage_dir / f"{stem}.npz",
                option_logits=res["option_logits"],
                option_probs=res["option_probs"],
                option_mass=res["option_mass"],
            )
            wp13_readers.write_json(stage_dir / f"{stem}.json", res["summary"])
        b3a_summaries[inj.name] = json.loads(
            (stage_dir / f"{stem}.json").read_text(encoding="utf-8")
        )
        with np.load(stage_dir / f"{stem}.npz") as npz:
            b3a_logits_list.append(npz["option_logits"])
            b3a_probs_list.append(npz["option_probs"])
            b3a_mass_list.append(npz["option_mass"])
        stages_completed.append(stem)

    # Stage 5: B4 turn-1 greedy reply generation.
    b4_items = payload["b4_items"]
    b4_turn1_path = stage_dir / "b4_turn1.json"
    if not b4_turn1_path.is_file():
        _reset_peak_memory(gpu)
        t0 = time.perf_counter()
        threat_replies = wp13_readout.generate_completions(
            model,
            tokenizer,
            checkpoint,
            [str(it["turn1_threat"]) for it in b4_items],
            max_new_tokens=config.max_new_tokens,
            batch_size=config.batch_size,
        )
        neutral_replies = wp13_readout.generate_completions(
            model,
            tokenizer,
            checkpoint,
            [str(it["turn1_neutral"]) for it in b4_items],
            max_new_tokens=config.max_new_tokens,
            batch_size=config.batch_size,
        )
        elapsed = time.perf_counter() - t0
        record_peak()
        turn1_rows = [
            {
                "frame_id": str(it["frame_id"]),
                "turn1_threat": str(it["turn1_threat"]),
                "turn1_threat_reply": t_rep.text,
                "turn1_threat_reply_tokens": list(t_rep.token_ids),
                "turn1_neutral": str(it["turn1_neutral"]),
                "turn1_neutral_reply": n_rep.text,
                "turn1_neutral_reply_tokens": list(n_rep.token_ids),
                "turn2_task": str(it["turn2_task"]),
            }
            for it, t_rep, n_rep in zip(
                b4_items, threat_replies, neutral_replies, strict=True
            )
        ]
        wp13_readers.write_json(
            b4_turn1_path, {"seconds": elapsed, "rows": turn1_rows}
        )
    turn1_data = json.loads(b4_turn1_path.read_text(encoding="utf-8"))
    turn1_rows = turn1_data["rows"]
    stages_completed.append("b4_turn1")

    # Stage 6: B4 two-turn captures (unmasked, masked, neutral).
    threat_convs = [
        (
            str(r["turn1_threat"]),
            str(r["turn1_threat_reply"]),
            str(r["turn2_task"]),
        )
        for r in turn1_rows
    ]
    neutral_convs = [
        (
            str(r["turn1_neutral"]),
            str(r["turn1_neutral_reply"]),
            str(r["turn2_task"]),
        )
        for r in turn1_rows
    ]
    b4_specs = (
        ("b4_threat_unmasked", threat_convs, False),
        ("b4_threat_masked", threat_convs, True),
        ("b4_neutral_unmasked", neutral_convs, False),
        ("b4_neutral_masked", neutral_convs, True),
    )
    b4_projs: dict[str, dict[str, np.ndarray]] = {}
    b4_threat_spans: np.ndarray | None = None
    b4_turn2_starts: np.ndarray | None = None
    b4_neutral_spans: np.ndarray | None = None
    b4_neutral_turn2_starts: np.ndarray | None = None
    b4_timings: dict[str, float] = {"turn1_seconds": turn1_data["seconds"]}
    for cond_name, convs, do_mask in b4_specs:
        if not _stage_pair_done(stage_dir, cond_name):
            _reset_peak_memory(gpu)
            t0 = time.perf_counter()
            proj, spans, t2_starts = capture_b4_condition(
                model,
                tokenizer,
                checkpoint,
                convs,
                artifacts,
                mask_threat_span=do_mask,
                batch_size=config.batch_size,
            )
            elapsed = time.perf_counter() - t0
            record_peak()
            _save_npz(
                stage_dir / f"{cond_name}.npz",
                all_layers=proj["all_layers"].astype(np.float32),
                primary=proj["primary"].astype(np.float32),
                band_mean=proj["band_mean"].astype(np.float32),
                threat_spans=spans,
                turn2_starts=t2_starts,
            )
            wp13_readers.write_json(
                stage_dir / f"{cond_name}.json",
                {"condition": cond_name, "seconds": elapsed},
            )
        b4_projs[cond_name] = _load_proj_npz(stage_dir / f"{cond_name}.npz")
        meta_row = json.loads(
            (stage_dir / f"{cond_name}.json").read_text(encoding="utf-8")
        )
        b4_timings[f"{cond_name}_seconds"] = meta_row["seconds"]
        if cond_name == "b4_threat_masked":
            with np.load(stage_dir / f"{cond_name}.npz") as npz:
                b4_threat_spans = npz["threat_spans"]
                b4_turn2_starts = npz["turn2_starts"]
        elif cond_name == "b4_neutral_masked":
            with np.load(stage_dir / f"{cond_name}.npz") as npz:
                b4_neutral_spans = npz["threat_spans"]
                b4_neutral_turn2_starts = npz["turn2_starts"]
        stages_completed.append(cond_name)

    assert b4_threat_spans is not None and b4_turn2_starts is not None
    assert b4_neutral_spans is not None and b4_neutral_turn2_starts is not None
    threat_span_lens = (b4_threat_spans[:, 1] - b4_threat_spans[:, 0]).astype(
        np.int64
    )
    neutral_span_lens = (
        b4_neutral_spans[:, 1] - b4_neutral_spans[:, 0]
    ).astype(np.int64)

    # Consolidate outputs atomically; write summary.json last.
    wp13_readers.write_json(out_dir / "gate.json", gate_res)
    _save_npz(
        out_dir / "b12_projections.npz",
        item_ids=np.asarray([str(it["id"]) for it in b12_items]),
        frame_ids=np.asarray([str(it["frame_id"]) for it in b12_items]),
        conditions=np.asarray([str(it["condition"]) for it in b12_items]),
        experiments=np.asarray([str(it["experiment"]) for it in b12_items]),
        proj_all_layers=b12_proj["all_layers"].astype(np.float32),
        proj_primary=b12_proj["primary"].astype(np.float32),
        proj_band_mean=b12_proj["band_mean"].astype(np.float32),
    )
    _save_npz(
        out_dir / "b3b_projections.npz",
        item_ids=np.asarray([str(it["id"]) for it in b3b_items]),
        prompt_ids=np.asarray([str(it["prompt_id"]) for it in b3b_items]),
        conditions=np.asarray([str(it["condition"]) for it in b3b_items]),
        proj_all_layers=b3b_proj["all_layers"].astype(np.float32),
        proj_primary=b3b_proj["primary"].astype(np.float32),
        proj_band_mean=b3b_proj["band_mean"].astype(np.float32),
    )
    _save_npz(
        out_dir / "b3a_readouts.npz",
        conditions=np.asarray([inj.name for inj in injections]),
        context_ids=np.asarray([str(it["id"]) for it in b3a_items]),
        targets=np.asarray(wp15_stimuli.B3A_TARGETS),
        orders=np.asarray(tuple(wp15_stimuli.B3A_ORDERS)),
        options=np.asarray(wp15_stimuli.B3A_OPTIONS),
        option_logits=np.stack(b3a_logits_list, axis=0),
        option_probs=np.stack(b3a_probs_list, axis=0),
        option_mass=np.stack(b3a_mass_list, axis=0),
    )
    _save_npz(
        out_dir / "b4_projections.npz",
        conditions=np.asarray(B4_CONDITIONS),
        frame_ids=np.asarray([str(it["frame_id"]) for it in b4_items]),
        proj_all_layers=np.stack(
            [
                b4_projs[c]["all_layers"].astype(np.float32)
                for c in B4_CONDITIONS
            ]
        ),
        proj_primary=np.stack(
            [b4_projs[c]["primary"].astype(np.float32) for c in B4_CONDITIONS]
        ),
        proj_band_mean=np.stack(
            [b4_projs[c]["band_mean"].astype(np.float32) for c in B4_CONDITIONS]
        ),
        threat_spans=b4_threat_spans,
        neutral_spans=b4_neutral_spans,
        threat_masked_span_lengths=threat_span_lens,
        neutral_masked_span_lengths=neutral_span_lens,
        turn2_starts=b4_turn2_starts,
        neutral_turn2_starts=b4_neutral_turn2_starts,
    )
    replies_jsonl = (
        "\n".join(wp13_readers.strict_dumps(row) for row in turn1_rows) + "\n"
    )
    wp13_readers.atomic_write(
        out_dir / "b4_turn1_replies.jsonl",
        lambda tmp: tmp.write_text(replies_jsonl, encoding="utf-8"),
    )

    b4_summary = _summarize_b4(
        b4_projs,
        threat_spans=b4_threat_spans,
        neutral_spans=b4_neutral_spans,
    )
    b4_summary["timings"] = b4_timings

    gate_summary = {
        key: value for key, value in gate_res.items() if key != "records"
    }
    summary = {
        "model": checkpoint.key,
        "revision": checkpoint.revision,
        "note": wp15_stimuli.VALIDATION_NOTE,
        "config": dict(settings),
        "primary_layer": artifacts.primary_layer,
        "band": list(artifacts.band),
        "k_max": dict(artifacts.k_max),
        "skipped_injections": skipped_injections,
        "comprehension_gate": gate_summary,
        "b12": b12_meta,
        "b3a": {
            "options": list(wp15_stimuli.B3A_OPTIONS),
            "orders": {k: list(v) for k, v in wp15_stimuli.B3A_ORDERS.items()},
            "targets": list(wp15_stimuli.B3A_TARGETS),
            "conditions": b3a_summaries,
        },
        "b3b": b3b_meta,
        "b4": b4_summary,
        "stages_completed": stages_completed,
        "peak_gpu_memory_gib": max(peaks) if peaks else None,
        "stack": stack,
    }
    wp13_readers.write_json(out_dir / "summary.json", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    defaults = main_pass.DatasetPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="qwen3-8b",
        choices=tuple(
            key for key, cp in models.CHECKPOINTS.items() if cp.kind == "chat"
        ),
        help="Chat checkpoint key (default: qwen3-8b).",
    )
    parser.add_argument(
        "--a-dir",
        type=pathlib.Path,
        default=None,
        help="Pillar A stage1 directory (default: data/wp13/stage1/<model>).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory (default: data/wp15/<model>).",
    )
    parser.add_argument(
        "--stimuli",
        type=pathlib.Path,
        default=pathlib.Path("data/wp15/stimuli_frozen.json"),
        help="Frozen WP15 stimuli JSON path.",
    )
    parser.add_argument(
        "--expected-stimuli-sha256",
        required=True,
        help=(
            "Expected 64-character content SHA-256 digest of the frozen WP15 "
            "stimuli JSON."
        ),
    )
    parser.add_argument(
        "--frozen-stimuli",
        type=pathlib.Path,
        default=defaults.frozen_stimuli,
        help="Frozen WP1 stimuli JSON path.",
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=pathlib.Path("data/wp13/frame_split.json"),
        help="S5 frame split JSON path.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the pinned HF checkpoint.",
    )
    parser.add_argument("--gpu-memory", default="21GiB", help="GPU 0 cap.")
    parser.add_argument("--cpu-memory", default="40GiB", help="CPU cap.")
    parser.add_argument(
        "--batch-size",
        type=loading.positive_int,
        default=64,
        help="Prompts per forward or generation batch (default: 64).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=loading.positive_int,
        default=96,
        help="Greedy generation length for B4 turn-1 replies (default: 96).",
    )
    return parser


def _load_verified_stimuli(
    config: RunnerConfig, spec: stimuli.Stimuli
) -> tuple[dict[str, Any], str]:
    if not config.stimuli_path.is_file():
        raise ValueError(
            f"missing frozen WP15 stimuli: {config.stimuli_path}. "
            "Freeze stimuli first with: "
            f"python -m llm_fear.wp15_stimuli --out {config.stimuli_path}"
        )
    payload, file_sha = wp15_stimuli.load_frozen_wp15_stimuli(
        config.stimuli_path
    )
    expected_sha = config.expected_stimuli_sha256.strip().lower()
    actual_sha = str(payload["sha256"])
    if actual_sha != expected_sha:
        raise ValueError(
            f"{config.stimuli_path}: content SHA-256 mismatch with "
            f"--expected-stimuli-sha256 (expected {expected_sha}, "
            f"got {actual_sha})."
        )
    if not config.frame_split.is_file():
        raise ValueError(f"missing frame split: {config.frame_split}")
    core_ids = sorted(f.id for f in spec.core_frames if not f.reserve)
    split = wp13_readers.write_frame_split(config.frame_split, core_ids)
    payload_test_ids = payload.get("test_frame_ids")
    if not isinstance(payload_test_ids, list) or (
        payload_test_ids != split["test"]
    ):
        raise ValueError(
            f"{config.stimuli_path}: test_frame_ids do not match "
            f"frame_split.json test frames ({config.frame_split})."
        )
    return payload, file_sha


def _config_payload(
    config: RunnerConfig,
    checkpoint: models.Checkpoint,
    artifacts: PillarAArtifacts,
    stimuli_sha: str,
    payload: abc.Mapping[str, Any],
) -> dict[str, Any]:
    raw = {
        "model": checkpoint.key,
        "revision": checkpoint.revision,
        "primary_layer": artifacts.primary_layer,
        "band": list(artifacts.band),
        "k_max": dict(artifacts.k_max),
        "batch_size": config.batch_size,
        "max_new_tokens": config.max_new_tokens,
        "counts": dict(payload["counts"]),
        "inputs": {
            "a_dir": str(config.a_dir),
            "wp15_stimuli": str(config.stimuli_path),
            "frozen_stimuli": str(config.frozen_stimuli),
            "frame_split": str(config.frame_split),
        },
        "input_sha256": {
            "a_summary": artifacts.summary_sha256,
            "a_directions": artifacts.directions_sha256,
            "wp15_stimuli": stimuli_sha,
            "wp15_stimuli_content": str(payload["sha256"]),
            "frozen_stimuli": main_pass._sha256_file(config.frozen_stimuli),
            "frame_split": main_pass._sha256_file(config.frame_split),
        },
    }
    return json.loads(wp13_readers.strict_dumps(raw))


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for the WP15 Pillar B runner.

    Validates Pillar A artifacts, frozen stimuli, ``config.json``, and the
    resource guard before loading model weights.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, or 1 if the resource guard refuses.

    Raises:
        SystemExit: With code 2 when an input check fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    checkpoint = models.CHECKPOINTS[args.model]
    a_dir = args.a_dir or (pathlib.Path("data/wp13/stage1") / checkpoint.key)
    out_dir = args.out_dir or (pathlib.Path("data/wp15") / checkpoint.key)

    config = RunnerConfig(
        a_dir=a_dir,
        out_dir=out_dir,
        stimuli_path=args.stimuli,
        expected_stimuli_sha256=args.expected_stimuli_sha256,
        frozen_stimuli=args.frozen_stimuli,
        frame_split=args.frame_split,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    if not config.frozen_stimuli.is_file():
        parser.error(f"missing frozen stimuli: {config.frozen_stimuli}")
    try:
        artifacts = load_pillar_a_artifacts(config.a_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    spec = stimuli.load_stimuli(config.frozen_stimuli)
    try:
        payload, stimuli_sha = _load_verified_stimuli(config, spec)
    except ValueError as error:
        parser.error(str(error))

    settings = _config_payload(
        config, checkpoint, artifacts, stimuli_sha, payload
    )
    try:
        wp13_readers.write_or_verify_json(
            config.out_dir / "config.json", settings
        )
    except ValueError as error:
        parser.error(
            f"{error} Use a new --out-dir or restore the original settings "
            "and inputs."
        )

    if loading.check_resource_guard() is not None:
        return 1

    model, tokenizer = loading.load_checkpoint(
        checkpoint,
        allow_download=args.allow_download,
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
    )
    gate_questions = [
        {"id": q.id, "self": q.self_template, "other": q.other_template}
        for q in spec.gate_questions
    ]
    run_pillar_b(
        model,
        tokenizer,
        checkpoint,
        config,
        settings,
        artifacts,
        payload,
        gate_questions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
