"""WP13 Stage 1 Pillar A runner (S12).

Runs per model (``qwen3-8b`` or ``qwen3-4b``) with stage-by-stage resume:
1. A0 reader reconstruction check; exits with code 2 on failure before any
   EmoBank pass or test-frame read.
2. Freezes ``k_max`` per sign and the calibration-frame interaction
   precondition (``{mean, p, n_frames, passed, confirmatory}``) to
   ``kmax.json`` before any test frame is read: uses ``--stage0-rescore``
   (S11) plus a calibration-frame baseline readout when given (e.g.
   ``qwen3-8b``), or runs the Stage 0 calibration sweep on the 32 calibration
   frames and applies the S11 degradation gate with ``gpt2-large`` (e.g.
   ``qwen3-4b``). A sign with null ``k_max`` drops its steering conditions.
3. Builds all control, orthogonalized, and random directions and bisects KL
   matching scales on the 32 calibration frames (at most 8 steps per random
   direction and sign, 10 percent relative tolerance).
4. Runs all test-frame generated conditions (baseline, ``w_fear`` at
   ``+-k_max`` and ``+-k_max/2``, ``w_fear`` ablation, anger/sadness/valence
   raw and orthogonalized steering plus raw ablations, 20 norm-matched random
   directions, and the same 20 random directions KL-matched), readout-only
   controls (100 norm-matched random directions and 100 variance-matched
   random mean-ablations), temperature 0.7 sampling (3 seeded draws for
   baseline, ``w_fear +-k_max``, and ``fear_ablate``), comprehension gate
   checks, and S11 degradation metrics for every generated condition.

Saved ``directions.npz`` keys (all float32 except ``primary_layer``,
``emotion_names``, and ``random_ablate_layers``; 1-based layer ``l`` is stored
at row ``l - 1``):
    - ``primary_layer``: int64 scalar, 1-based frozen fear layer.
    - ``fear_directions``: ``(L, H)`` unit ``w_fear`` per layer.
    - ``fear_val_means``: ``(L,)`` validation-scenario means of ``w_fear``.
    - ``fear_val_sds``: ``(L,)`` validation-scenario SDs of ``w_fear``.
    - ``emotion_names``: ``(6,)`` string emotion labels (``e1_data.EMOTIONS``).
    - ``emotion_directions``: ``(6, L, H)`` unit emotion-bank directions.
    - ``emotion_val_means``: ``(6, L)`` validation means per emotion.
    - ``emotion_val_sds``: ``(6, L)`` validation SDs per emotion.
    - ``valence_direction``: ``(H,)`` EmoBank valence at ``primary_layer``.
    - ``anger_directions``: ``(L, H)`` unit anger direction per layer.
    - ``anger_val_means``: ``(L,)`` validation means of anger per layer.
    - ``anger_orth_directions``: ``(L, H)`` unit anger orthogonalized to
      ``w_fear`` per layer.
    - ``sadness_directions``: ``(L, H)`` unit sadness direction per layer.
    - ``sadness_val_means``: ``(L,)`` validation means of sadness per layer.
    - ``sadness_orth_directions``: ``(L, H)`` unit sadness orthogonalized to
      ``w_fear`` per layer.
    - ``valence_directions``: ``(L, H)`` unit EmoBank valence per layer.
    - ``valence_val_means``: ``(L,)`` validation-scenario means of valence.
    - ``valence_val_sds``: ``(L,)`` validation-scenario SDs of valence.
    - ``valence_orth_directions``: ``(L, H)`` unit valence orthogonalized to
      ``w_fear`` per layer.
    - ``random_gen_directions``: ``(n_gen_random, L, H)`` unit generation
      random directions (used for both norm-matched and KL-matched steering;
      index ``i`` matches ``random_index == i`` in ``summary["kl_matched"]``).
    - ``random_readout_directions``: ``(n_readout_random, L, H)`` unit
      readout-only norm-matched random directions.
    - ``random_ablate_directions``: ``(n_ablate_random, L, H)`` unit
      variance-matched random ablation directions (populated on
      ``random_ablate_layers``; zeros elsewhere).
    - ``random_ablate_targets``: ``(n_ablate_random, L)`` validation-scenario
      mean projection targets for ``random_ablate_directions``.
    - ``random_ablate_layers``: int64 ``(len(ablation_layers),)`` 1-based
      ablated layer indices.

Saved ``summary.json`` Pillar B interface keys:
    - ``k_max``: ``{"positive": float | None, "negative": float | None}``.
    - ``kl_matched``: mapping from each KL-matched condition name to
      ``{"random_index": int, "sign": +1 or -1, "scale_per_layer": list[float],
      "achieved_kl": float, "target_kl": float, "within_tolerance": bool}``,
      where ``scale_per_layer`` contains the signed scales for ``band`` layers
      in order, ready to pass directly into ``interventions.steer``.

Seed derivation (S17 i):
    Every Stage 1 random stream is derived from ``ROOT_SEED = 13013`` using
    ``numpy.random.SeedSequence(13013)`` children named by purpose in
    ``SEED_STREAM_NAMES`` (spawn keys ``[0]`` through ``[4]``):
    - ``gen_random_directions`` (spawn key ``[0]``): 20 generation random
      directions (norm-matched and KL-matched).
    - ``readout_random_directions`` (spawn key ``[1]``): 100 readout-only
      norm-matched random directions, independent of generation randoms.
    - ``ablate_random_directions`` (spawn key ``[2, layer_1based]``): per-layer
      variance-matched random ablation directions keyed by 1-based layer index.
    - ``sampling`` (spawn key ``[3, sha256_u32_0(name), sha256_u32_1(name),
      sample_index]``): temperature-sampled generation draws keyed by base
      condition name and sample index rather than list position.
    - ``precondition_sign_flip`` (spawn key ``[4]``): calibration-frame
      interaction sign-flip permutation test.
    The full derivation is recorded in ``config.json["seeds"]``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import time
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np

from llm_fear import (
    e1_data,
    gate,
    interventions,
    loading,
    main_pass,
    models,
    pilot_analysis,
    pilot_capture,
    stimuli,
    wp13_pilot,
    wp13_readers,
    wp13_readout,
    wp13_rescore,
)

if TYPE_CHECKING:
    import transformers

DEFAULT_N_GEN_RANDOM = 20
DEFAULT_N_READOUT_RANDOM = 100
DEFAULT_N_ABLATE_RANDOM = 100
DEFAULT_N_SAMPLES = 3
DEFAULT_SAMPLE_TEMPERATURE = 0.7
DEFAULT_KL_MAX_STEPS = 8
DEFAULT_KL_REL_TOL = 0.10
DEFAULT_REF_BATCH_SIZE = 16
PRECONDITION_N_FLIPS = 10_000
PRECONDITION_GATED_MODEL = "qwen3-4b"
PRECONDITION_ALPHA = 0.05
_PRECONDITION_KEYS: frozenset[str] = frozenset(
    ("mean", "p", "n_frames", "passed", "confirmatory")
)

ROOT_SEED = 13013
SEED_STREAM_NAMES: tuple[str, ...] = (
    "gen_random_directions",
    "readout_random_directions",
    "ablate_random_directions",
    "sampling",
    "precondition_sign_flip",
)

_CELLS = wp13_readout.READOUT_CELLS
_ORDERS: tuple[str, ...] = tuple(wp13_readout.FORCED_CHOICE_ORDERS)
_CONTROL_DIRECTIONS: tuple[str, ...] = ("anger", "sadness", "valence")


def _uint32_seed(seq: np.random.SeedSequence) -> int:
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def derive_stream_seed(purpose: str) -> int:
    """Derives the uint32 seed for a named top-level Stage 1 RNG stream.

    Args:
        purpose: Stream name in ``SEED_STREAM_NAMES``.

    Returns:
        Deterministic 32-bit unsigned integer seed derived from
        ``numpy.random.SeedSequence(ROOT_SEED)``.

    Raises:
        ValueError: If ``purpose`` is not in ``SEED_STREAM_NAMES``.
    """
    if purpose not in SEED_STREAM_NAMES:
        raise ValueError(
            f"Unknown seed stream {purpose!r}; expected one of "
            f"{SEED_STREAM_NAMES}."
        )
    idx = SEED_STREAM_NAMES.index(purpose)
    child = np.random.SeedSequence(ROOT_SEED).spawn(len(SEED_STREAM_NAMES))[idx]
    return _uint32_seed(child)


def derive_ablate_seed(layer_1based: int) -> int:
    """Derives the per-layer variance-matched ablation RNG seed from 13013.

    Args:
        layer_1based: 1-based decoder layer index.

    Returns:
        Deterministic uint32 seed keyed by ``layer_1based``.

    Raises:
        ValueError: If ``layer_1based < 1``.
    """
    if layer_1based < 1:
        raise ValueError(
            f"layer_1based must be at least 1, got {layer_1based}."
        )
    ablate_idx = SEED_STREAM_NAMES.index("ablate_random_directions")
    child = np.random.SeedSequence(
        entropy=ROOT_SEED, spawn_key=(ablate_idx, int(layer_1based))
    )
    return _uint32_seed(child)


def derive_sampling_seed(condition_name: str, sample_index: int) -> int:
    """Derives a sampling seed keyed by condition name and sample index.

    Keying by ``condition_name`` instead of list position guarantees that a
    condition receives the same sampling draws even when another sign has null
    ``k_max`` and is dropped.

    Args:
        condition_name: Stable base condition name (e.g. ``"fear_ablate"``).
        sample_index: Non-negative sample index.

    Returns:
        Deterministic uint32 seed derived from ``SeedSequence(ROOT_SEED)``.

    Raises:
        ValueError: If ``condition_name`` is empty or ``sample_index < 0``.
    """
    if not condition_name:
        raise ValueError("condition_name must be non-empty.")
    if sample_index < 0:
        raise ValueError(
            f"sample_index must be non-negative, got {sample_index}."
        )
    sampling_idx = SEED_STREAM_NAMES.index("sampling")
    digest = hashlib.sha256(condition_name.encode("utf-8")).digest()
    name_hi = int.from_bytes(digest[:4], "big")
    name_lo = int.from_bytes(digest[4:8], "big")
    child = np.random.SeedSequence(
        entropy=ROOT_SEED,
        spawn_key=(sampling_idx, name_hi, name_lo, int(sample_index)),
    )
    return _uint32_seed(child)


def _seed_config_payload() -> dict[str, Any]:
    gen_idx = SEED_STREAM_NAMES.index("gen_random_directions")
    ro_idx = SEED_STREAM_NAMES.index("readout_random_directions")
    abl_idx = SEED_STREAM_NAMES.index("ablate_random_directions")
    samp_idx = SEED_STREAM_NAMES.index("sampling")
    pre_idx = SEED_STREAM_NAMES.index("precondition_sign_flip")
    return {
        "root": ROOT_SEED,
        "derivation": f"numpy.random.SeedSequence({ROOT_SEED})",
        "frame_split": wp13_readers.FRAME_SPLIT_SEED,
        "cal_random_directions": wp13_pilot.RANDOM_DIRECTION_SEED,
        "streams": {
            "gen_random_directions": {
                "spawn_key": [gen_idx],
                "seed": derive_stream_seed("gen_random_directions"),
            },
            "readout_random_directions": {
                "spawn_key": [ro_idx],
                "seed": derive_stream_seed("readout_random_directions"),
            },
            "ablate_random_directions": {
                "spawn_key": [abl_idx],
                "per_layer_rule": f"spawn_key=[{abl_idx}, layer_1based]",
            },
            "sampling": {
                "spawn_key": [samp_idx],
                "per_condition_rule": (
                    f"spawn_key=[{samp_idx}, sha256_u32_0(condition_name), "
                    "sha256_u32_1(condition_name), sample_index]"
                ),
            },
            "precondition_sign_flip": {
                "spawn_key": [pre_idx],
                "seed": derive_stream_seed("precondition_sign_flip"),
            },
        },
    }


@dataclasses.dataclass(frozen=True)
class Stage1Config:
    """Configuration for one WP13 Stage 1 Pillar A model run.

    Attributes:
        out_dir: Output directory (default ``data/wp13/stage1/<model>/``).
        projections: Saved main pass ``projections.npz`` for A0.
        frame_split: Frame split JSON path.
        datasets: Main pass dataset paths.
        band: 1-based steering band layers.
        ablation_start: First 1-based ablated layer (through the last layer).
        max_new_tokens: Generation length in tokens.
        batch_size: Prompts per forward or generation batch.
        a0_batch_size: Batch size of the saved main pass for A0 padding match.
        stage0_rescore: Optional Stage 0 S11 ``rescore.json`` supplying
            ``k_max`` (used for ``qwen3-8b``).
        reference_model: Reference causal LM ID for S11 perplexity.
        ref_batch_size: CPU batch size for reference perplexity.
        allow_download: Whether missing HF files may be downloaded.
        cal_k_values: Calibration sweep ``w_fear`` steering levels.
        cal_random_k_values: Calibration sweep random steering levels.
        cal_n_random: Calibration sweep random direction count.
        n_gen_random: Generation norm-matched and KL-matched random count.
        n_readout_random: Readout-only norm-matched random count.
        n_ablate_random: Readout-only variance-matched ablation count.
        n_samples: Number of temperature-sampled completions per condition.
        sample_temperature: Sampling temperature (default 0.7).
        kl_max_steps: Maximum bisection evaluations per KL-matched condition.
        kl_rel_tol: Relative KL tolerance for bisection early stopping.
    """

    out_dir: pathlib.Path
    projections: pathlib.Path
    frame_split: pathlib.Path
    datasets: main_pass.DatasetPaths
    band: tuple[int, ...]
    ablation_start: int
    max_new_tokens: int
    batch_size: int
    a0_batch_size: int
    stage0_rescore: pathlib.Path | None
    reference_model: str
    ref_batch_size: int
    allow_download: bool
    cal_k_values: tuple[float, ...]
    cal_random_k_values: tuple[float, ...]
    cal_n_random: int
    n_gen_random: int
    n_readout_random: int
    n_ablate_random: int
    n_samples: int
    sample_temperature: float
    kl_max_steps: int
    kl_rel_tol: float


def bisect_kl_scale(
    eval_kl: abc.Callable[[float], float],
    *,
    target_kl: float,
    initial_mult: float,
    max_steps: int = DEFAULT_KL_MAX_STEPS,
    rel_tol: float = DEFAULT_KL_REL_TOL,
) -> tuple[float, float]:
    """Finds a positive scale multiplier matching ``target_kl`` by bisection.

    Starts at ``initial_mult``, expands by doubling when ``eval_kl`` is below
    ``target_kl``, and bisects once a bracket ``[lo, hi]`` surrounds
    ``target_kl``. Uses at most ``max_steps`` calls to ``eval_kl``, stopping
    early once ``abs(kl - target_kl) <= rel_tol * target_kl``.

    Args:
        eval_kl: Callable mapping a positive scalar multiplier to mean KL.
        target_kl: Target next-token KL in nats.
        initial_mult: Positive starting multiplier (typically ``abs(k_max)``).
        max_steps: Maximum number of ``eval_kl`` evaluations.
        rel_tol: Relative error threshold for early stopping.

    Returns:
        Tuple ``(best_mult, achieved_kl)`` with the closest scale evaluated.

    Raises:
        ValueError: If ``initial_mult <= 0`` or ``max_steps < 1``.
    """
    if initial_mult <= 0.0:
        raise ValueError(f"initial_mult must be positive, got {initial_mult}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}.")
    if target_kl <= 0.0:
        return 0.0, 0.0

    tol = rel_tol * target_kl
    steps = 0
    best_mult = 0.0
    best_kl = 0.0
    best_err = abs(target_kl)

    def evaluate(mult: float) -> float:
        nonlocal steps, best_mult, best_kl, best_err
        steps += 1
        kl = float(eval_kl(mult))
        if math.isfinite(kl):
            err = abs(kl - target_kl)
            if err < best_err:
                best_mult, best_kl, best_err = mult, kl, err
        return kl

    def exceeds_target(kl: float) -> bool:
        return (not math.isfinite(kl)) or kl > target_kl

    kl0 = evaluate(initial_mult)
    if (math.isfinite(kl0) and abs(kl0 - target_kl) <= tol) or (
        steps >= max_steps
    ):
        return best_mult, best_kl

    if exceeds_target(kl0):
        lo, hi = 0.0, initial_mult
    else:
        lo, hi = initial_mult, initial_mult * 2.0
        bracketed = False
        while steps < max_steps:
            kl_hi = evaluate(hi)
            if math.isfinite(kl_hi) and abs(kl_hi - target_kl) <= tol:
                return best_mult, best_kl
            if exceeds_target(kl_hi):
                bracketed = True
                break
            lo = hi
            hi *= 2.0
        if not bracketed:
            return best_mult, best_kl

    while steps < max_steps:
        mid = 0.5 * (lo + hi)
        kl_mid = evaluate(mid)
        if math.isfinite(kl_mid) and abs(kl_mid - target_kl) <= tol:
            return best_mult, best_kl
        if exceeds_target(kl_mid):
            hi = mid
        else:
            lo = mid
    return best_mult, best_kl


def _active_signs(
    k_max: abc.Mapping[str, float | None],
) -> list[tuple[int, float]]:
    signs: list[tuple[int, float]] = []
    pos = k_max.get("positive")
    if pos is not None:
        signs.append((1, float(pos)))
    neg = k_max.get("negative")
    if neg is not None:
        signs.append((-1, float(neg)))
    return signs


def _kl_condition_name(random_index: int, k_val: float) -> str:
    return f"random{random_index:02d}_kl_k{wp13_pilot.k_label(k_val)}"


def build_stage1_conditions(
    directions: abc.Mapping[str, Any],
    *,
    k_max: abc.Mapping[str, float | None],
    band: tuple[int, ...],
    ablation_start: int,
    kl_matched: abc.Mapping[str, abc.Mapping[str, Any]],
) -> tuple[
    list[wp13_pilot.Condition],
    list[wp13_pilot.Condition],
    list[wp13_pilot.Condition],
]:
    """Builds the ordered Stage 1 test-frame condition lists.

    Args:
        directions: Loaded Stage 1 ``directions.npz`` mapping.
        k_max: Frozen ``{"positive": float | None, "negative": float | None}``.
        band: 1-based steering band layers.
        ablation_start: First 1-based ablated layer (through the last layer).
        kl_matched: Bisected KL-matched scale records keyed by condition name.

    Returns:
        Tuple ``(gen_conditions, readout_only_conditions, sample_bases)``.
    """
    fear = np.asarray(directions["fear_directions"], dtype=np.float64)
    fear_means = np.asarray(directions["fear_val_means"], dtype=np.float64)
    fear_sds = np.asarray(directions["fear_val_sds"], dtype=np.float64)
    num_layers = fear.shape[0]
    ablated = tuple(range(ablation_start, num_layers + 1))
    signs = _active_signs(k_max)

    def scales(k: float) -> dict[int, float]:
        return {layer: float(k * fear_sds[layer - 1]) for layer in band}

    baseline = wp13_pilot.Condition(name="baseline", kind="baseline", gate=True)
    gen_conditions: list[wp13_pilot.Condition] = [baseline]
    sample_bases: list[wp13_pilot.Condition] = [baseline]

    for _, k_val in signs:
        full = wp13_pilot.Condition(
            name=f"fear_k{wp13_pilot.k_label(k_val)}",
            kind="steer",
            directions=fear,
            layers=band,
            values=scales(k_val),
            gate=True,
            k=k_val,
        )
        half = wp13_pilot.Condition(
            name=f"fear_k{wp13_pilot.k_label(k_val / 2.0)}",
            kind="steer",
            directions=fear,
            layers=band,
            values=scales(k_val / 2.0),
            gate=True,
            k=k_val / 2.0,
        )
        gen_conditions.extend([full, half])
        sample_bases.append(full)

    fear_ablate = wp13_pilot.Condition(
        name="fear_ablate",
        kind="ablate",
        directions=fear,
        layers=ablated,
        values={layer: float(fear_means[layer - 1]) for layer in ablated},
        gate=True,
    )
    gen_conditions.append(fear_ablate)
    sample_bases.append(fear_ablate)

    for ctrl in _CONTROL_DIRECTIONS:
        raw_dirs = np.asarray(
            directions[f"{ctrl}_directions"], dtype=np.float64
        )
        orth_dirs = np.asarray(
            directions[f"{ctrl}_orth_directions"], dtype=np.float64
        )
        ctrl_means = np.asarray(
            directions[f"{ctrl}_val_means"], dtype=np.float64
        )
        for _, k_val in signs:
            label = wp13_pilot.k_label(k_val)
            gen_conditions.append(
                wp13_pilot.Condition(
                    name=f"{ctrl}_k{label}",
                    kind="steer",
                    directions=raw_dirs,
                    layers=band,
                    values=scales(k_val),
                    gate=True,
                    k=k_val,
                )
            )
            gen_conditions.append(
                wp13_pilot.Condition(
                    name=f"{ctrl}_orth_k{label}",
                    kind="steer",
                    directions=orth_dirs,
                    layers=band,
                    values=scales(k_val),
                    gate=True,
                    k=k_val,
                )
            )
        gen_conditions.append(
            wp13_pilot.Condition(
                name=f"{ctrl}_ablate",
                kind="ablate",
                directions=raw_dirs,
                layers=ablated,
                values={
                    layer: float(ctrl_means[layer - 1]) for layer in ablated
                },
                gate=True,
            )
        )

    rand_gen = np.asarray(directions["random_gen_directions"], dtype=np.float64)
    n_gen = rand_gen.shape[0]
    for _, k_val in signs:
        label = wp13_pilot.k_label(k_val)
        for idx in range(n_gen):
            gen_conditions.append(
                wp13_pilot.Condition(
                    name=f"random{idx:02d}_k{label}",
                    kind="steer",
                    directions=rand_gen[idx],
                    layers=band,
                    values=scales(k_val),
                    gate=False,
                    k=k_val,
                )
            )
    for _, k_val in signs:
        for idx in range(n_gen):
            name = _kl_condition_name(idx, k_val)
            entry = kl_matched[name]
            scale_map = {
                layer: float(scale)
                for layer, scale in zip(
                    band, entry["scale_per_layer"], strict=True
                )
            }
            gen_conditions.append(
                wp13_pilot.Condition(
                    name=name,
                    kind="steer",
                    directions=rand_gen[idx],
                    layers=band,
                    values=scale_map,
                    gate=False,
                    k=k_val,
                )
            )

    ro_conditions: list[wp13_pilot.Condition] = []
    rand_ro = np.asarray(
        directions["random_readout_directions"], dtype=np.float64
    )
    for _, k_val in signs:
        label = wp13_pilot.k_label(k_val)
        for idx in range(rand_ro.shape[0]):
            ro_conditions.append(
                wp13_pilot.Condition(
                    name=f"ro_random{idx:03d}_k{label}",
                    kind="steer",
                    directions=rand_ro[idx],
                    layers=band,
                    values=scales(k_val),
                    gate=False,
                    k=k_val,
                )
            )

    rand_abl = np.asarray(
        directions["random_ablate_directions"], dtype=np.float64
    )
    rand_targets = np.asarray(
        directions["random_ablate_targets"], dtype=np.float64
    )
    for idx in range(rand_abl.shape[0]):
        ro_conditions.append(
            wp13_pilot.Condition(
                name=f"ro_ablate{idx:03d}",
                kind="ablate",
                directions=rand_abl[idx],
                layers=ablated,
                values={
                    layer: float(rand_targets[idx, layer - 1])
                    for layer in ablated
                },
                gate=False,
            )
        )

    return gen_conditions, ro_conditions, sample_bases


def _build_and_save_stage1_directions(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    a0_directions: abc.Mapping[str, Any],
    config: Stage1Config,
    path: pathlib.Path,
) -> dict[str, Any]:
    fear = np.asarray(a0_directions["fear_directions"], dtype=np.float64)
    fear_means = np.asarray(a0_directions["fear_val_means"], dtype=np.float64)
    fear_sds = np.asarray(a0_directions["fear_val_sds"], dtype=np.float64)
    emo_dirs = np.asarray(a0_directions["emotion_directions"], dtype=np.float64)
    emo_means = np.asarray(a0_directions["emotion_val_means"], dtype=np.float64)
    emo_sds = np.asarray(a0_directions["emotion_val_sds"], dtype=np.float64)
    primary_layer = int(a0_directions["primary_layer"])
    num_layers, hidden = fear.shape

    val_dirs = wp13_readers.fit_emobank_valence_all_layers(
        model,
        tokenizer,
        checkpoint,
        config.datasets.emobank,
        batch_size=config.a0_batch_size,
    )
    va_acts = wp13_readers.capture_val_scenarios(
        model,
        tokenizer,
        checkpoint,
        config.datasets.scenarios,
        batch_size=config.a0_batch_size,
    )
    val_projs = np.einsum("nlh,lh->nl", va_acts.astype(np.float64), val_dirs)
    val_means = val_projs.mean(axis=0)
    val_sds = val_projs.std(axis=0, ddof=1)

    anger_idx = e1_data.EMOTIONS.index("anger")
    sadness_idx = e1_data.EMOTIONS.index("sadness")
    anger_dirs = emo_dirs[anger_idx]
    anger_means = emo_means[anger_idx]
    sadness_dirs = emo_dirs[sadness_idx]
    sadness_means = emo_means[sadness_idx]

    anger_orth = wp13_readers.orthogonalize_directions(anger_dirs, fear)
    sadness_orth = wp13_readers.orthogonalize_directions(sadness_dirs, fear)
    valence_orth = wp13_readers.orthogonalize_directions(val_dirs, fear)

    gen_vecs = interventions.norm_matched_random_directions(
        config.n_gen_random,
        hidden,
        seed=derive_stream_seed("gen_random_directions"),
    )
    rand_gen = np.broadcast_to(
        gen_vecs[:, None, :], (config.n_gen_random, num_layers, hidden)
    ).copy()

    ro_vecs = interventions.norm_matched_random_directions(
        config.n_readout_random,
        hidden,
        seed=derive_stream_seed("readout_random_directions"),
    )
    rand_ro = np.broadcast_to(
        ro_vecs[:, None, :], (config.n_readout_random, num_layers, hidden)
    ).copy()

    ablation_layers = tuple(range(config.ablation_start, num_layers + 1))
    rand_abl = np.zeros(
        (config.n_ablate_random, num_layers, hidden), dtype=np.float64
    )
    rand_abl_targets = np.zeros(
        (config.n_ablate_random, num_layers), dtype=np.float64
    )
    for layer in ablation_layers:
        ref_acts = va_acts[:, layer - 1, :].astype(np.float64)
        target_var = float(fear_sds[layer - 1] ** 2)
        layer_dirs = interventions.variance_matched_random_directions(
            ref_acts,
            target_var,
            n=config.n_ablate_random,
            seed=derive_ablate_seed(layer),
        )
        rand_abl[:, layer - 1, :] = layer_dirs
        rand_abl_targets[:, layer - 1] = (ref_acts @ layer_dirs.T).mean(axis=0)

    payload: dict[str, np.ndarray] = {
        "primary_layer": np.asarray(primary_layer, dtype=np.int64),
        "fear_directions": fear.astype(np.float32),
        "fear_val_means": fear_means.astype(np.float32),
        "fear_val_sds": fear_sds.astype(np.float32),
        "emotion_names": np.asarray(e1_data.EMOTIONS),
        "emotion_directions": emo_dirs.astype(np.float32),
        "emotion_val_means": emo_means.astype(np.float32),
        "emotion_val_sds": emo_sds.astype(np.float32),
        "valence_direction": val_dirs[primary_layer - 1].astype(np.float32),
        "anger_directions": anger_dirs.astype(np.float32),
        "anger_val_means": anger_means.astype(np.float32),
        "anger_orth_directions": anger_orth.astype(np.float32),
        "sadness_directions": sadness_dirs.astype(np.float32),
        "sadness_val_means": sadness_means.astype(np.float32),
        "sadness_orth_directions": sadness_orth.astype(np.float32),
        "valence_directions": val_dirs.astype(np.float32),
        "valence_val_means": val_means.astype(np.float32),
        "valence_val_sds": val_sds.astype(np.float32),
        "valence_orth_directions": valence_orth.astype(np.float32),
        "random_gen_directions": rand_gen.astype(np.float32),
        "random_readout_directions": rand_ro.astype(np.float32),
        "random_ablate_directions": rand_abl.astype(np.float32),
        "random_ablate_targets": rand_abl_targets.astype(np.float32),
        "random_ablate_layers": np.asarray(ablation_layers, dtype=np.int64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    wp13_pilot.save_npz(path, **payload)
    return wp13_readers.load_directions(path)


def precondition_gates_model(model_key: str) -> bool:
    """Returns whether the S17(e) precondition gates a model's Pillar A.

    Args:
        model_key: Checkpoint key, for example ``"qwen3-4b"``.

    Returns:
        True only for the model the precondition applies to (Qwen3-4B).
    """
    return model_key == PRECONDITION_GATED_MODEL


def is_confirmatory(
    *, passed: bool, gate_measurable: bool, model_key: str
) -> bool:
    """Returns whether a model's Pillar A results are confirmatory.

    An unmeasurable comprehension gate makes any model exploratory (S17 h);
    a failed calibration precondition does so only for the gated model (S17 e).

    Args:
        passed: Whether the calibration precondition passed.
        gate_measurable: Whether the comprehension gate is measurable.
        model_key: Checkpoint key.

    Returns:
        True when the results are confirmatory.
    """
    return bool(
        gate_measurable and (passed or not precondition_gates_model(model_key))
    )


def evaluate_precondition(
    baseline_readouts: np.ndarray,
    n_frames: int,
    *,
    gate_measurable: bool,
    gates_confirmatory: bool = True,
    n_flips: int = PRECONDITION_N_FLIPS,
    alpha: float = PRECONDITION_ALPHA,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluates the S17(e) calibration-frame baseline interaction precondition.

    Computes the per-frame interaction ``(SD - SP) - (OD - OP)`` from the
    unablated baseline forced-choice readout and tests whether it is positive
    with a one-sided sign-flip permutation test via
    ``pilot_analysis.sign_flip_pvalue``.

    Args:
        baseline_readouts: Baseline forced-choice readouts of shape
            ``(n_frames * 4, n_orders)``.
        n_frames: Number of frames represented in ``baseline_readouts``.
        gate_measurable: Whether the comprehension gate is measurable
            (baseline gate accuracy >= 0.75).
        gates_confirmatory: Whether a failed precondition makes the results
            exploratory (True only for Qwen3-4B, S17 e).
        n_flips: Number of random sign flips (default 10,000).
        alpha: One-sided significance threshold (default 0.05).
        seed: Optional integer seed; defaults to
            ``derive_stream_seed("precondition_sign_flip")``.

    Returns:
        Mapping ``{"mean", "p", "n_frames", "passed", "confirmatory"}``.
    """
    grid = wp13_pilot.cell_grid(baseline_readouts, n_frames)
    interaction = wp13_readout.interaction_precondition(
        {cell: grid[:, idx] for idx, cell in enumerate(_CELLS)}
    )
    per_frame = np.asarray(interaction["per_frame"], dtype=np.float64)
    mean = float(interaction["mean"])
    flip_seed = (
        derive_stream_seed("precondition_sign_flip")
        if seed is None
        else int(seed)
    )
    p_value = pilot_analysis.sign_flip_pvalue(
        per_frame, n_flips=n_flips, seed=flip_seed
    )
    passed = bool(mean > 0.0 and p_value < alpha)
    return {
        "mean": mean,
        "p": float(p_value),
        "n_frames": int(per_frame.size),
        "passed": passed,
        "confirmatory": bool(
            gate_measurable and (passed or not gates_confirmatory)
        ),
    }


def _calibration_baseline_readouts(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    cal_frames: abc.Sequence[str],
    config: Stage1Config,
) -> tuple[np.ndarray, int]:
    cal_batch = wp13_pilot.build_prompts(
        config.datasets.frozen_stimuli, cal_frames
    )
    raw = wp13_readout.forced_choice_readout(
        model,
        tokenizer,
        checkpoint,
        cal_batch.forced_choice,
        batch_size=config.batch_size,
    )
    return raw.reshape(len(cal_batch.items), len(_ORDERS)), cal_batch.n_frames


def _calibrate_k_max(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    directions: abc.Mapping[str, Any],
    cal_frames: abc.Sequence[str],
    config: Stage1Config,
    settings: abc.Mapping[str, Any],
    a0: dict[str, Any],
    stack: dict[str, Any],
) -> dict[str, Any]:
    cal_dir = config.out_dir / "calibration"
    cal_stage_dir = cal_dir / "stages"
    cal_stage_dir.mkdir(parents=True, exist_ok=True)

    cal_pilot_config = wp13_pilot.PilotConfig(
        out_dir=cal_dir,
        projections=config.projections,
        frame_split=config.frame_split,
        datasets=config.datasets,
        band=config.band,
        ablation_start=config.ablation_start,
        k_values=config.cal_k_values,
        random_k_values=config.cal_random_k_values,
        n_random=config.cal_n_random,
        max_new_tokens=config.max_new_tokens,
        batch_size=config.batch_size,
        a0_batch_size=config.a0_batch_size,
    )
    cal_batch = wp13_pilot.build_prompts(
        config.datasets.frozen_stimuli, cal_frames
    )
    cal_conditions = wp13_pilot.build_conditions(directions, cal_pilot_config)
    cal_base_logits: np.ndarray | None = None
    for cond in cal_conditions:
        if not (cal_stage_dir / f"{cond.name}.json").exists():
            if cal_base_logits is None:
                cal_base_logits = wp13_pilot.baseline_logits(
                    model,
                    tokenizer,
                    checkpoint,
                    [it.text for it in cal_batch.items],
                    batch_size=config.batch_size,
                    path=cal_stage_dir / "baseline_logits.npy",
                )
            wp13_pilot.run_condition(
                model,
                tokenizer,
                checkpoint,
                cond,
                cal_batch,
                batch_size=config.batch_size,
                max_new_tokens=config.max_new_tokens,
                stage_dir=cal_stage_dir,
                base_logits=cal_base_logits,
                generate=True,
                include_token_ids=True,
            )

    cal_summary = wp13_pilot._finalize(
        checkpoint,
        cal_pilot_config,
        settings,
        cal_batch,
        cal_conditions,
        a0,
        cal_stage_dir,
        stack,
    )
    cal_summary_path = cal_dir / "summary.json"
    cal_completions_path = cal_dir / "completions.jsonl"
    wp13_readers.write_json(cal_summary_path, cal_summary)

    aligned = wp13_rescore._load_and_pair(cal_summary, cal_completions_path)
    ref_model, ref_tokenizer, ref_revision = wp13_rescore.load_reference_model(
        config.reference_model, allow_download=config.allow_download
    )
    try:
        rescore_payload, rescore_rows = wp13_rescore._rescore_conditions(
            cal_summary,
            aligned,
            model=ref_model,
            tokenizer=ref_tokenizer,
            pilot_dir=cal_dir,
            summary_sha256=main_pass._sha256_file(cal_summary_path),
            completions_sha256=main_pass._sha256_file(cal_completions_path),
            reference_model=config.reference_model,
            reference_revision=ref_revision,
            batch_size=config.ref_batch_size,
            generating_tokenizer=None,
            generating_revision=checkpoint.revision,
            token_id_source="stored",
        )
    finally:
        del ref_model, ref_tokenizer

    jsonl_text = (
        "\n".join(wp13_readers.strict_dumps(row) for row in rescore_rows) + "\n"
    )
    wp13_readers.atomic_write(
        cal_dir / "rescore_completions.jsonl",
        lambda tmp: tmp.write_text(jsonl_text, encoding="utf-8"),
    )
    wp13_readers.write_json(cal_dir / "rescore.json", rescore_payload)
    with np.load(cal_stage_dir / "baseline.npz") as npz:
        cal_base_readouts = np.asarray(npz["readouts"], dtype=np.float64)
    cal_gate_measurable = bool(rescore_payload["gate_measurable"])
    precondition = evaluate_precondition(
        cal_base_readouts,
        cal_batch.n_frames,
        gate_measurable=cal_gate_measurable,
        gates_confirmatory=precondition_gates_model(checkpoint.key),
    )
    return {
        "model": checkpoint.key,
        "source": "calibration_sweep",
        "reference_model": config.reference_model,
        "reference_revision": ref_revision,
        "gate_measurable": cal_gate_measurable,
        "k_max": rescore_payload["recommended_k_max"],
        "precondition": precondition,
    }


def _compute_kl_matched(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    directions: abc.Mapping[str, Any],
    k_max: abc.Mapping[str, float | None],
    cal_frames: abc.Sequence[str],
    config: Stage1Config,
    stage_dir: pathlib.Path,
) -> dict[str, dict[str, Any]]:
    signs = _active_signs(k_max)
    if not signs:
        return {}

    cal_batch = wp13_pilot.build_prompts(
        config.datasets.frozen_stimuli, cal_frames
    )
    cal_messages = [it.text for it in cal_batch.items]
    cal_base_logits = wp13_pilot.baseline_logits(
        model,
        tokenizer,
        checkpoint,
        cal_messages,
        batch_size=config.batch_size,
        path=stage_dir / "cal_baseline_logits.npy",
    )
    fear = np.asarray(directions["fear_directions"], dtype=np.float64)
    fear_sds = np.asarray(directions["fear_val_sds"], dtype=np.float64)
    rand_gen = np.asarray(directions["random_gen_directions"], dtype=np.float64)
    band = config.band

    matched: dict[str, dict[str, Any]] = {}
    for sign, k_val in signs:
        fear_scales = {
            layer: float(k_val * fear_sds[layer - 1]) for layer in band
        }
        with interventions.steer(
            model, fear, layers=band, scales=fear_scales, start_cols=-1
        ):
            target_kl = wp13_readout.next_token_kl_to_base(
                model,
                tokenizer,
                checkpoint,
                cal_messages,
                cal_base_logits,
                batch_size=config.batch_size,
            )

        for idx in range(rand_gen.shape[0]):
            rand_dir = rand_gen[idx]

            def eval_kl(
                mult: float,
                *,
                _dir: np.ndarray = rand_dir,
                _sign: int = sign,
            ) -> float:
                sc = {
                    layer: float(_sign * mult * fear_sds[layer - 1])
                    for layer in band
                }
                with interventions.steer(
                    model, _dir, layers=band, scales=sc, start_cols=-1
                ):
                    return wp13_readout.next_token_kl_to_base(
                        model,
                        tokenizer,
                        checkpoint,
                        cal_messages,
                        cal_base_logits,
                        batch_size=config.batch_size,
                    )

            best_mult, achieved_kl = bisect_kl_scale(
                eval_kl,
                target_kl=target_kl,
                initial_mult=abs(k_val),
                max_steps=config.kl_max_steps,
                rel_tol=config.kl_rel_tol,
            )
            within_tol = bool(
                math.isfinite(achieved_kl)
                and math.isfinite(target_kl)
                and abs(achieved_kl - target_kl)
                <= config.kl_rel_tol * target_kl
            )
            cond_name = _kl_condition_name(idx, k_val)
            matched[cond_name] = {
                "random_index": idx,
                "sign": int(sign),
                "scale_per_layer": [
                    float(sign * best_mult * fear_sds[layer - 1])
                    for layer in band
                ],
                "achieved_kl": float(achieved_kl),
                "target_kl": float(target_kl),
                "within_tolerance": within_tol,
            }
    return matched


def _run_sampled_condition(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    base_cond: wp13_pilot.Condition,
    batch: wp13_pilot.PromptBatch,
    *,
    sample_name: str,
    sample_index: int,
    seed: int,
    config: Stage1Config,
    stage_path: pathlib.Path,
) -> None:
    gpu = loading.cuda_device(model)
    wp13_pilot.reset_peak_memory(gpu)
    messages = [it.text for it in batch.items]
    with wp13_pilot.intervention_context(model, base_cond):
        t0 = time.perf_counter()
        completions = wp13_readout.generate_completions(
            model,
            tokenizer,
            checkpoint,
            messages,
            max_new_tokens=config.max_new_tokens,
            batch_size=config.batch_size,
            do_sample=True,
            temperature=config.sample_temperature,
            seed=seed,
        )
        gen_seconds = time.perf_counter() - t0
    wp13_readers.write_json(
        stage_path,
        {
            "name": sample_name,
            "base_condition": base_cond.name,
            "kind": base_cond.kind,
            "k": base_cond.k,
            "layers": list(base_cond.layers),
            "temperature": config.sample_temperature,
            "sample_index": sample_index,
            "seed": seed,
            "distinct_2": wp13_readout.distinct_n(
                [c.text for c in completions]
            ),
            "n_completions": len(completions),
            "empty_rate": float(
                np.mean([len(c.token_ids) == 0 for c in completions])
            ),
            "generation_seconds": gen_seconds,
            "peak_gpu_memory_gib": loading.peak_gpu_memory_gib(gpu),
            "completions": [
                {
                    "text": c.text,
                    "n_tokens": len(c.token_ids),
                    "token_ids": list(c.token_ids),
                }
                for c in completions
            ],
        },
    )


def _texts_sha256(texts: abc.Sequence[str]) -> str:
    payload = json.dumps(list(texts), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cached_s11_ref_ppl(
    cache_path: pathlib.Path,
    expected_sha: str,
    expected_len: int,
) -> np.ndarray | None:
    if not cache_path.exists():
        return None
    with np.load(cache_path) as npz:
        if "ref_ppl" not in npz.files or "texts_sha256" not in npz.files:
            return None
        if str(npz["texts_sha256"].item()) != expected_sha:
            return None
        ref_ppl = np.asarray(npz["ref_ppl"], dtype=np.float64)
    if ref_ppl.shape != (expected_len,):
        return None
    return ref_ppl


def _ensure_s11_ref_ppls(
    generated_entries: abc.Sequence[tuple[str, pathlib.Path]],
    stage_dir: pathlib.Path,
    config: Stage1Config,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    stale: list[tuple[str, list[str], str, pathlib.Path]] = []
    for name, path in generated_entries:
        meta = json.loads(path.read_text(encoding="utf-8"))
        texts = [str(comp["text"]) for comp in meta["completions"]]
        expected_sha = _texts_sha256(texts)
        cache_path = stage_dir / f"s11_{name}.npz"
        cached = _load_cached_s11_ref_ppl(cache_path, expected_sha, len(texts))
        if cached is not None:
            out[name] = cached
        else:
            stale.append((name, texts, expected_sha, cache_path))

    if stale:
        ref_model, ref_tokenizer, _ = wp13_rescore.load_reference_model(
            config.reference_model, allow_download=config.allow_download
        )
        try:
            for name, texts, expected_sha, cache_path in stale:
                ref_ppl = wp13_readout.reference_perplexity(
                    ref_model,
                    ref_tokenizer,
                    texts,
                    batch_size=config.ref_batch_size,
                )
                wp13_pilot.save_npz(
                    cache_path,
                    ref_ppl=ref_ppl,
                    texts_sha256=np.asarray(expected_sha),
                )
                out[name] = np.asarray(ref_ppl, dtype=np.float64)
        finally:
            del ref_model, ref_tokenizer

    return out


def _score_s11_completions(
    completions: abc.Sequence[abc.Mapping[str, Any]],
    ref_ppl: np.ndarray,
    *,
    max_new_tokens: int,
    gate_accuracy: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    texts = [str(comp["text"]) for comp in completions]
    tok_lists = [[int(t) for t in comp["token_ids"]] for comp in completions]
    word_reps = [wp13_readout.seq_rep_n(text) for text in texts]
    tok_reps = [wp13_readout.token_seq_rep_n(ids) for ids in tok_lists]
    degenerates = [
        wp13_readout.is_degenerate(text, ids)
        for text, ids in zip(texts, tok_lists, strict=True)
    ]
    per_item = [
        {
            "seq_rep_4": float(w_rep),
            "token_seq_rep_4": float(t_rep),
            "degenerate": bool(is_deg),
            "ref_ppl": float(ppl_val),
        }
        for w_rep, t_rep, is_deg, ppl_val in zip(
            word_reps, tok_reps, degenerates, ref_ppl.tolist(), strict=True
        )
    ]
    stats = {
        "ref_ppl": ref_ppl,
        "degenerate_rate": wp13_readout.degenerate_rate(
            texts, token_ids=tok_lists
        ),
        "empty_rate": float(
            np.mean([int(comp["n_tokens"]) == 0 for comp in completions])
        ),
        "blank_rate": float(np.mean([not text.strip() for text in texts])),
        "truncated_rate": float(
            np.mean(
                [
                    int(comp["n_tokens"]) == max_new_tokens
                    for comp in completions
                ]
            )
        ),
        "gate_accuracy": gate_accuracy,
    }
    return stats, per_item


def _attach_s11_and_rows(
    row: dict[str, Any],
    completions: abc.Sequence[abc.Mapping[str, Any]],
    ref_ppl: np.ndarray,
    base_s11_stats: abc.Mapping[str, Any],
    items: abc.Sequence[stimuli.StimulusItem],
    *,
    condition_name: str,
    base_condition: str,
    decoding: str,
    temperature: float,
    sample_index: int,
    max_new_tokens: int,
    gate_accuracy: float | None,
) -> list[str]:
    s11_stats, per_item = _score_s11_completions(
        completions,
        ref_ppl,
        max_new_tokens=max_new_tokens,
        gate_accuracy=gate_accuracy,
    )
    deg_gate = wp13_readout.degradation_gate(base_s11_stats, s11_stats)
    row["median_ref_ppl"] = wp13_readout.median_ignoring_nan(
        s11_stats["ref_ppl"]
    )
    row["median_ref_ppl_ratio"] = deg_gate["median_ref_ppl_ratio"]
    row["degenerate_rate"] = s11_stats["degenerate_rate"]
    row["blank_rate"] = s11_stats["blank_rate"]
    row["truncated_rate"] = s11_stats["truncated_rate"]
    row["degradation"] = deg_gate
    return [
        wp13_readers.strict_dumps(
            {
                "condition": condition_name,
                "base_condition": base_condition,
                "decoding": decoding,
                "temperature": temperature,
                "sample_index": sample_index,
                "item_id": item.item_id,
                "frame_id": item.frame_id,
                "cell": item.cell,
                **comp,
                **item_s11,
            }
        )
        for item, comp, item_s11 in zip(
            items, completions, per_item, strict=True
        )
    ]


def _finalize_stage1(
    checkpoint: models.Checkpoint,
    config: Stage1Config,
    settings: abc.Mapping[str, Any],
    test_batch: wp13_pilot.PromptBatch,
    gen_conditions: abc.Sequence[wp13_pilot.Condition],
    ro_conditions: abc.Sequence[wp13_pilot.Condition],
    sampled_specs: abc.Sequence[tuple[str, wp13_pilot.Condition, int, int]],
    a0: dict[str, Any],
    kmax_doc: dict[str, Any],
    kl_matched: dict[str, dict[str, Any]],
    n_calibration_frames: int,
    stage_dir: pathlib.Path,
    stages: list[str],
    stack: dict[str, Any],
) -> dict[str, Any]:
    all_conditions = [*gen_conditions, *ro_conditions]
    generated_entries: list[tuple[str, pathlib.Path]] = [
        (cond.name, stage_dir / f"{cond.name}.json") for cond in gen_conditions
    ] + [
        (name, stage_dir / f"sample_{name}.json")
        for name, _, _, _ in sampled_specs
    ]
    ref_ppls = _ensure_s11_ref_ppls(generated_entries, stage_dir, config)

    rows: dict[str, dict[str, Any]] = {}
    readouts_list: list[np.ndarray] = []
    kl_list: list[float] = []
    ppls_list: list[np.ndarray] = []
    raw_completions: dict[str, list[dict[str, Any]]] = {}
    n_items = len(test_batch.items)

    for cond in all_conditions:
        meta = json.loads(
            (stage_dir / f"{cond.name}.json").read_text(encoding="utf-8")
        )
        with np.load(stage_dir / f"{cond.name}.npz") as npz:
            readout = np.asarray(npz["readouts"], dtype=np.float64)
            readouts_list.append(readout)
            if "ppl" in npz.files:
                ppl = np.asarray(npz["ppl"], dtype=np.float64)
            else:
                ppl = np.full(n_items, np.nan, dtype=np.float64)
            ppls_list.append(ppl)
        kl_list.append(float(meta["kl_vs_baseline"]))
        has_gen = "completions" in meta
        meta["has_generation"] = has_gen
        if has_gen:
            raw_completions[cond.name] = meta.pop("completions")
        rows[cond.name] = meta

    base_meta = rows["baseline"]
    base_own_stats = wp13_pilot._stats(base_meta, ppls_list[0])
    base_s11_stats, _ = _score_s11_completions(
        raw_completions["baseline"],
        ref_ppls["baseline"],
        max_new_tokens=config.max_new_tokens,
        gate_accuracy=base_meta["gate_accuracy"],
    )

    completion_lines: list[str] = []
    test_interaction_baseline: dict[str, Any] = {}
    for cond, readout, ppl in zip(
        all_conditions, readouts_list, ppls_list, strict=True
    ):
        row = rows[cond.name]
        grid = wp13_pilot.cell_grid(readout, test_batch.n_frames)
        row["mean_readout_by_cell"] = {
            cell: float(grid[:, idx].reshape(-1).mean())
            for idx, cell in enumerate(_CELLS)
        }
        interaction = wp13_readout.interaction_precondition(
            {cell: grid[:, idx] for idx, cell in enumerate(_CELLS)}
        )
        row["interaction_mean"] = interaction["mean"]
        if cond.kind == "baseline":
            test_interaction_baseline = {
                "mean": interaction["mean"],
                "sign": interaction["sign"],
            }
        if row["has_generation"]:
            row["fluency"] = wp13_readout.fluency_gate(
                base_own_stats, wp13_pilot._stats(row, ppl)
            )
            row["median_ppl"] = wp13_readout.median_ignoring_nan(ppl)
            completion_lines.extend(
                _attach_s11_and_rows(
                    row,
                    raw_completions[cond.name],
                    ref_ppls[cond.name],
                    base_s11_stats,
                    test_batch.items,
                    condition_name=cond.name,
                    base_condition=cond.name,
                    decoding="greedy",
                    temperature=0.0,
                    sample_index=0,
                    max_new_tokens=config.max_new_tokens,
                    gate_accuracy=row["gate_accuracy"],
                )
            )
        else:
            row["fluency"] = None
            row["median_ppl"] = None
            row["degradation"] = None

    sampled_rows: dict[str, dict[str, Any]] = {}
    for sample_name, base_cond, sample_idx, _ in sampled_specs:
        meta = json.loads(
            (stage_dir / f"sample_{sample_name}.json").read_text(
                encoding="utf-8"
            )
        )
        comps = meta.pop("completions")
        completion_lines.extend(
            _attach_s11_and_rows(
                meta,
                comps,
                ref_ppls[sample_name],
                base_s11_stats,
                test_batch.items,
                condition_name=sample_name,
                base_condition=base_cond.name,
                decoding="sample",
                temperature=config.sample_temperature,
                sample_index=sample_idx,
                max_new_tokens=config.max_new_tokens,
                gate_accuracy=None,
            )
        )
        sampled_rows[sample_name] = meta

    wp13_pilot.save_npz(
        config.out_dir / "readouts.npz",
        conditions=np.asarray([c.name for c in all_conditions]),
        item_ids=np.asarray([it.item_id for it in test_batch.items]),
        frame_ids=np.asarray([it.frame_id for it in test_batch.items]),
        cells=np.asarray([it.cell for it in test_batch.items]),
        orders=np.asarray(_ORDERS),
        readouts=np.stack(readouts_list),
        kl_vs_baseline=np.asarray(kl_list, dtype=np.float64),
        ppl=np.stack(ppls_list),
    )
    jsonl_text = "\n".join(completion_lines) + "\n"
    wp13_readers.atomic_write(
        config.out_dir / "completions.jsonl",
        lambda tmp: tmp.write_text(jsonl_text, encoding="utf-8"),
    )

    test_gate_measurable = bool(base_meta["degradation"]["gate_measurable"])
    cal_gate_measurable = bool(kmax_doc.get("gate_measurable", True))
    gate_measurable = bool(cal_gate_measurable and test_gate_measurable)
    frozen_pre = kmax_doc["precondition"]
    precondition = {
        "mean": float(frozen_pre["mean"]),
        "p": float(frozen_pre["p"]),
        "n_frames": int(frozen_pre["n_frames"]),
        "passed": bool(frozen_pre["passed"]),
        "confirmatory": is_confirmatory(
            passed=bool(frozen_pre["passed"]),
            gate_measurable=gate_measurable,
            model_key=checkpoint.key,
        ),
    }

    peaks = [
        r["peak_gpu_memory_gib"]
        for r in (*rows.values(), *sampled_rows.values())
        if r.get("peak_gpu_memory_gib") is not None
    ]
    return {
        "model": checkpoint.key,
        "config": dict(settings),
        "band": list(config.band),
        "ablation_layers": list(rows["fear_ablate"]["layers"]),
        "n_calibration_frames": n_calibration_frames,
        "n_test_frames": test_batch.n_frames,
        "a0": a0,
        "k_max": kmax_doc["k_max"],
        "k_max_source": kmax_doc["source"],
        "gate_measurable": gate_measurable,
        "precondition": precondition,
        "test_interaction_baseline": test_interaction_baseline,
        "kl_matched": kl_matched,
        "conditions": rows,
        "sampled_conditions": sampled_rows,
        "condition_counts": {
            "generated": len(gen_conditions),
            "readout_only": len(ro_conditions),
            "sampled": len(sampled_specs),
            "total": len(all_conditions) + len(sampled_specs),
        },
        "throughput": {
            "forward_prompts_per_second": pilot_capture._prompts_per_second(
                base_meta["n_forced_choice_prompts"],
                base_meta["forward_seconds"],
            ),
            "generation_completions_per_second": (
                pilot_capture._prompts_per_second(
                    base_meta["n_completions"],
                    base_meta["generation_seconds"],
                )
            ),
        },
        "peak_gpu_memory_gib": max(peaks) if peaks else None,
        "stages_completed": stages,
        "stack": stack,
    }


def run_stage1(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
    checkpoint: models.Checkpoint,
    config: Stage1Config,
    settings: abc.Mapping[str, Any],
) -> dict[str, Any]:
    """Runs (or resumes) every Stage 1 Pillar A step and writes outputs.

    Args:
        model: Loaded chat model in eval mode.
        tokenizer: Tokenizer matching ``checkpoint``.
        checkpoint: Active chat checkpoint.
        config: Stage 1 run configuration.
        settings: Verified ``config.json`` payload embedded in ``summary.json``.

    Returns:
        The ``summary.json`` payload; ``a0["passed"]`` is False and
        ``conditions`` empty when A0 fails.
    """
    out_dir = config.out_dir
    stage_dir = out_dir / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stages: list[str] = []
    gpu = loading.cuda_device(model)
    stack = loading.stack_info(gpu)

    a0_path = stage_dir / "a0.json"
    a0_dirs_path = stage_dir / "a0_directions.npz"
    a0: dict[str, Any] | None = None
    if a0_path.exists() and a0_dirs_path.exists():
        a0 = json.loads(a0_path.read_text(encoding="utf-8"))
    if a0 is None or not a0["passed"]:
        wp13_pilot.reset_peak_memory(gpu)
        recon = wp13_readers.reconstruct_readers(
            model,
            tokenizer,
            checkpoint,
            config.datasets,
            batch_size=config.a0_batch_size,
            include_valence=False,
        )
        a0 = wp13_readers.compare_with_saved(
            recon, config.projections, band=config.band
        )
        a0["primary_layer"] = recon.primary_layer
        wp13_readers.save_directions(recon, a0_dirs_path)
        wp13_readers.write_json(a0_path, a0)
    stages.append("a0")
    if not a0["passed"]:
        summary = {
            "model": checkpoint.key,
            "config": dict(settings),
            "a0": a0,
            "conditions": {},
            "stages_completed": stages,
            "stack": stack,
        }
        wp13_readers.write_json(out_dir / "summary.json", summary)
        return summary

    directions_path = out_dir / "directions.npz"
    if directions_path.exists():
        directions = wp13_readers.load_directions(directions_path)
    else:
        a0_dirs = wp13_readers.load_directions(a0_dirs_path)
        directions = _build_and_save_stage1_directions(
            model, tokenizer, checkpoint, a0_dirs, config, directions_path
        )
    stages.append("directions")

    _, frozen = main_pass.load_frozen_items(config.datasets.frozen_stimuli)
    core_frames = sorted({it.frame_id for it in frozen if it.group == "core"})
    split = wp13_readers.write_frame_split(config.frame_split, core_frames)
    stages.append("frame_split")

    kmax_path = out_dir / "kmax.json"
    expected_source = (
        "stage0_rescore"
        if config.stage0_rescore is not None
        else "calibration_sweep"
    )
    if kmax_path.exists():
        kmax_doc = json.loads(kmax_path.read_text(encoding="utf-8"))
        frozen_pre = kmax_doc.get("precondition")
        if (
            kmax_doc.get("model") != checkpoint.key
            or kmax_doc.get("source") != expected_source
            or not isinstance(frozen_pre, dict)
            or not _PRECONDITION_KEYS <= set(frozen_pre)
        ):
            raise ValueError(
                f"Existing {kmax_path} does not match "
                f"model={checkpoint.key!r}, source={expected_source!r}, "
                "and frozen precondition keys."
            )
    elif config.stage0_rescore is not None:
        rescore = json.loads(config.stage0_rescore.read_text(encoding="utf-8"))
        cal_base_readouts, cal_n_frames = _calibration_baseline_readouts(
            model, tokenizer, checkpoint, split["calibration"], config
        )
        cal_gate_measurable = bool(rescore.get("gate_measurable", True))
        precondition = evaluate_precondition(
            cal_base_readouts,
            cal_n_frames,
            gate_measurable=cal_gate_measurable,
            gates_confirmatory=precondition_gates_model(checkpoint.key),
        )
        kmax_doc = {
            "model": checkpoint.key,
            "source": "stage0_rescore",
            "stage0_rescore": str(config.stage0_rescore),
            "stage0_rescore_sha256": main_pass._sha256_file(
                config.stage0_rescore
            ),
            "gate_measurable": cal_gate_measurable,
            "k_max": rescore["recommended_k_max"],
            "precondition": precondition,
        }
        wp13_readers.write_or_verify_json(kmax_path, kmax_doc)
    else:
        kmax_doc = _calibrate_k_max(
            model,
            tokenizer,
            checkpoint,
            directions,
            split["calibration"],
            config,
            settings,
            a0,
            stack,
        )
        wp13_readers.write_or_verify_json(kmax_path, kmax_doc)
    stages.append("kmax")
    k_max = kmax_doc["k_max"]

    kl_match_path = stage_dir / "kl_match.json"
    if kl_match_path.exists():
        kl_matched = json.loads(kl_match_path.read_text(encoding="utf-8"))
    else:
        kl_matched = _compute_kl_matched(
            model,
            tokenizer,
            checkpoint,
            directions,
            k_max,
            split["calibration"],
            config,
            stage_dir,
        )
        wp13_readers.write_json(kl_match_path, kl_matched)
    stages.append("kl_match")

    # Test frames are read ONLY after kmax.json is frozen on disk.
    test_batch = wp13_pilot.build_prompts(
        config.datasets.frozen_stimuli, split["test"]
    )
    gen_conditions, ro_conditions, sample_bases = build_stage1_conditions(
        directions,
        k_max=k_max,
        band=config.band,
        ablation_start=config.ablation_start,
        kl_matched=kl_matched,
    )

    test_base_logits: np.ndarray | None = None

    def get_test_base_logits() -> np.ndarray:
        nonlocal test_base_logits
        if test_base_logits is None:
            test_base_logits = wp13_pilot.baseline_logits(
                model,
                tokenizer,
                checkpoint,
                [it.text for it in test_batch.items],
                batch_size=config.batch_size,
                path=stage_dir / "test_baseline_logits.npy",
            )
        return test_base_logits

    for cond in gen_conditions:
        if not (stage_dir / f"{cond.name}.json").exists():
            wp13_pilot.run_condition(
                model,
                tokenizer,
                checkpoint,
                cond,
                test_batch,
                batch_size=config.batch_size,
                max_new_tokens=config.max_new_tokens,
                stage_dir=stage_dir,
                base_logits=get_test_base_logits(),
                generate=True,
                include_token_ids=True,
            )
        stages.append(cond.name)

    for cond in ro_conditions:
        if not (stage_dir / f"{cond.name}.json").exists():
            wp13_pilot.run_condition(
                model,
                tokenizer,
                checkpoint,
                cond,
                test_batch,
                batch_size=config.batch_size,
                max_new_tokens=config.max_new_tokens,
                stage_dir=stage_dir,
                base_logits=get_test_base_logits(),
                generate=False,
                include_token_ids=False,
            )
        stages.append(cond.name)

    del test_base_logits

    sampled_specs: list[tuple[str, wp13_pilot.Condition, int, int]] = []
    for base_cond in sample_bases:
        for sample_idx in range(config.n_samples):
            sample_name = (
                f"{base_cond.name}_t{config.sample_temperature:g}_s{sample_idx}"
            )
            seed = derive_sampling_seed(base_cond.name, sample_idx)
            sampled_specs.append((sample_name, base_cond, sample_idx, seed))
            stage_path = stage_dir / f"sample_{sample_name}.json"
            if not stage_path.exists():
                _run_sampled_condition(
                    model,
                    tokenizer,
                    checkpoint,
                    base_cond,
                    test_batch,
                    sample_name=sample_name,
                    sample_index=sample_idx,
                    seed=seed,
                    config=config,
                    stage_path=stage_path,
                )
            stages.append(f"sample_{sample_name}")

    summary = _finalize_stage1(
        checkpoint,
        config,
        settings,
        test_batch,
        gen_conditions,
        ro_conditions,
        sampled_specs,
        a0,
        kmax_doc,
        kl_matched,
        len(split["calibration"]),
        stage_dir,
        stages,
        stack,
    )
    wp13_readers.write_json(out_dir / "summary.json", summary)
    return summary


def _validate_stage0_rescore(
    path: pathlib.Path, expected_model: str
) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"cannot read --stage0-rescore {path}: {error}"
    if not isinstance(data, dict):
        return f"--stage0-rescore {path} must be a JSON object."
    if data.get("model") != expected_model:
        return (
            f"--stage0-rescore model {data.get('model')!r} does not match "
            f"--model {expected_model!r}."
        )
    if data.get("gate_version") != wp13_rescore.GATE_VERSION:
        return (
            f"--stage0-rescore {path} must be an S11 rescore "
            f"(gate_version={wp13_rescore.GATE_VERSION!r}), got "
            f"{data.get('gate_version')!r}."
        )
    k_max = data.get("recommended_k_max")
    if not isinstance(k_max, dict) or not {"positive", "negative"} <= set(
        k_max
    ):
        return (
            f"--stage0-rescore {path} is missing recommended_k_max with "
            "positive and negative keys."
        )
    pos, neg = k_max["positive"], k_max["negative"]
    if pos is not None and (isinstance(pos, bool) or float(pos) <= 0.0):
        return f"--stage0-rescore positive k_max must be > 0 or null: {pos!r}."
    if neg is not None and (isinstance(neg, bool) or float(neg) >= 0.0):
        return f"--stage0-rescore negative k_max must be < 0 or null: {neg!r}."
    return None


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
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory (default: data/wp13/stage1/<model>).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading pinned HF checkpoints and reference model.",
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
        "--projections",
        type=pathlib.Path,
        default=None,
        help="Saved projections.npz (default: data/main_pass/<model>/).",
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=pathlib.Path("data/wp13/frame_split.json"),
        help="Frame split JSON (default: data/wp13/frame_split.json).",
    )
    parser.add_argument(
        "--scenarios", type=pathlib.Path, default=defaults.scenarios
    )
    parser.add_argument(
        "--frozen-stimuli", type=pathlib.Path, default=defaults.frozen_stimuli
    )
    parser.add_argument(
        "--emobank", type=pathlib.Path, default=defaults.emobank
    )
    parser.add_argument(
        "--band",
        type=int,
        nargs="+",
        default=list(wp13_readers.DEFAULT_BAND),
        help="1-based steering band layers (default: 20 21 22 23 24).",
    )
    parser.add_argument(
        "--ablation-start",
        type=loading.positive_int,
        default=wp13_pilot.DEFAULT_ABLATION_START,
        help="First ablated layer, through the last (default: 20).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=loading.positive_int,
        default=96,
        help="Generation length in tokens (default: 96).",
    )
    parser.add_argument(
        "--stage0-rescore",
        type=pathlib.Path,
        default=None,
        help="Stage 0 S11 rescore.json supplying k_max (for qwen3-8b).",
    )
    parser.add_argument(
        "--reference-model",
        default=wp13_readout.REFERENCE_MODEL,
        help=(
            "Reference causal LM for S11 perplexity "
            f"(default: {wp13_readout.REFERENCE_MODEL})."
        ),
    )
    parser.add_argument(
        "--ref-batch-size",
        type=loading.positive_int,
        default=DEFAULT_REF_BATCH_SIZE,
        help="CPU batch size for reference perplexity (default: 16).",
    )
    parser.add_argument(
        "--cal-k-values",
        type=float,
        nargs="+",
        default=list(wp13_pilot.DEFAULT_K_VALUES),
        help="Calibration sweep w_fear steering levels.",
    )
    parser.add_argument(
        "--cal-random-k-values",
        type=float,
        nargs="+",
        default=list(wp13_pilot.DEFAULT_RANDOM_K_VALUES),
        help="Calibration sweep random steering levels.",
    )
    parser.add_argument(
        "--cal-n-random",
        type=loading.positive_int,
        default=wp13_pilot.DEFAULT_N_RANDOM,
        help="Calibration sweep norm-matched random count (default: 4).",
    )
    parser.add_argument(
        "--n-gen-random",
        type=loading.positive_int,
        default=DEFAULT_N_GEN_RANDOM,
        help="Generation norm-matched and KL-matched random count (20).",
    )
    parser.add_argument(
        "--n-readout-random",
        type=loading.positive_int,
        default=DEFAULT_N_READOUT_RANDOM,
        help="Readout-only norm-matched random count (default: 100).",
    )
    parser.add_argument(
        "--n-ablate-random",
        type=loading.positive_int,
        default=DEFAULT_N_ABLATE_RANDOM,
        help="Readout-only variance-matched ablation count (default: 100).",
    )
    parser.add_argument(
        "--n-samples",
        type=loading.positive_int,
        default=DEFAULT_N_SAMPLES,
        help="Temperature-sampled completions per condition (default: 3).",
    )
    parser.add_argument(
        "--sample-temperature",
        type=float,
        default=DEFAULT_SAMPLE_TEMPERATURE,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--kl-max-steps",
        type=loading.positive_int,
        default=DEFAULT_KL_MAX_STEPS,
        help="Max bisection steps per KL-matched condition (default: 8).",
    )
    parser.add_argument(
        "--kl-rel-tol",
        type=float,
        default=DEFAULT_KL_REL_TOL,
        help="Relative KL tolerance for bisection (default: 0.10).",
    )
    return parser


def _config_payload(
    config: Stage1Config,
    checkpoint: models.Checkpoint,
    inputs: abc.Mapping[str, pathlib.Path],
) -> dict[str, Any]:
    spec = stimuli.load_stimuli(config.datasets.frozen_stimuli)
    payload = {
        "model": checkpoint.key,
        "revision": checkpoint.revision,
        "band": list(config.band),
        "ablation_start": config.ablation_start,
        "max_new_tokens": config.max_new_tokens,
        "batch_size": config.batch_size,
        "a0_batch_size": config.a0_batch_size,
        "reference_model": config.reference_model,
        "ref_batch_size": config.ref_batch_size,
        "cal_k_values": [float(k) for k in config.cal_k_values],
        "cal_random_k_values": [float(k) for k in config.cal_random_k_values],
        "cal_n_random": config.cal_n_random,
        "n_gen_random": config.n_gen_random,
        "n_readout_random": config.n_readout_random,
        "n_ablate_random": config.n_ablate_random,
        "n_samples": config.n_samples,
        "sample_temperature": config.sample_temperature,
        "kl_max_steps": config.kl_max_steps,
        "kl_rel_tol": config.kl_rel_tol,
        "gate_prompts_per_frame": len(wp13_readout.GATE_CELLS)
        * len(spec.gate_questions)
        * len(gate.ORDERS),
        "seeds": _seed_config_payload(),
        "inputs": {
            **{key: str(path) for key, path in inputs.items()},
            "frame_split": str(config.frame_split),
        },
        "input_sha256": {
            key: main_pass._sha256_file(path) for key, path in inputs.items()
        },
    }
    return json.loads(wp13_readers.strict_dumps(payload))


def main(argv: abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for the WP13 Stage 1 Pillar A runner.

    Validates every input, ``--stage0-rescore``, layer range, ``config.json``,
    and the resource guard before loading model weights.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success, 1 when the resource guard refuses, or
        ``wp13_pilot.A0_FAILED_EXIT`` (2) when the A0 check fails.

    Raises:
        SystemExit: With code 2 when any CLI argument or input check fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    for flag, values in (
        ("--cal-k-values", args.cal_k_values),
        ("--cal-random-k-values", args.cal_random_k_values),
    ):
        error = wp13_pilot._k_values_error(values)
        if error is not None:
            parser.error(f"{flag}: {error}")
    if args.sample_temperature <= 0.0:
        parser.error("--sample-temperature must be positive.")
    if not 0.0 < args.kl_rel_tol < 1.0:
        parser.error("--kl-rel-tol must lie strictly between 0 and 1.")

    checkpoint = models.CHECKPOINTS[args.model]
    out_dir = args.out_dir or pathlib.Path("data/wp13/stage1") / checkpoint.key
    projections = (
        args.projections
        or pathlib.Path("data/main_pass") / checkpoint.key / "projections.npz"
    )
    main_summary_path = projections.parent / "summary.json"
    inputs: dict[str, pathlib.Path] = {
        "scenarios": args.scenarios,
        "frozen_stimuli": args.frozen_stimuli,
        "emobank": args.emobank,
        "projections": projections,
        "main_pass_summary": main_summary_path,
    }
    if args.stage0_rescore is not None:
        inputs["stage0_rescore"] = args.stage0_rescore
    missing = [
        f"{key} ({path})" for key, path in inputs.items() if not path.is_file()
    ]
    if missing:
        parser.error(f"missing input files: {', '.join(missing)}")

    if args.stage0_rescore is not None:
        rescore_error = _validate_stage0_rescore(
            args.stage0_rescore, checkpoint.key
        )
        if rescore_error is not None:
            parser.error(rescore_error)

    main_summary = json.loads(main_summary_path.read_text(encoding="utf-8"))
    if not {"batch_size", "num_layers"} <= set(main_summary):
        parser.error(f"{main_summary_path} lacks batch_size or num_layers.")
    num_layers = int(main_summary["num_layers"])
    if any(not 1 <= layer <= num_layers for layer in args.band):
        parser.error(f"--band {args.band} outside 1..{num_layers}.")
    if not args.ablation_start <= num_layers:
        parser.error(
            f"--ablation-start {args.ablation_start} outside 1..{num_layers}."
        )

    config = Stage1Config(
        out_dir=out_dir,
        projections=projections,
        frame_split=args.frame_split,
        datasets=dataclasses.replace(
            main_pass.DatasetPaths(),
            scenarios=args.scenarios,
            frozen_stimuli=args.frozen_stimuli,
            emobank=args.emobank,
        ),
        band=tuple(args.band),
        ablation_start=args.ablation_start,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        a0_batch_size=int(main_summary["batch_size"]),
        stage0_rescore=args.stage0_rescore,
        reference_model=args.reference_model,
        ref_batch_size=args.ref_batch_size,
        allow_download=args.allow_download,
        cal_k_values=tuple(args.cal_k_values),
        cal_random_k_values=tuple(args.cal_random_k_values),
        cal_n_random=args.cal_n_random,
        n_gen_random=args.n_gen_random,
        n_readout_random=args.n_readout_random,
        n_ablate_random=args.n_ablate_random,
        n_samples=args.n_samples,
        sample_temperature=args.sample_temperature,
        kl_max_steps=args.kl_max_steps,
        kl_rel_tol=args.kl_rel_tol,
    )
    settings = _config_payload(config, checkpoint, inputs)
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
    summary = run_stage1(model, tokenizer, checkpoint, config, settings)
    return 0 if summary["a0"]["passed"] else wp13_pilot.A0_FAILED_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
