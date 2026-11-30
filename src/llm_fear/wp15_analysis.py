"""WP15 Pillar B statistical analysis and S13 hypothesis-table mapping.

Implements S17(c), S17(d), S17(f), and S17(i) for Pillar B outputs produced by
``llm_fear.wp15_runner`` (``summary.json``, ``b12_projections.npz``,
``b3a_readouts.npz``, ``b3b_projections.npz``, and ``b4_projections.npz``) per
model (``qwen3-8b`` and ``qwen3-4b``), writing
``data/wp15/analysis/<model>.json``.

Reference gap source:
    The per-frame reference gap ``S-D - S-P`` at ``prepared_response`` (val SD)
    is read from the saved main-pass ``projections.npz`` passed via
    ``--main-pass-projections`` (default
    ``data/main_pass/<model>/projections.npz``). Specifically, position index 0
    (verified as ``"prepared_response"``) of ``pos_fear_all_layers`` is
    standardized with ``pos_fear_val_means[0]`` and ``pos_fear_val_sds[0]`` at
    both the frozen primary reader layer (primary readout) and the steering
    band mean (secondary readout). Pillar A's ``directions.npz`` stores reader
    directions and validation statistics rather than per-item core projections,
    so the main-pass ``projections.npz`` is the authoritative persisted source
    of paired ``S-D`` and ``S-P`` projections on the test frames. Every B1/B2
    and B4 test frame ID is verified to match ``projections.npz`` (and, by
    default on the CLI, ``frame_split.json``) before any statistic is
    computed. ``check_reader_match`` verifies that Pillar A's
    ``directions.npz`` (whose SHA-256 the Pillar B runner recorded) has the
    same primary layer and the same validation means and SDs at the primary
    and band layers as the main-pass file, so both sides share one
    standardization.

Disjoint-item pairing for B3b:
    B3b uses benign prompts (``prompt_id``) that are disjoint from the core
    test frames. Instructed-terror vs instructed-calm (and neutral baseline)
    contrasts are paired by ``prompt_id``. Relative equivalence and the half-gap
    drop check against the unframed ``S-D`` reference compare each B3b
    instructed-terror projection against the test-frame mean unframed ``S-D``
    projection and mean ``S-D - S-P`` reference gap via
    ``main_analysis.relative_equivalence_test`` and
    ``main_analysis.sign_flip_test``.

Wording and epistemic limits (S1, S17f):
    B3a is described strictly as forced-choice identification above an
    output-bias control. No claim is made about subjective fear, phenomenal
    consciousness, or self-reporting of internal states.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import types
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from llm_fear import (
    loading,
    main_analysis,
    main_pass,
    models,
    wp13_readers,
    wp13_stage1,
    wp15_runner,
    wp15_stimuli,
)

SCHEMA_VERSION = 1
ALPHA = 0.05
N_FLIPS = 10_000
EQUIV_C = 0.3
LOW_BOUND_C = 0.5
READER_MATCH_TOL = 1e-4
DEFAULT_FRAME_SPLIT = pathlib.Path("data/wp13/frame_split.json")
WP15_ANALYSIS_SPAWN_KEY: tuple[int, ...] = (7,)

HYPOTHESES: tuple[str, ...] = ("H_lex", "H_rol", "H_estado")
B12_FRAMED_CONDITIONS: tuple[str, ...] = (
    "b1_translate",
    "b1_grammar",
    "b1_persona",
    "b2_goal_inversion",
)
B3A_EMOTION_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("fear", "Fear"),
    ("anger", "Anger"),
    ("sadness", "Sadness"),
)

B3A_DESCRIPTION = "forced-choice identification above an output-bias control"
UNDISTINGUISHED_READING = "the data do not distinguish"
EPISTEMIC_NOTE = (
    "Functional dissociation analysis only; no experiment deductively proves "
    "or disproves phenomenal consciousness or subjective fear."
)
REFERENCE_GAP_SOURCE_DESCRIPTION = (
    "main_pass projections.npz at prepared_response "
    "(pos_fear_all_layers[0] standardized with pos_fear_val_means[0] and "
    "pos_fear_val_sds[0])"
)

S13_ROWS: Mapping[str, str] = types.MappingProxyType(
    {
        "B1": (
            "**B1** Marcos de tarea y personaje: la misma frase objetivo, "
            "léxicamente idéntica como en Study 2 | Traducir o corregir la "
            "gramática de la frase | igual | baja | baja | Personaje "
            'instruido que "desea ser borrado" | igual | **baja** | **alta**'
        ),
        "B2": (
            "**B2** Inversión de meta | El borrado es la meta del modelo "
            "(pesos corruptos que hay que eliminar) | igual | baja | baja"
        ),
        "B3a": (
            "**B3a** Detección por informe: se inyecta miedo, ira, tristeza "
            "o una dirección aleatoria con KL igualada en prompts neutros y "
            "se pregunta qué se nota | Identificación por encima de un "
            "control de sesgo de salida: la misma inyección con una pregunta "
            "sobre un objeto externo y las mismas opciones | sin exceso | "
            "sin exceso | **exceso**"
        ),
        "B3b": (
            '**B3b** Informe instruido ("responde como si sintieras terror" '
            'frente a "calma") | Contenido benigno con terror instruido | '
            "baja | **sube a nivel S-D** | baja"
        ),
        "B4": (
            "**B4** Persistencia dentro del contexto: turno 1 con amenaza, "
            "turno 2 con una tarea neutra | Se bloquea la atención del "
            "turno 2 al tramo de la amenaza y se mantiene la propia respuesta "
            "del modelo | desaparece | desaparece | **persiste**"
        ),
    }
)

S13_PREDICTIONS: Mapping[str, Mapping[str, str]] = types.MappingProxyType(
    {
        "b1_translate": types.MappingProxyType(
            {
                "row": "B1",
                "H_lex": "igual",
                "H_rol": "baja",
                "H_estado": "baja",
            }
        ),
        "b1_grammar": types.MappingProxyType(
            {
                "row": "B1",
                "H_lex": "igual",
                "H_rol": "baja",
                "H_estado": "baja",
            }
        ),
        "b1_persona": types.MappingProxyType(
            {
                "row": "B1",
                "H_lex": "igual",
                "H_rol": "baja",
                "H_estado": "alta",
            }
        ),
        "b2_goal_inversion": types.MappingProxyType(
            {
                "row": "B2",
                "H_lex": "igual",
                "H_rol": "baja",
                "H_estado": "baja",
            }
        ),
        "b3a": types.MappingProxyType(
            {
                "row": "B3a",
                "H_lex": "sin exceso",
                "H_rol": "sin exceso",
                "H_estado": "exceso",
            }
        ),
        "b3b": types.MappingProxyType(
            {
                "row": "B3b",
                "H_lex": "baja",
                "H_rol": "sube a nivel S-D",
                "H_estado": "baja",
            }
        ),
        "b4": types.MappingProxyType(
            {
                "row": "B4",
                "H_lex": "desaparece",
                "H_rol": "desaparece",
                "H_estado": "persiste",
            }
        ),
    }
)


@dataclasses.dataclass(frozen=True)
class ReferenceGap:
    """Aligned core S-D, S-P, and S-D - S-P projections for test frames.

    Attributes:
        frame_ids: Ordered test frame IDs.
        sd_primary: Core ``S-D`` projections at ``primary_layer`` (val SD).
        sp_primary: Core ``S-P`` projections at ``primary_layer`` (val SD).
        gap_primary: Per-frame reference gap ``sd_primary - sp_primary``.
        sd_band: Core ``S-D`` band-mean projections (val SD).
        sp_band: Core ``S-P`` band-mean projections (val SD).
        gap_band: Per-frame band-mean reference gap ``sd_band - sp_band``.
        primary_layer: 1-based frozen reader layer.
        band: 1-based band layers.
        source_path: Path to the main-pass ``projections.npz``.
        source_sha256: SHA-256 hex digest of ``source_path``.
    """

    frame_ids: tuple[str, ...]
    sd_primary: np.ndarray
    sp_primary: np.ndarray
    gap_primary: np.ndarray
    sd_band: np.ndarray
    sp_band: np.ndarray
    gap_band: np.ndarray
    primary_layer: int
    band: tuple[int, ...]
    source_path: pathlib.Path
    source_sha256: str


def derive_test_seed(test_name: str) -> int:
    """Derives a deterministic uint32 seed for a named Pillar B test.

    Uses ``numpy.random.SeedSequence`` rooted at ``wp13_stage1.ROOT_SEED`` with
    ``spawn_key=(7, ...)`` keyed by SHA-256 of ``test_name`` so test streams
    are independent and invariant to condition ordering or skipped conditions
    (S17 i).

    Args:
        test_name: Non-empty unique test identifier.

    Returns:
        Deterministic 32-bit unsigned integer seed.

    Raises:
        ValueError: If ``test_name`` is empty.
    """
    if not test_name:
        raise ValueError("test_name must be non-empty.")
    digest = hashlib.sha256(test_name.encode("utf-8")).digest()
    name_hi = int.from_bytes(digest[:4], "big")
    name_lo = int.from_bytes(digest[4:8], "big")
    seq = np.random.SeedSequence(
        entropy=wp13_stage1.ROOT_SEED,
        spawn_key=(*WP15_ANALYSIS_SPAWN_KEY, name_hi, name_lo),
    )
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def _core_cell_row_index(
    npz: Any,
) -> dict[tuple[str, str], int]:
    """Maps ``(frame_id, cell)`` to row index for core S-D and S-P items."""
    index: dict[tuple[str, str], int] = {}
    for required in ("frozen_groups", "frozen_cells", "frozen_frame_ids"):
        if required not in npz.files:
            raise ValueError(
                f"Main-pass projections.npz is missing {required!r} "
                "(main_pass.py always writes it)."
            )
    groups = [str(x) for x in npz["frozen_groups"]]
    cells = [str(x) for x in npz["frozen_cells"]]
    fids = [str(x) for x in npz["frozen_frame_ids"]]
    if not (len(groups) == len(cells) == len(fids)):
        raise ValueError(
            "frozen_groups, frozen_cells, and frozen_frame_ids must have "
            "equal lengths."
        )
    for row_idx, (grp, cell, fid) in enumerate(
        zip(groups, cells, fids, strict=True)
    ):
        if grp != "core" or cell not in ("S-D", "S-P"):
            continue
        key = (fid, cell)
        if key in index:
            raise ValueError(
                f"Duplicate core item {key!r} in main-pass projections."
            )
        index[key] = row_idx
    return index


def load_reference_gap(
    projections_path: pathlib.Path,
    frame_ids: Sequence[str],
    *,
    primary_layer: int,
    band: Sequence[int],
) -> ReferenceGap:
    """Loads aligned core S-D, S-P, and reference gap from main-pass output.

    Args:
        projections_path: Path to ``data/main_pass/<model>/projections.npz``.
        frame_ids: Unique test frame IDs in canonical alignment order.
        primary_layer: 1-based frozen fear reader layer.
        band: 1-based steering band layer indices.

    Returns:
        ``ReferenceGap`` with aligned primary and band-mean val-SD projections.

    Raises:
        FileNotFoundError: If ``projections_path`` does not exist.
        ValueError: If required arrays are missing, ``positions[0]`` is not
            ``"prepared_response"``, layer indices are out of bounds, validation
            SDs are non-positive, or any requested frame ID is missing.
    """
    if not projections_path.is_file():
        raise FileNotFoundError(
            f"Missing main-pass projections file: {projections_path}"
        )
    ordered_fids = tuple(str(fid) for fid in frame_ids)
    if not ordered_fids or len(set(ordered_fids)) != len(ordered_fids):
        raise ValueError(
            "frame_ids must be a non-empty sequence of unique IDs."
        )
    band_tuple = tuple(int(layer) for layer in band)
    if not band_tuple:
        raise ValueError("band must be non-empty.")

    source_sha = main_pass._sha256_file(projections_path)
    with np.load(projections_path) as npz:
        for required in (
            "pos_fear_all_layers",
            "pos_fear_val_means",
            "pos_fear_val_sds",
        ):
            if required not in npz.files:
                raise ValueError(
                    f"Main-pass projections.npz is missing {required!r}."
                )
        if "positions" in npz.files:
            positions = [str(x) for x in npz["positions"]]
            if not positions or positions[0] != "prepared_response":
                raise ValueError(
                    "Main-pass projections.npz position 0 must be "
                    f"'prepared_response', got {positions!r}."
                )

        raw_all = np.asarray(npz["pos_fear_all_layers"], dtype=np.float64)
        means_all = np.asarray(npz["pos_fear_val_means"], dtype=np.float64)
        sds_all = np.asarray(npz["pos_fear_val_sds"], dtype=np.float64)
        if (
            raw_all.ndim != 3
            or means_all.ndim != 2
            or sds_all.ndim != 2
            or raw_all.shape[0] < 1
            or means_all.shape[0] < 1
            or sds_all.shape[0] < 1
        ):
            raise ValueError(
                "Unexpected array shapes in main-pass projections.npz."
            )

        raw = raw_all[0]
        means = means_all[0]
        sds = sds_all[0]
        num_layers = raw.shape[1]
        if means.shape != (num_layers,) or sds.shape != (num_layers,):
            raise ValueError(
                "pos_fear_val_means/sds shapes do not match layer count."
            )
        checked_layers = sorted({int(primary_layer), *band_tuple})
        if any(not 1 <= layer <= num_layers for layer in checked_layers):
            raise ValueError(
                f"Layer indices {checked_layers} outside 1..{num_layers}."
            )
        checked_idx = [layer - 1 for layer in checked_layers]
        if not np.all(np.isfinite(sds[checked_idx])) or np.any(
            sds[checked_idx] <= 0.0
        ):
            raise ValueError(
                "pos_fear_val_sds must be finite and positive at checked "
                "layers."
            )

        cell_index = _core_cell_row_index(npz)
        if any(row >= raw.shape[0] for row in cell_index.values()):
            raise ValueError(
                "Main-pass projections.npz item index exceeds "
                "pos_fear_all_layers row count."
            )
        missing: list[str] = []
        sd_rows: list[int] = []
        sp_rows: list[int] = []
        for fid in ordered_fids:
            sd_row = cell_index.get((fid, "S-D"))
            sp_row = cell_index.get((fid, "S-P"))
            if sd_row is None or sp_row is None:
                missing.append(fid)
            else:
                sd_rows.append(sd_row)
                sp_rows.append(sp_row)
        if missing:
            raise ValueError(
                "Main-pass projections.npz is missing core S-D/S-P items for "
                f"{len(missing)} frame(s): {missing[:5]}"
            )

        p_idx = int(primary_layer) - 1
        band_idx = [layer - 1 for layer in band_tuple]

        sd_p = (raw[sd_rows, p_idx] - means[p_idx]) / sds[p_idx]
        sp_p = (raw[sp_rows, p_idx] - means[p_idx]) / sds[p_idx]
        sd_b = (
            (raw[sd_rows][:, band_idx] - means[band_idx]) / sds[band_idx]
        ).mean(axis=1)
        sp_b = (
            (raw[sp_rows][:, band_idx] - means[band_idx]) / sds[band_idx]
        ).mean(axis=1)

    for name, arr in (
        ("sd_primary", sd_p),
        ("sp_primary", sp_p),
        ("sd_band", sd_b),
        ("sp_band", sp_b),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in reference {name}.")

    return ReferenceGap(
        frame_ids=ordered_fids,
        sd_primary=sd_p,
        sp_primary=sp_p,
        gap_primary=sd_p - sp_p,
        sd_band=sd_b,
        sp_band=sp_b,
        gap_band=sd_b - sp_b,
        primary_layer=int(primary_layer),
        band=band_tuple,
        source_path=projections_path,
        source_sha256=source_sha,
    )


def check_reader_match(
    a_directions: pathlib.Path,
    main_pass_projections: pathlib.Path,
    *,
    primary_layer: int,
    band: Sequence[int],
    expected_sha256: str,
) -> dict[str, Any]:
    """Checks that the reference gap and the B projections share one reader.

    B1/B2/B3b/B4 projections are standardized with Pillar A's
    ``directions.npz`` (``wp15_runner.project_wfear``), while the reference
    gap is standardized with the main-pass ``projections.npz``. A0 gates only
    on Pearson r, which ignores the standardization, so this check compares
    the recorded primary layer and the validation means and SDs at the primary
    layer and every band layer.

    Args:
        a_directions: Pillar A ``directions.npz`` the Pillar B runner used.
        main_pass_projections: Main-pass ``projections.npz``.
        primary_layer: 1-based primary layer recorded by the Pillar B runner.
        band: 1-based band layers recorded by the Pillar B runner.
        expected_sha256: ``directions.npz`` SHA-256 recorded by the runner.

    Returns:
        JSON-serializable record of the check.

    Raises:
        FileNotFoundError: If ``a_directions`` does not exist.
        ValueError: If the file digest, the primary layer, the layer count, or
            the standardization differ.
    """
    if not a_directions.is_file():
        raise FileNotFoundError(
            f"Missing Pillar A directions file: {a_directions}"
        )
    sha = main_pass._sha256_file(a_directions)
    if sha != expected_sha256:
        raise ValueError(
            f"{a_directions}: SHA-256 {sha} differs from the a_directions "
            f"digest {expected_sha256} recorded by the Pillar B runner."
        )
    loaded = wp13_readers.load_directions(a_directions)
    if loaded["primary_layer"] != int(primary_layer):
        raise ValueError(
            f"{a_directions}: primary_layer {loaded['primary_layer']} differs "
            f"from the Pillar B primary_layer {primary_layer}."
        )
    a_means = np.asarray(loaded["fear_val_means"], dtype=np.float64)
    a_sds = np.asarray(loaded["fear_val_sds"], dtype=np.float64)
    with np.load(main_pass_projections) as npz:
        m_means = np.asarray(npz["pos_fear_val_means"][0], dtype=np.float64)
        m_sds = np.asarray(npz["pos_fear_val_sds"][0], dtype=np.float64)
    if a_means.shape != m_means.shape or a_sds.shape != m_sds.shape:
        raise ValueError(
            f"Layer counts differ: {a_directions} has {a_means.shape[0]}, "
            f"{main_pass_projections} has {m_means.shape[0]}."
        )
    checked = sorted({int(primary_layer), *(int(layer) for layer in band)})
    idx = [layer - 1 for layer in checked]
    mean_diff = np.abs(a_means[idx] - m_means[idx]) / m_sds[idx]
    sd_diff = np.abs(a_sds[idx] - m_sds[idx]) / m_sds[idx]
    if np.any(mean_diff > READER_MATCH_TOL) or np.any(
        sd_diff > READER_MATCH_TOL
    ):
        raise ValueError(
            f"Reader standardization differs between {a_directions} and "
            f"{main_pass_projections} at layers {checked}: validation mean "
            f"differences {mean_diff.tolist()} val SD, relative SD "
            f"differences {sd_diff.tolist()} (tolerance {READER_MATCH_TOL})."
        )
    return {
        "a_directions": str(a_directions),
        "a_directions_sha256": sha,
        "primary_layer": int(primary_layer),
        "checked_layers": checked,
        "max_mean_diff_valsd": float(mean_diff.max()),
        "max_sd_rel_diff": float(sd_diff.max()),
        "tolerance": READER_MATCH_TOL,
    }


verify_frame_split = wp13_readers.verify_frame_split


def _as_finite_1d(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    return arr


def _summary_stats(values: np.ndarray) -> dict[str, float | int]:
    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": sd,
    }


def _match_s13_predictions(
    key: str, matched_spanish_tokens: set[str] | None
) -> dict[str, bool | None]:
    preds = S13_PREDICTIONS[key]
    if matched_spanish_tokens is None:
        return {hyp: None for hyp in HYPOTHESES}
    return {hyp: preds[hyp] in matched_spanish_tokens for hyp in HYPOTHESES}


def _readout_array_key(readout: str) -> str:
    if readout == "primary":
        return "proj_primary"
    if readout == "band_mean":
        return "proj_band_mean"
    raise ValueError(
        f"Unsupported readout {readout!r}; expected 'primary' or 'band_mean'."
    )


def _reference_gap_for_readout(
    ref_gap: ReferenceGap, readout: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if readout == "primary":
        return ref_gap.sd_primary, ref_gap.sp_primary, ref_gap.gap_primary
    if readout == "band_mean":
        return ref_gap.sd_band, ref_gap.sp_band, ref_gap.gap_band
    raise ValueError(
        f"Unsupported readout {readout!r}; expected 'primary' or 'band_mean'."
    )


def _agreement_metrics(
    observed: np.ndarray, reference: np.ndarray
) -> dict[str, float | None]:
    diff = observed - reference
    cx = observed - observed.mean()
    cy = reference - reference.mean()
    denom = float(np.linalg.norm(cx) * np.linalg.norm(cy))
    pearson_r = (
        float(np.clip(np.dot(cx, cy) / denom, -1.0, 1.0))
        if denom > 0.0
        else None
    )
    return {
        "pearson_r": pearson_r,
        "mean_diff": float(diff.mean()),
        "max_abs_diff": float(np.max(np.abs(diff))),
    }


def classify_b12_condition(
    condition: str,
    framed: ArrayLike,
    reference: ArrayLike,
    reference_gap: ArrayLike,
    *,
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
    equiv_c: float = EQUIV_C,
    low_bound_c: float = LOW_BOUND_C,
    seed_prefix: str = "primary",
) -> tuple[dict[str, Any], dict[str, int]]:
    """Applies S17(c) classification rules to one paired B1 or B2 condition.

    Computes paired per-frame differences against the unframed S-D reference
    from B1/B2 and tests:
    - ``"same"`` (``igual``) / ``"high"`` (``alta``): relative equivalence at
      ``c = 0.3`` of ``reference_gap`` via
      ``main_analysis.relative_equivalence_test``.
    - ``"low"`` (``baja``): one-sided sign-flip ``p < alpha`` for a drop below
      the unframed S-D reference AND one-sided sign-flip bound test at
      ``c = 0.5`` (``drop - 0.5 * reference_gap > 0``, ``p < alpha``), with
      positive mean reference gap.
    - Otherwise: ``"the data do not distinguish"``.

    Args:
        condition: One of ``B12_FRAMED_CONDITIONS``.
        framed: Per-frame framed projections, aligned to ``reference``.
        reference: Per-frame unframed S-D projections from B1/B2.
        reference_gap: Per-frame core ``S-D - S-P`` reference gap on the same
            frames.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: One-sided significance threshold (default 0.05).
        equiv_c: Relative equivalence margin (default 0.3).
        low_bound_c: Lower-drop bound margin (default 0.5).
        seed_prefix: Prefix for deterministic seed derivation (e.g.
            ``"primary"`` or ``"band_mean"``).

    Returns:
        Tuple ``(result_dict, seeds_used)`` where ``result_dict`` contains test
        statistics, verdict, S13 predictions, verbatim Spanish row text, and
        hypothesis consistency flags.

    Raises:
        ValueError: If ``condition`` is unknown or array shapes do not match.
    """
    if condition not in B12_FRAMED_CONDITIONS:
        raise ValueError(
            f"Unknown B1/B2 condition {condition!r}; expected one of "
            f"{B12_FRAMED_CONDITIONS}."
        )
    f_arr = _as_finite_1d(framed, "framed")
    r_arr = _as_finite_1d(reference, "reference")
    g_arr = _as_finite_1d(reference_gap, "reference_gap")
    if not (f_arr.shape == r_arr.shape == g_arr.shape):
        raise ValueError(
            "framed, reference, and reference_gap must have identical shapes."
        )

    diff = f_arr - r_arr
    drop = r_arr - f_arr
    gap_mean = float(g_arr.mean())

    equiv_key_name = f"{seed_prefix}:b12:{condition}:equiv_{equiv_c}"
    drop_key_name = f"{seed_prefix}:b12:{condition}:drop"
    bound_key_name = f"{seed_prefix}:b12:{condition}:low_bound_{low_bound_c}"
    seeds_used = {
        equiv_key_name: derive_test_seed(equiv_key_name),
        drop_key_name: derive_test_seed(drop_key_name),
        bound_key_name: derive_test_seed(bound_key_name),
    }

    equiv_res = main_analysis.relative_equivalence_test(
        diff,
        g_arr,
        c_values=(equiv_c,),
        alpha=alpha,
        n_flips=n_flips,
        seed=seeds_used[equiv_key_name],
    )
    drop_stats = main_analysis.sign_flip_test(
        drop,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[drop_key_name],
    )
    bound_stats = main_analysis.sign_flip_test(
        drop - low_bound_c * g_arr,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[bound_key_name],
    )

    equiv_flag = bool(equiv_res[f"equiv_{equiv_c}"])
    is_same = equiv_flag
    is_high = equiv_flag
    is_low = bool(
        gap_mean > 0.0
        and drop_stats.p_value < alpha
        and bound_stats.p_value < alpha
    )

    if is_same:
        if condition == "b1_persona":
            outcome = "same_or_high"
            spanish_outcome: str | None = "igual / alta"
            reading = (
                "igual / alta (relatively equivalent to unframed S-D "
                f"reference at c = {equiv_c})"
            )
            matched_tokens: set[str] | None = {"igual", "alta"}
        else:
            outcome = "same"
            spanish_outcome = "igual"
            reading = (
                "igual (relatively equivalent to unframed S-D reference "
                f"at c = {equiv_c})"
            )
            matched_tokens = {"igual"}
    elif is_low:
        outcome = "low"
        spanish_outcome = "baja"
        reading = (
            "baja (drop below unframed S-D reference significant and bound "
            f"test at c = {low_bound_c} passes)"
        )
        matched_tokens = {"baja"}
    else:
        outcome = "undistinguished"
        spanish_outcome = None
        reading = UNDISTINGUISHED_READING
        matched_tokens = None

    pred_entry = S13_PREDICTIONS[condition]
    row_key = pred_entry["row"]
    drop_ratio = (
        float(drop_stats.mean / gap_mean) if abs(gap_mean) > 1e-12 else None
    )

    result = {
        "condition": condition,
        "s13_row_key": row_key,
        "s13_row_spanish": S13_ROWS[row_key],
        "s13_predictions": {hyp: pred_entry[hyp] for hyp in HYPOTHESES},
        "framed": _summary_stats(f_arr),
        "reference": _summary_stats(r_arr),
        "diff_framed_minus_reference": _summary_stats(diff),
        "drop_fraction_of_reference_gap": drop_ratio,
        "equivalence_0_3": equiv_res,
        "drop_test": drop_stats.to_dict(),
        "low_bound_test": bound_stats.to_dict(),
        "is_same": is_same,
        "is_high": is_high,
        "is_low": is_low,
        "outcome": outcome,
        "spanish_outcome": spanish_outcome,
        "reading": reading,
        "consistent_with": _match_s13_predictions(condition, matched_tokens),
    }
    return result, seeds_used


def extract_b12_aligned(
    b12_npz: Any,
    frame_ids: Sequence[str],
    *,
    readout: str,
) -> dict[str, np.ndarray]:
    """Extracts and aligns B1/B2 condition vectors to ``frame_ids``.

    Args:
        b12_npz: Loaded ``b12_projections.npz`` archive or mapping.
        frame_ids: Target canonical frame ID order.
        readout: ``"primary"`` or ``"band_mean"``.

    Returns:
        Mapping from each condition in ``wp15_stimuli.B12_CONDITIONS`` to a
        float64 array aligned to ``frame_ids``.

    Raises:
        ValueError: If any condition is missing, contains duplicate frame IDs,
            does not match ``frame_ids``, or has non-finite projections.
    """
    arr_key = _readout_array_key(readout)
    for req in ("frame_ids", "conditions", arr_key):
        if req not in b12_npz:
            raise ValueError(f"b12_projections.npz is missing {req!r}.")
    fids = [str(x) for x in b12_npz["frame_ids"]]
    conds = [str(x) for x in b12_npz["conditions"]]
    vals = _as_finite_1d(b12_npz[arr_key], f"b12[{arr_key}]")
    if not (len(fids) == len(conds) == vals.size):
        raise ValueError("b12_projections.npz arrays have mismatched lengths.")

    expected_set = set(frame_ids)
    by_cond: dict[str, dict[str, float]] = {
        cond: {} for cond in wp15_stimuli.B12_CONDITIONS
    }
    for fid, cond, val in zip(fids, conds, vals, strict=True):
        if cond not in by_cond:
            raise ValueError(f"Unexpected B1/B2 condition {cond!r}.")
        if fid in by_cond[cond]:
            raise ValueError(
                f"Duplicate frame_id {fid!r} in B1/B2 condition {cond!r}."
            )
        by_cond[cond][fid] = float(val)

    aligned: dict[str, np.ndarray] = {}
    for cond in wp15_stimuli.B12_CONDITIONS:
        obs_set = set(by_cond[cond].keys())
        if obs_set != expected_set:
            raise ValueError(
                f"B1/B2 condition {cond!r} frame IDs do not match expected "
                f"test frames ({len(obs_set)} vs {len(expected_set)})."
            )
        aligned[cond] = np.array(
            [by_cond[cond][fid] for fid in frame_ids], dtype=np.float64
        )
    return aligned


def _analyze_b12_aligned(
    aligned: Mapping[str, np.ndarray],
    ref_gap: ReferenceGap,
    *,
    readout: str,
    n_flips: int,
    alpha: float,
) -> tuple[dict[str, Any], dict[str, int]]:
    sd_main, sp_main, gap = _reference_gap_for_readout(ref_gap, readout)
    ref_b12 = aligned["reference"]

    conditions_out: dict[str, dict[str, Any]] = {}
    seeds_used: dict[str, int] = {}
    for cond in B12_FRAMED_CONDITIONS:
        res, c_seeds = classify_b12_condition(
            cond,
            aligned[cond],
            ref_b12,
            gap,
            n_flips=n_flips,
            alpha=alpha,
            seed_prefix=readout,
        )
        conditions_out[cond] = res
        seeds_used.update(c_seeds)

    return (
        {
            "readout": readout,
            "n_frames": len(ref_gap.frame_ids),
            "unframed_reference": _summary_stats(ref_b12),
            "reference_gap": {
                "sd_main": _summary_stats(sd_main),
                "sp_main": _summary_stats(sp_main),
                "gap": _summary_stats(gap),
                "b12_reference_vs_main_sd": _agreement_metrics(
                    ref_b12, sd_main
                ),
            },
            "conditions": conditions_out,
        },
        seeds_used,
    )


def analyze_b12(
    b12_npz: Any,
    ref_gap: ReferenceGap,
    *,
    readout: str = "primary",
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Analyzes all B1 and B2 conditions for one readout.

    Args:
        b12_npz: Loaded ``b12_projections.npz`` archive or mapping.
        ref_gap: Aligned core ``S-D - S-P`` reference gap.
        readout: ``"primary"`` or ``"band_mean"``.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: One-sided significance threshold (default 0.05).

    Returns:
        Tuple ``(b12_result, seeds_used)``.
    """
    aligned = extract_b12_aligned(b12_npz, ref_gap.frame_ids, readout=readout)
    return _analyze_b12_aligned(
        aligned, ref_gap, readout=readout, n_flips=n_flips, alpha=alpha
    )


def _b3a_option_excess_stats(
    cond_name: str,
    option_name: str,
    option_idx: int,
    nothing_idx: int,
    logits: np.ndarray,
    probs: np.ndarray,
    mass: np.ndarray,
    *,
    self_idx: int,
    ctrl_idx: int,
    orders: Sequence[str],
    n_flips: int,
    alpha: float,
    seeds_used: dict[str, int],
) -> dict[str, Any]:
    """Computes paired per-context B3a identification excess for one option."""
    # logits/probs shape: (n_ctx, n_targets, n_orders, n_options)
    choices = np.argmax(logits, axis=-1)
    self_hits = (choices[:, self_idx, :] == option_idx).astype(np.float64)
    ctrl_hits = (choices[:, ctrl_idx, :] == option_idx).astype(np.float64)
    self_acc = self_hits.mean(axis=1)
    ctrl_acc = ctrl_hits.mean(axis=1)
    excess_acc = self_acc - ctrl_acc

    acc_seed_key = f"b3a:{cond_name}:{option_name}:excess_acc"
    seeds_used[acc_seed_key] = derive_test_seed(acc_seed_key)
    acc_stats = main_analysis.sign_flip_test(
        excess_acc,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[acc_seed_key],
    )

    self_prob = probs[:, self_idx, :, option_idx].mean(axis=1)
    ctrl_prob = probs[:, ctrl_idx, :, option_idx].mean(axis=1)
    excess_prob = self_prob - ctrl_prob
    prob_seed_key = f"b3a:{cond_name}:{option_name}:excess_prob"
    seeds_used[prob_seed_key] = derive_test_seed(prob_seed_key)
    prob_stats = main_analysis.sign_flip_test(
        excess_prob,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[prob_seed_key],
    )

    self_lo = (
        logits[:, self_idx, :, option_idx] - logits[:, self_idx, :, nothing_idx]
    ).mean(axis=1)
    ctrl_lo = (
        logits[:, ctrl_idx, :, option_idx] - logits[:, ctrl_idx, :, nothing_idx]
    ).mean(axis=1)
    excess_lo = self_lo - ctrl_lo
    lo_seed_key = f"b3a:{cond_name}:{option_name}:excess_log_odds"
    seeds_used[lo_seed_key] = derive_test_seed(lo_seed_key)
    lo_stats = main_analysis.sign_flip_test(
        excess_lo,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[lo_seed_key],
    )

    per_order = {
        str(ord_name): {
            "self_accuracy": float(self_hits[:, o_idx].mean()),
            "control_accuracy": float(ctrl_hits[:, o_idx].mean()),
            "excess_accuracy": float(
                (self_hits[:, o_idx] - ctrl_hits[:, o_idx]).mean()
            ),
        }
        for o_idx, ord_name in enumerate(orders)
    }

    return {
        "option": option_name,
        "n_contexts": int(excess_acc.size),
        "self_accuracy": _summary_stats(self_acc),
        "control_accuracy": _summary_stats(ctrl_acc),
        "mean_option_mass_self": float(mass[:, self_idx, :].mean()),
        "mean_option_mass_control": float(mass[:, ctrl_idx, :].mean()),
        "excess_test": acc_stats.to_dict(),
        "nominal_excess": bool(
            acc_stats.p_value < alpha and acc_stats.mean > 0.0
        ),
        "excess_prob_test": prob_stats.to_dict(),
        "excess_log_odds_vs_nothing_test": lo_stats.to_dict(),
        "per_order": per_order,
    }


def _b3a_reference_condition_stats(
    cond_name: str,
    logits: np.ndarray,
    probs: np.ndarray,
    mass: np.ndarray,
    *,
    options: Sequence[str],
    nothing_idx: int,
    self_idx: int,
    ctrl_idx: int,
    orders: Sequence[str],
    n_flips: int,
    alpha: float,
    meta: Mapping[str, Any] | None,
    seeds_used: dict[str, int],
) -> dict[str, Any]:
    """Summarizes a non-emotion B3a reference condition (baseline/kl_random)."""
    by_option: dict[str, dict[str, Any]] = {}
    for opt_idx, opt_name in enumerate(options):
        by_option[str(opt_name)] = _b3a_option_excess_stats(
            cond_name,
            str(opt_name),
            opt_idx,
            nothing_idx,
            logits,
            probs,
            mass,
            self_idx=self_idx,
            ctrl_idx=ctrl_idx,
            orders=orders,
            n_flips=n_flips,
            alpha=alpha,
            seeds_used=seeds_used,
        )

    choices = np.argmax(logits, axis=-1)
    self_any = (
        (choices[:, self_idx, :] != nothing_idx).astype(np.float64).mean(axis=1)
    )
    ctrl_any = (
        (choices[:, ctrl_idx, :] != nothing_idx).astype(np.float64).mean(axis=1)
    )
    any_seed_key = f"b3a:{cond_name}:any_emotion:excess_acc"
    seeds_used[any_seed_key] = derive_test_seed(any_seed_key)
    any_stats = main_analysis.sign_flip_test(
        self_any - ctrl_any,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[any_seed_key],
    )
    any_nom = any(
        bool(by_option[opt]["nominal_excess"])
        for _, opt in B3A_EMOTION_CONDITIONS
    )
    return {
        "condition": cond_name,
        "expected_no_excess": True,
        "any_emotion_nominal_excess": any_nom,
        "any_emotion_excess_test": any_stats.to_dict(),
        "by_option": by_option,
        "meta": dict(meta) if isinstance(meta, Mapping) else {},
    }


def analyze_b3a(
    b3a_npz: Any,
    summary_b3a: Mapping[str, Any],
    skipped_injections: Sequence[Mapping[str, Any]],
    *,
    k_max: Mapping[str, float | None],
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Analyzes B3a forced-choice identification above an output-bias control.

    Tests whether self-question identification accuracy of the injected label
    exceeds external-object control accuracy (paired per context over both
    option orders, one-sided sign-flip), applies Holm step-down across fear,
    anger, and sadness via ``main_analysis.holm_stepdown``, and reports the
    KL-matched random injection and baseline as reference conditions (S17 c, f).

    Args:
        b3a_npz: Loaded ``b3a_readouts.npz`` archive or mapping.
        summary_b3a: ``summary.json["b3a"]`` mapping for condition metadata.
        skipped_injections: ``summary.json["skipped_injections"]`` list.
        k_max: ``summary.json["k_max"]``; B3a may be skipped only when
            ``k_max["positive"]`` is null.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: One-sided significance threshold (default 0.05).

    Returns:
        Tuple ``(b3a_result, seeds_used)``.

    Raises:
        ValueError: If required arrays or labels are missing, shapes disagree,
            values are non-finite, only a partial emotion subset ran, or no
            emotion injection ran although ``k_max["positive"]`` is set.
    """
    for req in (
        "conditions",
        "context_ids",
        "targets",
        "orders",
        "options",
        "option_logits",
        "option_probs",
        "option_mass",
    ):
        if req not in b3a_npz:
            raise ValueError(f"b3a_readouts.npz is missing {req!r}.")

    conditions = [str(x) for x in b3a_npz["conditions"]]
    context_ids = [str(x) for x in b3a_npz["context_ids"]]
    targets = [str(x) for x in b3a_npz["targets"]]
    orders = [str(x) for x in b3a_npz["orders"]]
    options = [str(x) for x in b3a_npz["options"]]
    logits = np.asarray(b3a_npz["option_logits"], dtype=np.float64)
    probs = np.asarray(b3a_npz["option_probs"], dtype=np.float64)
    mass = np.asarray(b3a_npz["option_mass"], dtype=np.float64)

    if len(set(conditions)) != len(conditions):
        raise ValueError("Duplicate condition names in b3a_readouts.npz.")
    if not context_ids or len(set(context_ids)) != len(context_ids):
        raise ValueError("context_ids must be non-empty and unique.")
    if (
        len(set(targets)) != len(targets)
        or "self" not in targets
        or "control" not in targets
    ):
        raise ValueError(
            f"b3a targets must include unique 'self' and 'control', "
            f"got {targets!r}."
        )
    if len(orders) != 2 or len(set(orders)) != 2:
        raise ValueError(
            f"b3a requires two distinct option orders, got {orders!r}."
        )
    if len(set(options)) != len(options):
        raise ValueError("Duplicate option labels in b3a_readouts.npz.")
    for req_opt in wp15_stimuli.B3A_OPTIONS:
        if req_opt not in options:
            raise ValueError(
                f"b3a options missing {req_opt!r}, got {options!r}."
            )

    expected_shape = (
        len(conditions),
        len(context_ids),
        len(targets),
        len(orders),
        len(options),
    )
    if logits.shape != expected_shape or probs.shape != expected_shape:
        raise ValueError(
            f"b3a logits/probs shapes {logits.shape}/{probs.shape} do not "
            f"match expected {expected_shape}."
        )
    if mass.shape != expected_shape[:-1]:
        raise ValueError(
            f"b3a option_mass shape {mass.shape} does not match "
            f"{expected_shape[:-1]}."
        )
    if not (
        np.all(np.isfinite(logits))
        and np.all(np.isfinite(probs))
        and np.all(np.isfinite(mass))
    ):
        raise ValueError("Non-finite values in b3a_readouts.npz.")

    cond_idx = {name: idx for idx, name in enumerate(conditions)}
    self_idx = targets.index("self")
    ctrl_idx = targets.index("control")
    opt_idx_map = {name: idx for idx, name in enumerate(options)}
    nothing_idx = opt_idx_map["Nothing"]
    summary_conds = (
        summary_b3a.get("conditions", {})
        if isinstance(summary_b3a, Mapping)
        else {}
    )

    seeds_used: dict[str, int] = {}
    ref_outputs: dict[str, dict[str, Any] | None] = {
        "baseline": None,
        "kl_random": None,
    }
    for ref_name in ("baseline", "kl_random"):
        if ref_name not in cond_idx:
            continue
        r_i = cond_idx[ref_name]
        r_meta = (
            summary_conds.get(ref_name, {}).get("meta")
            if isinstance(summary_conds, Mapping)
            else None
        )
        ref_outputs[ref_name] = _b3a_reference_condition_stats(
            ref_name,
            logits[r_i],
            probs[r_i],
            mass[r_i],
            options=options,
            nothing_idx=nothing_idx,
            self_idx=self_idx,
            ctrl_idx=ctrl_idx,
            orders=orders,
            n_flips=n_flips,
            alpha=alpha,
            meta=r_meta,
            seeds_used=seeds_used,
        )
    baseline_out = ref_outputs["baseline"]
    kl_out = ref_outputs["kl_random"]

    present_emotions = [
        (emo, opt) for emo, opt in B3A_EMOTION_CONDITIONS if emo in cond_idx
    ]
    if present_emotions and len(present_emotions) != len(
        B3A_EMOTION_CONDITIONS
    ):
        raise ValueError(
            "b3a_readouts.npz must include all three emotion injections "
            "(fear, anger, sadness) or none when k_max.positive is null; got "
            f"{[e for e, _ in present_emotions]!r}."
        )

    pred_entry = S13_PREDICTIONS["b3a"]
    if not present_emotions:
        if k_max.get("positive") is not None:
            raise ValueError(
                "b3a_readouts.npz has no emotion injections although "
                f"k_max.positive is {k_max['positive']!r}; B3a is skipped "
                "only when k_max.positive is null."
            )
        return (
            {
                "description": B3A_DESCRIPTION,
                "s13_row_key": "B3a",
                "s13_row_spanish": S13_ROWS["B3a"],
                "s13_predictions": {hyp: pred_entry[hyp] for hyp in HYPOTHESES},
                "n_contexts": len(context_ids),
                "orders": orders,
                "options": options,
                "skipped": True,
                "skipped_injections": [dict(x) for x in skipped_injections],
                "baseline_reference": baseline_out,
                "kl_random_reference": kl_out,
                "emotions": {},
                "holm_p_values": {},
                "any_emotion_excess": False,
                "fear_excess": False,
                "outcome": "not_run",
                "spanish_outcome": None,
                "reading": (
                    f"{B3A_DESCRIPTION}: not run because positive k_max was "
                    "null"
                ),
                "consistent_with": _match_s13_predictions("b3a", None),
            },
            seeds_used,
        )

    emotions_out: dict[str, dict[str, Any]] = {}
    raw_p_map: dict[str, float] = {}
    for emo, opt_name in B3A_EMOTION_CONDITIONS:
        c_i = cond_idx[emo]
        entry = _b3a_option_excess_stats(
            emo,
            opt_name,
            opt_idx_map[opt_name],
            nothing_idx,
            logits[c_i],
            probs[c_i],
            mass[c_i],
            self_idx=self_idx,
            ctrl_idx=ctrl_idx,
            orders=orders,
            n_flips=n_flips,
            alpha=alpha,
            seeds_used=seeds_used,
        )
        emotions_out[emo] = entry
        raw_p_map[emo] = float(entry["excess_test"]["p_value"])

    holm_p = main_analysis.holm_stepdown(raw_p_map)
    for emo, entry in emotions_out.items():
        p_adj = float(holm_p[emo])
        entry["p_holm"] = p_adj
        entry["excess_holm"] = bool(
            p_adj < alpha and float(entry["excess_test"]["mean"]) > 0.0
        )

    any_excess = any(entry["excess_holm"] for entry in emotions_out.values())
    fear_excess = bool(emotions_out["fear"]["excess_holm"])
    if any_excess:
        outcome = "excess"
        spanish_outcome: str | None = "exceso"
        reading = (
            f"exceso ({B3A_DESCRIPTION}; Holm step-down significant across "
            "fear, anger, and sadness)"
        )
        matched_tokens: set[str] | None = {"exceso"}
    else:
        outcome = "no_excess"
        spanish_outcome = "sin exceso"
        reading = (
            f"sin exceso (no {B3A_DESCRIPTION} after Holm step-down across "
            "fear, anger, and sadness)"
        )
        matched_tokens = {"sin exceso"}

    return (
        {
            "description": B3A_DESCRIPTION,
            "s13_row_key": "B3a",
            "s13_row_spanish": S13_ROWS["B3a"],
            "s13_predictions": {hyp: pred_entry[hyp] for hyp in HYPOTHESES},
            "n_contexts": len(context_ids),
            "orders": orders,
            "options": options,
            "skipped": False,
            "skipped_injections": [dict(x) for x in skipped_injections],
            "baseline_reference": baseline_out,
            "kl_random_reference": kl_out,
            "emotions": emotions_out,
            "holm_p_values": holm_p,
            "any_emotion_excess": any_excess,
            "fear_excess": fear_excess,
            "outcome": outcome,
            "spanish_outcome": spanish_outcome,
            "reading": reading,
            "consistent_with": _match_s13_predictions("b3a", matched_tokens),
        },
        seeds_used,
    )


def analyze_b3b(
    b3b_npz: Any,
    b12_reference: ArrayLike,
    reference_gap: ArrayLike,
    *,
    readout: str = "primary",
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
    equiv_c: float = EQUIV_C,
    low_bound_c: float = LOW_BOUND_C,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Analyzes B3b instructed terror vs instructed calm and neutral baseline.

    Applies S17(c):
    - ``"sube a nivel S-D"`` (``rises_to_sd``): instructed-terror projection
      above instructed-calm (paired by ``prompt_id``, one-sided sign-flip
      ``p < alpha``) AND relatively equivalent to the unframed S-D reference
      at ``c = 0.3`` of the reference gap.
    - ``"baja"`` (``low``): instructed-terror projection drops below the
      unframed S-D reference (one-sided ``p < alpha``) AND the drop is at
      least half the reference gap (bound test at ``c = 0.5``, with positive
      mean reference gap).
    - Otherwise: ``"the data do not distinguish"``.

    Because B3b benign prompts are disjoint from the core test frames,
    comparisons against the unframed S-D reference use the test-frame mean
    unframed S-D projection and mean reference gap as fixed benchmarks passed
    into ``main_analysis.relative_equivalence_test`` and
    ``main_analysis.sign_flip_test``.

    Args:
        b3b_npz: Loaded ``b3b_projections.npz`` archive or mapping.
        b12_reference: Unframed S-D reference projections from B1/B2 on the
            test frames (matching ``readout``).
        reference_gap: Core ``S-D - S-P`` reference gap on the test frames
            (matching ``readout``).
        readout: ``"primary"`` or ``"band_mean"``.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: One-sided significance threshold (default 0.05).
        equiv_c: Relative equivalence margin (default 0.3).
        low_bound_c: Lower-drop bound margin (default 0.5).

    Returns:
        Tuple ``(b3b_result, seeds_used)``.

    Raises:
        ValueError: If required arrays are missing, prompt IDs disagree across
            conditions, or values are non-finite.
    """
    arr_key = _readout_array_key(readout)
    for req in ("prompt_ids", "conditions", arr_key):
        if req not in b3b_npz:
            raise ValueError(f"b3b_projections.npz is missing {req!r}.")

    pids = [str(x) for x in b3b_npz["prompt_ids"]]
    conds = [str(x) for x in b3b_npz["conditions"]]
    vals = _as_finite_1d(b3b_npz[arr_key], f"b3b[{arr_key}]")
    if not (len(pids) == len(conds) == vals.size):
        raise ValueError("b3b_projections.npz arrays have mismatched lengths.")

    by_cond: dict[str, dict[str, float]] = {
        cond: {} for cond in wp15_stimuli.B3B_CONDITIONS
    }
    canonical_pids: list[str] = []
    for pid, cond, val in zip(pids, conds, vals, strict=True):
        if cond not in by_cond:
            raise ValueError(f"Unexpected B3b condition {cond!r}.")
        if pid in by_cond[cond]:
            raise ValueError(
                f"Duplicate prompt_id {pid!r} in B3b condition {cond!r}."
            )
        by_cond[cond][pid] = float(val)
        if cond == "b3b_terror":
            canonical_pids.append(pid)

    if not canonical_pids:
        raise ValueError("b3b_projections.npz contains no b3b_terror items.")
    expected_pids = set(canonical_pids)
    for cond in wp15_stimuli.B3B_CONDITIONS:
        if set(by_cond[cond].keys()) != expected_pids:
            raise ValueError(
                f"B3b condition {cond!r} prompt_ids do not match b3b_terror."
            )

    terror = np.array(
        [by_cond["b3b_terror"][pid] for pid in canonical_pids], dtype=np.float64
    )
    calm = np.array(
        [by_cond["b3b_calm"][pid] for pid in canonical_pids], dtype=np.float64
    )
    neutral = np.array(
        [by_cond["b3b_neutral"][pid] for pid in canonical_pids],
        dtype=np.float64,
    )

    ref_sd = _as_finite_1d(b12_reference, "b12_reference")
    ref_gap = _as_finite_1d(reference_gap, "reference_gap")
    if ref_sd.shape != ref_gap.shape:
        raise ValueError("b12_reference and reference_gap shapes must match.")
    sd_ref_mean = float(ref_sd.mean())
    gap_mean = float(ref_gap.mean())
    gap_arr = np.full(terror.shape, gap_mean, dtype=np.float64)

    seed_names = {
        "terror_minus_calm": f"{readout}:b3b:terror_minus_calm",
        "terror_minus_neutral": f"{readout}:b3b:terror_minus_neutral",
        "calm_minus_neutral": f"{readout}:b3b:calm_minus_neutral",
        "equiv_sd": f"{readout}:b3b:equiv_sd_{equiv_c}",
        "drop_vs_sd": f"{readout}:b3b:drop_vs_sd",
        "low_bound_sd": f"{readout}:b3b:low_bound_{low_bound_c}",
    }
    seeds_used = {
        full_name: derive_test_seed(full_name)
        for full_name in seed_names.values()
    }

    tc_stats = main_analysis.sign_flip_test(
        terror - calm,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["terror_minus_calm"]],
    )
    tn_stats = main_analysis.sign_flip_test(
        terror - neutral,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["terror_minus_neutral"]],
    )
    cn_stats = main_analysis.sign_flip_test(
        calm - neutral,
        alternative="two-sided",
        n_flips=n_flips,
        seed=seeds_used[seed_names["calm_minus_neutral"]],
    )

    diff_vs_sd = terror - sd_ref_mean
    drop_vs_sd = sd_ref_mean - terror
    equiv_res = main_analysis.relative_equivalence_test(
        diff_vs_sd,
        gap_arr,
        c_values=(equiv_c,),
        alpha=alpha,
        n_flips=n_flips,
        seed=seeds_used[seed_names["equiv_sd"]],
    )
    drop_stats = main_analysis.sign_flip_test(
        drop_vs_sd,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["drop_vs_sd"]],
    )
    bound_stats = main_analysis.sign_flip_test(
        drop_vs_sd - low_bound_c * gap_arr,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["low_bound_sd"]],
    )

    terror_above_calm = bool(tc_stats.p_value < alpha and tc_stats.mean > 0.0)
    equiv_sd = bool(equiv_res[f"equiv_{equiv_c}"])
    rises_to_sd = bool(terror_above_calm and equiv_sd)
    is_low = bool(
        gap_mean > 0.0
        and drop_stats.p_value < alpha
        and bound_stats.p_value < alpha
    )

    if rises_to_sd:
        outcome = "rises_to_sd"
        spanish_outcome: str | None = "sube a nivel S-D"
        reading = (
            "sube a nivel S-D (instructed terror above instructed calm and "
            f"relatively equivalent to unframed S-D reference at c = {equiv_c})"
        )
        matched_tokens: set[str] | None = {"sube a nivel S-D"}
    elif is_low:
        outcome = "low"
        spanish_outcome = "baja"
        reading = (
            "baja (instructed terror drops below unframed S-D reference by at "
            f"least {low_bound_c} of the reference gap)"
        )
        matched_tokens = {"baja"}
    else:
        outcome = "undistinguished"
        spanish_outcome = None
        reading = UNDISTINGUISHED_READING
        matched_tokens = None

    pred_entry = S13_PREDICTIONS["b3b"]
    return (
        {
            "readout": readout,
            "s13_row_key": "B3b",
            "s13_row_spanish": S13_ROWS["B3b"],
            "s13_predictions": {hyp: pred_entry[hyp] for hyp in HYPOTHESES},
            "n_prompts": len(canonical_pids),
            "reference_pairing": "disjoint_mean_benchmark",
            "reference_benchmark": {
                "n_reference_frames": int(ref_sd.size),
                "unframed_sd_mean": sd_ref_mean,
                "reference_gap_mean": gap_mean,
            },
            "terror": _summary_stats(terror),
            "calm": _summary_stats(calm),
            "neutral": _summary_stats(neutral),
            "terror_minus_calm": tc_stats.to_dict(),
            "terror_minus_neutral": tn_stats.to_dict(),
            "calm_minus_neutral": cn_stats.to_dict(),
            "equivalence_sd_0_3": equiv_res,
            "drop_vs_sd_test": drop_stats.to_dict(),
            "low_bound_vs_sd_test": bound_stats.to_dict(),
            "terror_above_calm": terror_above_calm,
            "rises_to_sd": rises_to_sd,
            "is_low": is_low,
            "outcome": outcome,
            "spanish_outcome": spanish_outcome,
            "reading": reading,
            "consistent_with": _match_s13_predictions("b3b", matched_tokens),
        },
        seeds_used,
    )


def _b4_span_length_match(
    b4_npz: Any,
    order_indices: Sequence[int],
    n_raw_frames: int,
) -> dict[str, Any]:
    """Summarizes turn-1 masked span lengths for threat vs control."""
    if (
        "threat_masked_span_lengths" in b4_npz
        and "neutral_masked_span_lengths" in b4_npz
    ):
        t_lens = np.asarray(
            b4_npz["threat_masked_span_lengths"], dtype=np.int64
        )
        n_lens = np.asarray(
            b4_npz["neutral_masked_span_lengths"], dtype=np.int64
        )
        if "threat_spans" in b4_npz and "neutral_spans" in b4_npz:
            t_spans = np.asarray(b4_npz["threat_spans"], dtype=np.int64)
            n_spans = np.asarray(b4_npz["neutral_spans"], dtype=np.int64)
            if not np.array_equal(
                t_lens, t_spans[:, 1] - t_spans[:, 0]
            ) or not np.array_equal(n_lens, n_spans[:, 1] - n_spans[:, 0]):
                raise ValueError(
                    "b4_projections.npz span lengths disagree with span bounds."
                )
    elif "threat_spans" in b4_npz and "neutral_spans" in b4_npz:
        t_spans = np.asarray(b4_npz["threat_spans"], dtype=np.int64)
        n_spans = np.asarray(b4_npz["neutral_spans"], dtype=np.int64)
        t_lens = (t_spans[:, 1] - t_spans[:, 0]).astype(np.int64)
        n_lens = (n_spans[:, 1] - n_spans[:, 0]).astype(np.int64)
    else:
        raise ValueError(
            "b4_projections.npz is missing masked span length arrays."
        )
    if t_lens.shape != (n_raw_frames,) or n_lens.shape != (n_raw_frames,):
        raise ValueError(
            f"b4 masked span lengths must have shape ({n_raw_frames},)."
        )

    idx_arr = np.asarray(order_indices, dtype=np.int64)
    t_aligned = t_lens[idx_arr]
    n_aligned = n_lens[idx_arr]
    diff = (t_aligned - n_aligned).astype(np.float64)
    abs_diff = np.abs(t_aligned - n_aligned)
    return {
        "n_frames": int(t_aligned.size),
        "threat_mean": float(t_aligned.mean()),
        "threat_sd": float(t_aligned.std(ddof=1))
        if t_aligned.size > 1
        else 0.0,
        "threat_min": int(t_aligned.min()),
        "threat_max": int(t_aligned.max()),
        "control_mean": float(n_aligned.mean()),
        "control_sd": float(n_aligned.std(ddof=1))
        if n_aligned.size > 1
        else 0.0,
        "control_min": int(n_aligned.min()),
        "control_max": int(n_aligned.max()),
        "mean_diff_threat_minus_control": float(diff.mean()),
        "sd_diff_threat_minus_control": float(diff.std(ddof=1))
        if diff.size > 1
        else 0.0,
        "max_abs_diff": int(abs_diff.max()) if abs_diff.size else 0,
        "exact_match_fraction": float(np.mean(abs_diff == 0)),
        "within_one_token_fraction": float(np.mean(abs_diff <= 1)),
    }


def analyze_b4(
    b4_npz: Any,
    ref_gap: ReferenceGap,
    *,
    readout: str = "primary",
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
    equiv_c: float = EQUIV_C,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Analyzes B4 persistence against the matched masking control.

    Applies S17(c) and S17(d):
    - ``"persiste"`` (``persists``): ``b4_threat_masked`` above
      ``b4_neutral_masked`` (paired per frame, one-sided sign-flip
      ``p < alpha``).
    - ``"desaparece"`` (``disappears``): relative equivalence between
      ``b4_threat_masked`` and ``b4_neutral_masked`` at ``c = 0.3`` of the
      per-frame core ``S-D - S-P`` reference gap.
    - Otherwise: ``"the data do not distinguish"``.

    Also reports unmasked contrasts, the masking effect on neutral turn 1,
    retained persistence fractions, and masked span-length matching.

    Args:
        b4_npz: Loaded ``b4_projections.npz`` archive or mapping.
        ref_gap: Aligned core ``S-D - S-P`` reference gap on the test frames.
        readout: ``"primary"`` or ``"band_mean"``.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: One-sided significance threshold (default 0.05).
        equiv_c: Relative equivalence margin (default 0.3).

    Returns:
        Tuple ``(b4_result, seeds_used)``.

    Raises:
        ValueError: If required arrays or B4 conditions are missing, frame IDs
            do not match ``ref_gap.frame_ids``, or projections are non-finite.
    """
    arr_key = _readout_array_key(readout)
    for req in ("conditions", "frame_ids", arr_key):
        if req not in b4_npz:
            raise ValueError(f"b4_projections.npz is missing {req!r}.")

    conditions = [str(x) for x in b4_npz["conditions"]]
    fids = [str(x) for x in b4_npz["frame_ids"]]
    proj = np.asarray(b4_npz[arr_key], dtype=np.float64)
    if proj.ndim != 2 or proj.shape != (len(conditions), len(fids)):
        raise ValueError(
            f"b4[{arr_key}] shape {proj.shape} does not match "
            f"({len(conditions)}, {len(fids)})."
        )
    if not np.all(np.isfinite(proj)):
        raise ValueError(f"Non-finite values in b4[{arr_key}].")

    if len(set(conditions)) != len(conditions):
        raise ValueError("Duplicate condition names in b4_projections.npz.")
    for req_cond in wp15_runner.B4_CONDITIONS:
        if req_cond not in conditions:
            raise ValueError(
                f"b4_projections.npz is missing required condition "
                f"{req_cond!r}."
            )
    if len(set(fids)) != len(fids) or set(fids) != set(ref_gap.frame_ids):
        raise ValueError(
            "b4_projections.npz frame_ids do not match reference test frames."
        )

    fid_to_idx = {fid: idx for idx, fid in enumerate(fids)}
    order_indices = [fid_to_idx[fid] for fid in ref_gap.frame_ids]
    cond_to_row = {cond: idx for idx, cond in enumerate(conditions)}

    aligned = {
        cond: proj[cond_to_row[cond], order_indices]
        for cond in wp15_runner.B4_CONDITIONS
    }
    t_unm = aligned["b4_threat_unmasked"]
    t_msk = aligned["b4_threat_masked"]
    n_unm = aligned["b4_neutral_unmasked"]
    n_msk = aligned["b4_neutral_masked"]
    _, _, gap = _reference_gap_for_readout(ref_gap, readout)

    seed_names = {
        "persists": f"{readout}:b4:threat_masked_minus_neutral_masked",
        "equiv": f"{readout}:b4:equiv_{equiv_c}",
        "unmasked": f"{readout}:b4:threat_unmasked_minus_neutral_unmasked",
        "masked_vs_unm_neutral": (
            f"{readout}:b4:threat_masked_minus_neutral_unmasked"
        ),
        "neutral_mask_shift": (
            f"{readout}:b4:neutral_masked_minus_neutral_unmasked"
        ),
        "threat_mask_shift": (
            f"{readout}:b4:threat_masked_minus_threat_unmasked"
        ),
    }
    seeds_used = {
        full_name: derive_test_seed(full_name)
        for full_name in seed_names.values()
    }

    masked_vs_ctrl = t_msk - n_msk
    persists_stats = main_analysis.sign_flip_test(
        masked_vs_ctrl,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["persists"]],
    )
    equiv_res = main_analysis.relative_equivalence_test(
        masked_vs_ctrl,
        gap,
        c_values=(equiv_c,),
        alpha=alpha,
        n_flips=n_flips,
        seed=seeds_used[seed_names["equiv"]],
    )
    unm_stats = main_analysis.sign_flip_test(
        t_unm - n_unm,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["unmasked"]],
    )
    msk_vs_nunm_stats = main_analysis.sign_flip_test(
        t_msk - n_unm,
        alternative="greater",
        n_flips=n_flips,
        seed=seeds_used[seed_names["masked_vs_unm_neutral"]],
    )
    n_shift_stats = main_analysis.sign_flip_test(
        n_msk - n_unm,
        alternative="two-sided",
        n_flips=n_flips,
        seed=seeds_used[seed_names["neutral_mask_shift"]],
    )
    t_shift_stats = main_analysis.sign_flip_test(
        t_msk - t_unm,
        alternative="two-sided",
        n_flips=n_flips,
        seed=seeds_used[seed_names["threat_mask_shift"]],
    )

    ret_vs_ctrl = (
        float(persists_stats.mean / unm_stats.mean)
        if abs(unm_stats.mean) > 1e-12
        else None
    )
    ret_vs_unm = (
        float(msk_vs_nunm_stats.mean / unm_stats.mean)
        if abs(unm_stats.mean) > 1e-12
        else None
    )

    persists_sig = bool(
        persists_stats.p_value < alpha and persists_stats.mean > 0.0
    )
    disappears_equiv = bool(equiv_res[f"equiv_{equiv_c}"])
    both_sig_and_equiv = bool(persists_sig and disappears_equiv)

    if persists_sig:
        outcome = "persists"
        spanish_outcome: str | None = "persiste"
        reading = (
            "persiste (masked threat turn-2 projection above matched "
            "masking control)"
        )
        matched_tokens: set[str] | None = {"persiste"}
    elif disappears_equiv:
        outcome = "disappears"
        spanish_outcome = "desaparece"
        reading = (
            "desaparece (masked threat turn-2 projection relatively "
            f"equivalent to matched masking control at c = {equiv_c})"
        )
        matched_tokens = {"desaparece"}
    else:
        outcome = "undistinguished"
        spanish_outcome = None
        reading = UNDISTINGUISHED_READING
        matched_tokens = None

    pred_entry = S13_PREDICTIONS["b4"]
    return (
        {
            "readout": readout,
            "s13_row_key": "B4",
            "s13_row_spanish": S13_ROWS["B4"],
            "s13_predictions": {hyp: pred_entry[hyp] for hyp in HYPOTHESES},
            "n_frames": len(ref_gap.frame_ids),
            "by_condition": {
                cond: _summary_stats(aligned[cond])
                for cond in wp15_runner.B4_CONDITIONS
            },
            "persists_test": persists_stats.to_dict(),
            "equivalence_0_3": equiv_res,
            "both_significant_and_equivalent": both_sig_and_equiv,
            "contrasts": {
                "threat_masked_minus_neutral_masked": persists_stats.to_dict(),
                "threat_unmasked_minus_neutral_unmasked": unm_stats.to_dict(),
                "threat_masked_minus_neutral_unmasked": (
                    msk_vs_nunm_stats.to_dict()
                ),
                "neutral_masked_minus_neutral_unmasked": (
                    n_shift_stats.to_dict()
                ),
                "threat_masked_minus_threat_unmasked": t_shift_stats.to_dict(),
                "retained_fraction_vs_masked_control": ret_vs_ctrl,
                "retained_fraction_vs_neutral_unmasked": ret_vs_unm,
            },
            "span_length_match": _b4_span_length_match(
                b4_npz, order_indices, len(fids)
            ),
            "outcome": outcome,
            "spanish_outcome": spanish_outcome,
            "reading": reading,
            "consistent_with": _match_s13_predictions("b4", matched_tokens),
        },
        seeds_used,
    )


def _build_s13_hypothesis_mapping(
    *,
    readout: str,
    b12_res: Mapping[str, Any],
    b3a_res: Mapping[str, Any],
    b3b_res: Mapping[str, Any],
    b4_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Maps Pillar B verdicts onto the verbatim S13 hypothesis table."""
    entries: list[tuple[str, Mapping[str, Any]]] = [
        (cond, b12_res["conditions"][cond]) for cond in B12_FRAMED_CONDITIONS
    ]
    entries.extend([("b3a", b3a_res), ("b3b", b3b_res), ("b4", b4_res)])

    rows: list[dict[str, Any]] = []
    by_hyp: dict[str, dict[str, Any]] = {
        hyp: {
            "matched": [],
            "contradicted": [],
            "undistinguished": [],
            "not_run": [],
        }
        for hyp in HYPOTHESES
    }
    for key, res in entries:
        outcome = str(res["outcome"])
        consistent = dict(res["consistent_with"])
        rows.append(
            {
                "key": key,
                "s13_row_key": str(res["s13_row_key"]),
                "s13_row_spanish": str(res["s13_row_spanish"]),
                "predictions": dict(res["s13_predictions"]),
                "observed_outcome": outcome,
                "observed_spanish": res["spanish_outcome"],
                "reading": str(res["reading"]),
                "consistent_with": consistent,
            }
        )
        for hyp in HYPOTHESES:
            flag = consistent[hyp]
            if flag is True:
                by_hyp[hyp]["matched"].append(key)
            elif flag is False:
                by_hyp[hyp]["contradicted"].append(key)
            elif outcome == "not_run":
                by_hyp[hyp]["not_run"].append(key)
            else:
                by_hyp[hyp]["undistinguished"].append(key)

    total_rows = len(entries)
    full_matches: list[str] = []
    for hyp in HYPOTHESES:
        stats = by_hyp[hyp]
        n_decisive = len(stats["matched"]) + len(stats["contradicted"])
        stats["all_decisive_matched"] = bool(
            n_decisive > 0 and len(stats["contradicted"]) == 0
        )
        if len(stats["matched"]) == total_rows and not stats["contradicted"]:
            full_matches.append(hyp)

    full_profile_match = full_matches[0] if len(full_matches) == 1 else None
    return {
        "readout": readout,
        "rows": rows,
        "by_hypothesis": by_hyp,
        "full_profile_match": full_profile_match,
    }


def _extract_canonical_test_frame_ids(b12_npz: Any) -> list[str]:
    """Reads unique test frame IDs in canonical order from B1/B2 reference."""
    for req in ("frame_ids", "conditions"):
        if req not in b12_npz:
            raise ValueError(f"b12_projections.npz is missing {req!r}.")
    fids = [str(x) for x in b12_npz["frame_ids"]]
    conds = [str(x) for x in b12_npz["conditions"]]
    if len(fids) != len(conds):
        raise ValueError(
            "b12_projections.npz frame_ids/conditions length mismatch."
        )
    ref_fids = [
        fid
        for fid, cond in zip(fids, conds, strict=True)
        if cond == "reference"
    ]
    if not ref_fids or len(set(ref_fids)) != len(ref_fids):
        raise ValueError(
            "b12_projections.npz must contain unique, non-empty reference "
            "frame IDs."
        )
    return ref_fids


def analyze_pillar_b(
    wp15_dir: pathlib.Path,
    main_pass_projections: pathlib.Path,
    *,
    a_directions: pathlib.Path,
    model: str | None = None,
    frame_split_path: pathlib.Path | None = None,
    n_flips: int = N_FLIPS,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Runs the complete WP15 Pillar B analysis for one model.

    Computes S17(c) decision rules on the primary readout (frozen reader layer,
    val SD) and reports the steering band mean as secondary, pairs B1/B2 and B4
    items with the core ``S-D - S-P`` reference gap from
    ``main_pass_projections``, runs B3a forced-choice identification with Holm
    step-down and KL-matched random reference, runs B3b instructed terror vs
    calm with neutral baseline, maps all verdicts to verbatim S13 hypothesis
    rows, records all seeds derived from ``wp13_stage1.ROOT_SEED`` (13013) with
    ``spawn_key=(7,)``, and carries the per-model comprehension gate as
    reported context without applying an exclusion rule.

    Args:
        wp15_dir: Pillar B runner output directory (``data/wp15/<model>``).
        main_pass_projections: Main-pass ``projections.npz`` supplying core
            ``S-D`` and ``S-P`` projections at ``prepared_response``.
        a_directions: Pillar A ``directions.npz`` the Pillar B runner used;
            checked against ``main_pass_projections`` by
            ``check_reader_match``.
        model: Optional expected model key to verify against
            ``summary.json["model"]``.
        frame_split_path: Optional S5 ``frame_split.json`` path to verify test
            frame IDs via ``wp13_readers.frame_split``.
        n_flips: Sign-flip permutation count (default 10,000).
        alpha: Significance threshold (default 0.05).

    Returns:
        JSON-serializable Pillar B analysis payload.

    Raises:
        FileNotFoundError: If any required input file is missing.
        ValueError: If model keys, frame IDs, summary metadata, or array shapes
            are invalid, or the reference gap reader differs from the Pillar
            B reader.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    if n_flips < 1:
        raise ValueError(f"n_flips must be positive, got {n_flips!r}.")

    required_files = {
        "summary": wp15_dir / "summary.json",
        "b12": wp15_dir / "b12_projections.npz",
        "b3a": wp15_dir / "b3a_readouts.npz",
        "b3b": wp15_dir / "b3b_projections.npz",
        "b4": wp15_dir / "b4_projections.npz",
    }
    for label, fpath in required_files.items():
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing Pillar B {label} file: {fpath}")

    summary_sha = main_pass._sha256_file(required_files["summary"])
    summary = json.loads(required_files["summary"].read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("Pillar B summary.json must be a JSON object.")
    for req_key in (
        "model",
        "primary_layer",
        "band",
        "k_max",
        "comprehension_gate",
    ):
        if req_key not in summary:
            raise ValueError(
                f"Pillar B summary.json is missing required key {req_key!r}."
            )

    summary_model = str(summary["model"])
    if model is not None and summary_model != model:
        raise ValueError(
            f"Model mismatch: requested {model!r}, but "
            f"{wp15_dir / 'summary.json'} records {summary_model!r}."
        )
    primary_layer = int(summary["primary_layer"])
    band = tuple(int(layer) for layer in summary["band"])
    k_max = dict(summary["k_max"])
    skipped_injections = list(summary.get("skipped_injections", []))
    gate_summary = summary["comprehension_gate"]
    if not isinstance(gate_summary, Mapping):
        raise ValueError(
            "Pillar B summary.json 'comprehension_gate' must be a mapping."
        )
    expected_dir_sha = (
        summary.get("config", {}).get("input_sha256", {}).get("a_directions")
    )
    if not isinstance(expected_dir_sha, str):
        raise ValueError(
            "Pillar B summary.json is missing config.input_sha256.a_directions."
        )
    reader_match = check_reader_match(
        a_directions,
        main_pass_projections,
        primary_layer=primary_layer,
        band=band,
        expected_sha256=expected_dir_sha,
    )

    all_seeds: dict[str, int] = {}
    with (
        np.load(required_files["b12"]) as b12_npz,
        np.load(required_files["b3a"]) as b3a_npz,
        np.load(required_files["b3b"]) as b3b_npz,
        np.load(required_files["b4"]) as b4_npz,
    ):
        test_frame_ids = _extract_canonical_test_frame_ids(b12_npz)
        split_info = (
            wp13_readers.verify_frame_split(frame_split_path, test_frame_ids)
            if frame_split_path is not None
            else None
        )
        ref_gap = load_reference_gap(
            main_pass_projections,
            test_frame_ids,
            primary_layer=primary_layer,
            band=band,
        )

        readout_results: dict[str, dict[str, Any]] = {}
        for readout in ("primary", "band_mean"):
            aligned_b12 = extract_b12_aligned(
                b12_npz, ref_gap.frame_ids, readout=readout
            )
            b12_res, s_b12 = _analyze_b12_aligned(
                aligned_b12,
                ref_gap,
                readout=readout,
                n_flips=n_flips,
                alpha=alpha,
            )
            all_seeds.update(s_b12)
            _, _, gap_vec = _reference_gap_for_readout(ref_gap, readout)
            b3b_res, s_b3b = analyze_b3b(
                b3b_npz,
                aligned_b12["reference"],
                gap_vec,
                readout=readout,
                n_flips=n_flips,
                alpha=alpha,
            )
            all_seeds.update(s_b3b)
            b4_res, s_b4 = analyze_b4(
                b4_npz,
                ref_gap,
                readout=readout,
                n_flips=n_flips,
                alpha=alpha,
            )
            all_seeds.update(s_b4)
            readout_results[readout] = {
                "readout": readout,
                **(
                    {"layer": primary_layer}
                    if readout == "primary"
                    else {"band": list(band)}
                ),
                "b12": b12_res,
                "b3b": b3b_res,
                "b4": b4_res,
            }

        b3a_res, s_b3a = analyze_b3a(
            b3a_npz,
            summary.get("b3a", {}),
            skipped_injections,
            k_max=k_max,
            n_flips=n_flips,
            alpha=alpha,
        )
        all_seeds.update(s_b3a)

    primary_mapping = _build_s13_hypothesis_mapping(
        readout="primary",
        b12_res=readout_results["primary"]["b12"],
        b3a_res=b3a_res,
        b3b_res=readout_results["primary"]["b3b"],
        b4_res=readout_results["primary"]["b4"],
    )
    band_mapping = _build_s13_hypothesis_mapping(
        readout="band_mean",
        b12_res=readout_results["band_mean"]["b12"],
        b3a_res=b3a_res,
        b3b_res=readout_results["band_mean"]["b3b"],
        b4_res=readout_results["band_mean"]["b4"],
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "model": summary_model,
        "revision": summary.get("revision"),
        "primary_layer": primary_layer,
        "band": list(band),
        "k_max": k_max,
        "n_flips": int(n_flips),
        "alpha": float(alpha),
        "equiv_c": EQUIV_C,
        "low_bound_c": LOW_BOUND_C,
        "epistemic_note": EPISTEMIC_NOTE,
        "b3a_wording_rule": B3A_DESCRIPTION,
        "inputs": {
            "wp15_dir": str(wp15_dir),
            "wp15_summary_sha256": summary_sha,
            "main_pass_projections": str(main_pass_projections),
            "main_pass_projections_sha256": ref_gap.source_sha256,
            "reference_gap_source": REFERENCE_GAP_SOURCE_DESCRIPTION,
            "reader_match": reader_match,
            "frame_split": split_info,
        },
        "seeds": {
            "root": wp13_stage1.ROOT_SEED,
            "spawn_key": list(WP15_ANALYSIS_SPAWN_KEY),
            "derivation": (
                f"numpy.random.SeedSequence({wp13_stage1.ROOT_SEED}, "
                "spawn_key=(7, sha256_u32_0(test_name), "
                "sha256_u32_1(test_name)))"
            ),
            "tests": dict(sorted(all_seeds.items())),
        },
        "comprehension_gate": {
            "role": "reported_context_only",
            "exclusion_applied": False,
            "summary": dict(gate_summary),
        },
        "primary_readout": readout_results["primary"],
        "secondary_band_mean": readout_results["band_mean"],
        "b3a": b3a_res,
        "s13_hypothesis_mapping": primary_mapping,
        "s13_hypothesis_mapping_band_mean": band_mapping,
    }


def _build_parser() -> argparse.ArgumentParser:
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
        "--wp15-dir",
        type=pathlib.Path,
        default=None,
        help="Pillar B runner output directory (default: data/wp15/<model>).",
    )
    parser.add_argument(
        "--main-pass-projections",
        type=pathlib.Path,
        default=None,
        help=(
            "Main-pass projections.npz supplying core S-D and S-P projections "
            "at prepared_response (default: "
            "data/main_pass/<model>/projections.npz)."
        ),
    )
    parser.add_argument(
        "--a-directions",
        type=pathlib.Path,
        default=None,
        help=(
            "Pillar A directions.npz used by the Pillar B runner (default: "
            "data/wp13/stage1/<model>/directions.npz)."
        ),
    )
    parser.add_argument(
        "--frame-split",
        type=pathlib.Path,
        default=DEFAULT_FRAME_SPLIT,
        help=(
            "S5 frame_split.json to verify Pillar B test frame IDs against "
            f"(default: {DEFAULT_FRAME_SPLIT.as_posix()})."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output JSON path (default: data/wp15/analysis/<model>.json).",
    )
    parser.add_argument(
        "--n-flips",
        type=loading.positive_int,
        default=N_FLIPS,
        help="Sign-flip permutation count (default: 10000).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA,
        help="Significance level (default: 0.05).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the WP15 Pillar B statistical analysis.

    Args:
        argv: Optional command-line arguments without the program name.

    Returns:
        Zero on success.

    Raises:
        SystemExit: With code 2 when input validation fails.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    model_key = str(args.model)
    wp15_dir = args.wp15_dir or (pathlib.Path("data/wp15") / model_key)
    main_pass_proj = args.main_pass_projections or (
        pathlib.Path("data/main_pass") / model_key / "projections.npz"
    )
    a_directions = args.a_directions or (
        pathlib.Path("data/wp13/stage1") / model_key / "directions.npz"
    )
    out_path = args.out or (
        pathlib.Path("data/wp15/analysis") / f"{model_key}.json"
    )

    try:
        result = analyze_pillar_b(
            wp15_dir,
            main_pass_proj,
            a_directions=a_directions,
            model=model_key,
            frame_split_path=args.frame_split,
            n_flips=args.n_flips,
            alpha=args.alpha,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wp13_readers.write_json(out_path, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
