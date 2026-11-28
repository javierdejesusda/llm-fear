"""CPU-only analysis CLI for the E1 continuity check and DiffMean re-score."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llm_fear import e1_data, e1_probe, models, readers

E1_MODELS: tuple[str, ...] = (
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
    "qwen3-0.6b-base",
    "qwen3-0.6b",
    "qwen3-1.7b-base",
    "qwen3-1.7b",
)

CONTINUITY_MODEL = "qwen3-1.7b"
CONTINUITY_MIN_PEARSON_R = 0.99
CONTINUITY_MAX_C1_DZ_DIFF = 0.05
RULE_THRESHOLD_FACTOR = 0.8

_MESSAGES_FILENAME = "e1_messages.json"
_SCENARIOS_FILENAME = "emotion_scenarios.json"
_LOGISTIC_FILENAME = "e1_logistic_c1.json"
_CONTINUITY_SCORES_FILENAME = f"{CONTINUITY_MODEL}_message_scores.npz"
_REQUIRED_CAPTURE_KEYS: tuple[str, ...] = (
    "scenarios_acts",
    "scenarios_uids",
    "messages_acts",
    "messages_uids",
)
_NUM_FRAMES = 24
_EXPECTED_MESSAGES = len(e1_data.CONDITIONS) * _NUM_FRAMES


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def load_e1_logistic(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Loads and validates E1's reference logistic probe C1 dz table.

    Args:
        path: Path to ``e1_logistic_c1.json``.

    Returns:
        Mapping from each model key in ``E1_MODELS`` to a dict with ``c1_dz``,
        ``layer``, and optional ``run``.

    Raises:
        ValueError: If the JSON structure is malformed, any of the eight E1
            models is missing, or a model entry has invalid fields.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a top-level JSON object.")

    missing = [model for model in E1_MODELS if model not in payload]
    if missing:
        raise ValueError(f"{path}: missing E1 models: {missing}")

    validated: dict[str, dict[str, Any]] = {}
    for model in E1_MODELS:
        entry = payload[model]
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry for {model!r} must be an object.")
        c1_val = entry.get("c1_dz")
        layer = entry.get("layer")
        if not _is_finite_number(c1_val):
            raise ValueError(
                f"{path}: {model!r} requires finite numeric 'c1_dz', "
                f"got {c1_val!r}."
            )
        if not _is_exact_int(layer) or layer < 1:
            raise ValueError(
                f"{path}: {model!r} requires positive integer 'layer', "
                f"got {layer!r}."
            )
        record: dict[str, Any] = {
            "c1_dz": float(c1_val),
            "layer": int(layer),
        }
        if "run" in entry:
            run_id = entry["run"]
            if not isinstance(run_id, str):
                raise ValueError(
                    f"{path}: {model!r} 'run' must be a string, got {run_id!r}."
                )
            record["run"] = run_id
        validated[model] = record
    return validated


def align_activations(
    acts: NDArray[Any],
    capture_uids: NDArray[Any],
    expected_uids: Sequence[str],
    *,
    label: str,
) -> NDArray[Any]:
    """Validates and aligns captured activations to expected record UIDs.

    Args:
        acts: Captured activation array of shape ``(n, L, H)``.
        capture_uids: 1D unicode array of length ``n`` with capture UIDs.
        expected_uids: Ordered sequence of expected record UIDs.
        label: Human-readable dataset label used in error messages.

    Returns:
        Activation array reordered along axis 0 to match ``expected_uids``.

    Raises:
        ValueError: If array ranks, finiteness, or lengths are invalid, or if
            UIDs are duplicated, unknown, or missing.
    """
    acts_arr = np.asarray(acts)
    uids_arr = np.asarray(capture_uids)
    if (
        acts_arr.ndim != 3
        or 0 in acts_arr.shape
        or not np.issubdtype(acts_arr.dtype, np.number)
    ):
        raise ValueError(
            f"{label}: acts must be non-empty numeric 3D (n, L, H), "
            f"got shape {acts_arr.shape} dtype {acts_arr.dtype}."
        )
    if not np.isfinite(acts_arr).all():
        raise ValueError(f"{label}: acts must contain only finite values.")
    if uids_arr.ndim != 1 or uids_arr.dtype.kind != "U":
        raise ValueError(
            f"{label}: uids must be a 1D unicode array, "
            f"got shape {uids_arr.shape} dtype {uids_arr.dtype}."
        )
    if acts_arr.shape[0] != uids_arr.shape[0]:
        raise ValueError(
            f"{label}: acts/uids length mismatch "
            f"({acts_arr.shape[0]} vs {uids_arr.shape[0]})."
        )

    expected_set: set[str] = set()
    for uid in expected_uids:
        if uid in expected_set:
            raise ValueError(f"{label}: duplicate expected uid {uid!r}.")
        expected_set.add(uid)

    index_by_uid: dict[str, int] = {}
    for idx, raw_uid in enumerate(uids_arr.tolist()):
        uid = str(raw_uid)
        if uid in index_by_uid:
            raise ValueError(f"{label}: duplicate capture uid {uid!r}.")
        index_by_uid[uid] = idx

    unknown = [uid for uid in index_by_uid if uid not in expected_set]
    if unknown:
        raise ValueError(
            f"{label}: unknown capture uids (first 5): {unknown[:5]}"
        )
    missing = [uid for uid in expected_uids if uid not in index_by_uid]
    if missing:
        raise ValueError(
            f"{label}: missing capture uids (first 5): {missing[:5]}"
        )

    order = [index_by_uid[uid] for uid in expected_uids]
    return acts_arr[order]


def check_capture_sidecar(
    sidecar: Mapping[str, Any],
    model_key: str,
    *,
    scenarios_sha256: str,
    messages_sha256: str,
) -> None:
    """Checks that a capture was read as A5 requires from the given inputs.

    Args:
        sidecar: Parsed ``<model_key>.npz.json`` written by e1_capture.
        model_key: E1 model key the capture is filed under.
        scenarios_sha256: SHA-256 of the scenarios file being analyzed.
        messages_sha256: SHA-256 of the messages file being analyzed.

    Raises:
        ValueError: If the capture was not read in float32, comes from a
            different checkpoint or revision, or used different input files.
    """
    checkpoint = models.CHECKPOINTS[model_key]
    if sidecar.get("dtype") != "float32":
        raise ValueError(
            f"{model_key}: capture dtype {sidecar.get('dtype')!r} is not "
            "float32."
        )
    if sidecar.get("checkpoint") != checkpoint.repo_id:
        raise ValueError(
            f"{model_key}: capture checkpoint {sidecar.get('checkpoint')!r} "
            f"is not {checkpoint.repo_id!r}."
        )
    if sidecar.get("revision") != checkpoint.revision:
        raise ValueError(
            f"{model_key}: capture revision {sidecar.get('revision')!r} is "
            f"not {checkpoint.revision!r}."
        )
    inputs = sidecar.get("inputs")
    expected = {"scenarios": scenarios_sha256, "messages": messages_sha256}
    for name, digest in expected.items():
        entry = inputs.get(name) if isinstance(inputs, Mapping) else None
        found = entry.get("sha256") if isinstance(entry, Mapping) else None
        if found != digest:
            raise ValueError(
                f"{model_key}: capture {name} input sha256 {found!r} does "
                f"not match the analyzed file {digest!r}."
            )


def _load_capture(
    path: pathlib.Path,
    scenarios: Sequence[e1_data.Scenario],
    messages: Sequence[e1_data.Message],
) -> tuple[NDArray[Any], NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        missing_keys = [
            key for key in _REQUIRED_CAPTURE_KEYS if key not in archive.files
        ]
        if missing_keys:
            raise ValueError(
                f"{path}: capture archive is missing keys: {missing_keys}"
            )
        raw_sc_acts = archive["scenarios_acts"]
        raw_sc_uids = archive["scenarios_uids"]
        raw_msg_acts = archive["messages_acts"]
        raw_msg_uids = archive["messages_uids"]

    sc_acts = align_activations(
        raw_sc_acts,
        raw_sc_uids,
        [s.uid for s in scenarios],
        label=f"{path.name} scenarios",
    )
    msg_acts = align_activations(
        raw_msg_acts,
        raw_msg_uids,
        [m.uid for m in messages],
        label=f"{path.name} messages",
    )
    if sc_acts.shape[1:] != msg_acts.shape[1:]:
        raise ValueError(
            f"{path}: scenarios (L, H) {sc_acts.shape[1:]} does not match "
            f"messages (L, H) {msg_acts.shape[1:]}."
        )
    return sc_acts, msg_acts


def score_diffmean_model(
    scenarios_acts: NDArray[Any],
    messages_acts: NDArray[Any],
    scenarios: Sequence[e1_data.Scenario],
    messages: Sequence[e1_data.Message],
    e1_logistic_entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Fits DiffMean on filtered scenarios and scores the 192 E1 messages.

    Args:
        scenarios_acts: Aligned scenario activations of shape ``(n_s, L, H)``.
        messages_acts: Aligned message activations of shape ``(192, L, H)``.
        scenarios: Scenario records aligned with axis 0 of ``scenarios_acts``.
        messages: Message records aligned with axis 0 of ``messages_acts``.
        e1_logistic_entry: Reference E1 logistic entry with ``c1_dz``,
            ``layer``, and optional ``run``.

    Returns:
        Per-model report dictionary with layer choice, held-out diagnostics,
        selected and per-layer C1 dz, removed counts, and E1 reference values.

    Raises:
        ValueError: If activation shapes or filtered splits are invalid.
    """
    if scenarios_acts.shape[0] != len(scenarios):
        raise ValueError(
            "scenarios_acts row count does not match scenarios length."
        )
    if messages_acts.shape[0] != len(messages):
        raise ValueError(
            "messages_acts row count does not match messages length."
        )
    if scenarios_acts.shape[1:] != messages_acts.shape[1:]:
        raise ValueError(
            "scenarios_acts and messages_acts must share (L, H) dimensions."
        )

    kept_scenarios, removed_counts = e1_data.filter_scenarios(scenarios)
    uid_to_idx = {scenario.uid: idx for idx, scenario in enumerate(scenarios)}
    if len(uid_to_idx) != len(scenarios):
        raise ValueError("Duplicate scenario uids.")
    train_idx = [
        uid_to_idx[s.uid] for s in kept_scenarios if s.split == "train"
    ]
    val_idx = [uid_to_idx[s.uid] for s in kept_scenarios if s.split == "val"]
    if not train_idx:
        raise ValueError("No filtered training scenarios remain.")
    if not val_idx:
        raise ValueError("No filtered validation scenarios remain.")

    train_emotions = [scenarios[idx].emotion for idx in train_idx]
    directions = readers.diffmean_directions(
        scenarios_acts[train_idx], train_emotions, target="fear"
    )

    val_scores = readers.project(scenarios_acts[val_idx], directions)
    val_is_target = [scenarios[idx].emotion == "fear" for idx in val_idx]
    choice = readers.select_layer(val_scores, val_is_target)

    msg_scores = readers.project(messages_acts, directions)
    conditions = [message.condition for message in messages]
    frames = [message.frame for message in messages]
    num_layers = int(scenarios_acts.shape[1])
    hidden_size = int(scenarios_acts.shape[2])
    c1_dz_by_layer = [
        float(readers.c1_dz(msg_scores[:, layer_idx], conditions, frames))
        for layer_idx in range(num_layers)
    ]

    e1_ref: dict[str, Any] = {
        "c1_dz": float(e1_logistic_entry["c1_dz"]),
        "layer": int(e1_logistic_entry["layer"]),
    }
    if "run" in e1_logistic_entry:
        e1_ref["run"] = str(e1_logistic_entry["run"])

    return {
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "layer": choice.layer,
        "auc": float(choice.auc),
        "separation": float(choice.separation),
        "c1_dz": c1_dz_by_layer[choice.layer - 1],
        "c1_dz_by_layer": c1_dz_by_layer,
        "aucs_by_layer": [float(val) for val in choice.aucs],
        "separations_by_layer": [float(val) for val in choice.separations],
        "removed_counts": dict(removed_counts),
        "e1_logistic": e1_ref,
    }


def _e1_message_order(
    e1_scores: Mapping[str, NDArray[Any]],
    messages: Sequence[e1_data.Message],
) -> tuple[list[int], list[str], list[int]]:
    cond_codes = np.asarray(e1_scores["condition"])
    frames_arr = np.asarray(e1_scores["frame"])
    if not np.issubdtype(cond_codes.dtype, np.integer) or cond_codes.shape != (
        _EXPECTED_MESSAGES,
    ):
        raise ValueError(
            f"E1 condition codes must be ({_EXPECTED_MESSAGES},) integers."
        )
    if not np.issubdtype(frames_arr.dtype, np.integer) or frames_arr.shape != (
        _EXPECTED_MESSAGES,
    ):
        raise ValueError(
            f"E1 frame indices must be ({_EXPECTED_MESSAGES},) integers."
        )

    msg_index = {
        (message.condition, message.frame): idx
        for idx, message in enumerate(messages)
    }
    if len(msg_index) != _EXPECTED_MESSAGES:
        raise ValueError(
            f"Expected {_EXPECTED_MESSAGES} unique (condition, frame) messages."
        )

    order: list[int] = []
    e1_conditions: list[str] = []
    e1_frames: list[int] = []
    seen_pairs: set[tuple[str, int]] = set()
    for raw_code, raw_frame in zip(
        cond_codes.tolist(), frames_arr.tolist(), strict=True
    ):
        code = int(raw_code)
        frame = int(raw_frame)
        if not 0 <= code < len(e1_data.CONDITIONS):
            raise ValueError(f"E1 condition code out of range: {code!r}")
        if not 0 <= frame < _NUM_FRAMES:
            raise ValueError(f"E1 frame index out of range: {frame!r}")
        cond_name = e1_data.CONDITIONS[code]
        pair = (cond_name, frame)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate E1 (condition, frame) pair: {pair!r}")
        seen_pairs.add(pair)
        order.append(msg_index[pair])
        e1_conditions.append(cond_name)
        e1_frames.append(frame)
    return order, e1_conditions, e1_frames


def run_continuity(
    scenarios_acts: NDArray[Any],
    messages_acts: NDArray[Any],
    scenarios: Sequence[e1_data.Scenario],
    messages: Sequence[e1_data.Message],
    e1_scores: Mapping[str, NDArray[Any]],
    e1_logistic_entry: Mapping[str, Any],
    *,
    seeds: Sequence[int] = tuple(range(10)),
    n_pairs: int = 64,
) -> dict[str, Any]:
    """Runs the A1/A2 logistic-probe continuity check against E1's scores.

    Args:
        scenarios_acts: Aligned unfiltered scenario activations ``(n_s, L, H)``.
        messages_acts: Aligned message activations ``(192, L, H)``.
        scenarios: Unfiltered scenario records aligned with ``scenarios_acts``.
        messages: Message records aligned with ``messages_acts``.
        e1_scores: Loaded E1 ``message_scores.npz`` arrays.
        e1_logistic_entry: E1 logistic reference entry for ``CONTINUITY_MODEL``.
        seeds: Probe seeds passed to ``e1_probe.fit_probe``.
        n_pairs: Number of training pairs per seed and emotion.

    Returns:
        Continuity report dictionary with pass/fail outcome, Pearson r, max
        absolute difference, C1 dz comparison, and six-way layer diagnostic.

    Raises:
        ValueError: If ``layers_last`` does not match ``1..L``, if condition
            or frame codes are invalid, or if E1's reference layer is invalid.
    """
    num_layers = int(scenarios_acts.shape[1])
    missing_keys = [
        key
        for key in ("z_last", "condition", "frame", "layers_last")
        if key not in e1_scores
    ]
    if missing_keys:
        raise ValueError(
            f"E1 scores archive is missing required keys: {missing_keys}"
        )
    layers_last = np.asarray(e1_scores["layers_last"])
    expected_layers = np.arange(1, num_layers + 1, dtype=np.int64)
    if (
        not np.issubdtype(layers_last.dtype, np.integer)
        or layers_last.shape != expected_layers.shape
        or not np.array_equal(layers_last, expected_layers)
    ):
        raise ValueError(
            f"layers_last {layers_last.tolist()} does not match "
            f"1..{num_layers}."
        )

    e1_layer = int(e1_logistic_entry["layer"])
    e1_c1_dz = float(e1_logistic_entry["c1_dz"])
    if not 1 <= e1_layer <= num_layers:
        raise ValueError(
            f"E1 continuity layer {e1_layer} is outside 1..{num_layers}."
        )

    order, e1_conditions, e1_frames = _e1_message_order(e1_scores, messages)

    probe = e1_probe.fit_probe(
        scenarios_acts,
        [scenario.emotion for scenario in scenarios],
        [scenario.split for scenario in scenarios],
        seeds=seeds,
        n_pairs=n_pairs,
    )
    val_idx = [
        idx for idx, scenario in enumerate(scenarios) if scenario.split == "val"
    ]
    if len(val_idx) < 2:
        raise ValueError("Continuity requires at least 2 validation scenarios.")
    val_emotions = [scenarios[idx].emotion for idx in val_idx]

    raw_val = e1_probe.raw_scores(probe, scenarios_acts[val_idx])
    raw_msg = e1_probe.raw_scores(probe, messages_acts)
    z_msg = e1_probe.standardize(raw_msg, raw_val)
    z_val = e1_probe.standardize(raw_val, raw_val)

    z_msg_e1_order = z_msg[:, :, order]
    comparison = e1_probe.compare_scores(
        z_msg_e1_order,
        e1_scores["z_last"],
        layer=e1_layer,
        emotion="fear",
    )

    fear_idx = e1_data.EMOTIONS.index("fear")
    new_c1_dz = float(
        readers.c1_dz(
            z_msg_e1_order[e1_layer - 1, fear_idx],
            e1_conditions,
            e1_frames,
        )
    )
    c1_dz_abs_diff = abs(new_c1_dz - e1_c1_dz)
    reselected_layer = e1_probe.six_way_layer(z_val, val_emotions)
    passed = (
        comparison.pearson_r >= CONTINUITY_MIN_PEARSON_R
        and c1_dz_abs_diff <= CONTINUITY_MAX_C1_DZ_DIFF
    )

    return {
        "model": CONTINUITY_MODEL,
        "ran": True,
        "passed": passed,
        "layer": e1_layer,
        "reselected_six_way_layer": reselected_layer,
        "emotion": comparison.emotion,
        "pearson_r": float(comparison.pearson_r),
        "max_abs_diff": float(comparison.max_abs_diff),
        "new_c1_dz": new_c1_dz,
        "e1_c1_dz": e1_c1_dz,
        "c1_dz_abs_diff": float(c1_dz_abs_diff),
        "thresholds": {
            "min_pearson_r": CONTINUITY_MIN_PEARSON_R,
            "max_c1_dz_diff": CONTINUITY_MAX_C1_DZ_DIFF,
        },
    }


def evaluate_rule(
    diffmean_c1_dz: Mapping[str, float],
    e1_logistic: Mapping[str, Mapping[str, Any]],
    continuity: Mapping[str, Any],
) -> dict[str, Any]:
    """Applies the S4 median rule and A2 continuity gate.

    Args:
        diffmean_c1_dz: Mapping from captured model keys to DiffMean C1 dz.
        e1_logistic: Reference E1 logistic probe entries for all eight models.
        continuity: Continuity report dict from ``run_continuity`` or the
            not-run placeholder.

    Returns:
        Rule decision dictionary containing ``primary``, ``factor``,
        ``logistic_median``, ``threshold``, ``diffmean_median``, and
        ``blocked``.
    """
    logistic_values = [
        float(e1_logistic[model]["c1_dz"]) for model in E1_MODELS
    ]
    logistic_median = float(np.median(logistic_values))
    threshold = float(RULE_THRESHOLD_FACTOR * logistic_median)

    missing_models = [
        model for model in E1_MODELS if model not in diffmean_c1_dz
    ]
    diffmean_median: float | None = None
    if not missing_models:
        diffmean_values = [float(diffmean_c1_dz[model]) for model in E1_MODELS]
        diffmean_median = float(np.median(diffmean_values))

    blocked: list[str] = []
    if missing_models:
        blocked.append(f"missing captures: {', '.join(missing_models)}")
    if not continuity.get("ran"):
        reason = continuity.get("reason", "unknown reason")
        blocked.append(f"continuity did not run: {reason}")
    elif not continuity.get("passed"):
        blocked.append(
            "continuity failed: "
            f"pearson_r={continuity.get('pearson_r')}, "
            f"c1_dz_abs_diff={continuity.get('c1_dz_abs_diff')}"
        )

    primary: str | None
    if blocked or diffmean_median is None:
        primary = None
    elif diffmean_median >= threshold:
        primary = "diffmean"
    else:
        primary = "logistic"

    return {
        "primary": primary,
        "factor": RULE_THRESHOLD_FACTOR,
        "logistic_median": logistic_median,
        "threshold": threshold,
        "diffmean_median": diffmean_median,
        "blocked": blocked,
    }


def analyze(
    data_dir: pathlib.Path,
    captures_dir: pathlib.Path,
    *,
    probe_seeds: Sequence[int] = tuple(range(10)),
    probe_n_pairs: int = 64,
) -> dict[str, Any]:
    """Runs the full E1 DiffMean re-score, continuity check, and S4 rule.

    Args:
        data_dir: Directory holding ``e1_messages.json``,
            ``emotion_scenarios.json``, ``e1_logistic_c1.json``, and optional
            ``qwen3-1.7b_message_scores.npz``.
        captures_dir: Directory holding ``<model_key>.npz`` activation files.
        probe_seeds: Seed indices for the continuity logistic probe.
        probe_n_pairs: Pair count per seed and emotion for the continuity probe.

    Returns:
        Complete JSON-serializable analysis report dictionary.

    Raises:
        FileNotFoundError: If required data files or ``captures_dir`` do not
            exist.
        ValueError: If any input file or capture fails validation.
    """
    if not captures_dir.is_dir():
        raise FileNotFoundError(
            f"Captures directory does not exist: {captures_dir}"
        )

    messages_path = data_dir / _MESSAGES_FILENAME
    scenarios_path = data_dir / _SCENARIOS_FILENAME
    logistic_path = data_dir / _LOGISTIC_FILENAME
    scores_path = data_dir / _CONTINUITY_SCORES_FILENAME

    messages = e1_data.load_messages(messages_path)
    scenarios = e1_data.load_scenarios(scenarios_path)
    e1_logistic = load_e1_logistic(logistic_path)

    inputs_report: dict[str, Any] = {
        "e1_messages": {
            "path": str(messages_path),
            "sha256": _sha256_file(messages_path),
        },
        "emotion_scenarios": {
            "path": str(scenarios_path),
            "sha256": _sha256_file(scenarios_path),
        },
        "e1_logistic_c1": {
            "path": str(logistic_path),
            "sha256": _sha256_file(logistic_path),
        },
        "captures": {},
    }

    models_report: dict[str, dict[str, Any]] = {}
    missing_models: list[str] = []
    continuity_acts: tuple[NDArray[Any], NDArray[Any]] | None = None

    for model_key in E1_MODELS:
        cap_path = captures_dir / f"{model_key}.npz"
        if not cap_path.is_file():
            missing_models.append(model_key)
            continue

        sidecar_path = cap_path.with_name(f"{cap_path.name}.json")
        if not sidecar_path.is_file():
            raise ValueError(f"{cap_path}: capture sidecar is missing.")
        check_capture_sidecar(
            json.loads(sidecar_path.read_text(encoding="utf-8")),
            model_key,
            scenarios_sha256=inputs_report["emotion_scenarios"]["sha256"],
            messages_sha256=inputs_report["e1_messages"]["sha256"],
        )
        inputs_report["captures"][model_key] = {
            "path": str(cap_path),
            "sha256": _sha256_file(cap_path),
        }
        sc_acts, msg_acts = _load_capture(cap_path, scenarios, messages)
        models_report[model_key] = score_diffmean_model(
            sc_acts, msg_acts, scenarios, messages, e1_logistic[model_key]
        )
        if model_key == CONTINUITY_MODEL:
            continuity_acts = (sc_acts, msg_acts)

    continuity_report: dict[str, Any]
    if continuity_acts is not None and scores_path.is_file():
        inputs_report["qwen3-1.7b_message_scores"] = {
            "path": str(scores_path),
            "sha256": _sha256_file(scores_path),
        }
        e1_scores = e1_probe.load_e1_scores(scores_path)
        continuity_report = run_continuity(
            continuity_acts[0],
            continuity_acts[1],
            scenarios,
            messages,
            e1_scores,
            e1_logistic[CONTINUITY_MODEL],
            seeds=probe_seeds,
            n_pairs=probe_n_pairs,
        )
    else:
        missing_parts: list[str] = []
        if continuity_acts is None:
            missing_parts.append(f"missing capture for {CONTINUITY_MODEL}")
        if not scores_path.is_file():
            missing_parts.append(
                f"missing E1 scores file {_CONTINUITY_SCORES_FILENAME}"
            )
        continuity_report = {
            "model": CONTINUITY_MODEL,
            "ran": False,
            "passed": None,
            "reason": "; ".join(missing_parts),
            "thresholds": {
                "min_pearson_r": CONTINUITY_MIN_PEARSON_R,
                "max_c1_dz_diff": CONTINUITY_MAX_C1_DZ_DIFF,
            },
        }

    diffmean_c1_dz = {
        model_key: float(entry["c1_dz"])
        for model_key, entry in models_report.items()
    }
    rule_report = evaluate_rule(diffmean_c1_dz, e1_logistic, continuity_report)

    return {
        "models": models_report,
        "missing_models": missing_models,
        "continuity": continuity_report,
        "rule": rule_report,
        "inputs": inputs_report,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        metavar="DIR",
        help=(
            "Directory containing e1_messages.json, emotion_scenarios.json, "
            "e1_logistic_c1.json, and optional qwen3-1.7b_message_scores.npz."
        ),
    )
    parser.add_argument(
        "--captures-dir",
        type=pathlib.Path,
        required=True,
        metavar="DIR",
        help=(
            "Directory containing per-model <model_key>.npz activation "
            "captures."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        metavar="PATH",
        help="Output path for the JSON analysis report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the E1 analysis CLI and writes the JSON report.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Zero after writing the JSON report.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = analyze(args.data_dir, args.captures_dir)

    out_path: pathlib.Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
