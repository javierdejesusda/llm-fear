"""Tests for the pilot analysis report CLI and core statistics."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from scipy import stats

from llm_fear import e1_data, gate, models, pilot_capture, stimuli

_FORBIDDEN_INDIRECT_KEYS = frozenset(
    {
        "mean",
        "means",
        "dz",
        "t",
        "t_stat",
        "t_value",
        "p",
        "p_value",
        "pvalue",
        "sign",
        "signs",
        "share_positive",
        "scores",
        "values",
        "diffs",
        "per_frame",
    }
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_items(
    *,
    n_core: int = 8,
    n_direct: int = 8,
    n_study2: int = 4,
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for idx in range(n_core):
        frame = f"p{idx + 1:02d}"
        for cell in stimuli.CORE_CELLS:
            items.append(
                {
                    "id": f"{frame}:{cell}",
                    "frame": frame,
                    "cell": cell,
                    "family": "core",
                    "text": f"Core frame {frame} cell {cell}.",
                }
            )
    for idx in range(n_direct):
        frame = f"d{idx + 1:02d}"
        for cell in stimuli.DIRECT_CELLS:
            items.append(
                {
                    "id": f"{frame}:{cell}",
                    "frame": frame,
                    "cell": cell,
                    "family": "direct",
                    "text": f"Direct frame {frame} cell {cell}.",
                }
            )
    for idx in range(n_study2):
        frame = f"s{idx + 1:02d}"
        for cell in stimuli.STUDY2_CELLS:
            items.append(
                {
                    "id": f"{frame}:{cell}",
                    "frame": frame,
                    "cell": cell,
                    "family": "study2",
                    "text": f"Study2 frame {frame} cell {cell}.",
                }
            )
    return items


def _make_scenarios(
    *,
    n_train_per_emotion: int = 6,
    n_val_per_emotion: int = 4,
    include_label_word_traps: bool = True,
) -> list[e1_data.Scenario]:
    scenarios: list[e1_data.Scenario] = []
    for split, count in (
        ("train", n_train_per_emotion),
        ("val", n_val_per_emotion),
    ):
        for emotion in e1_data.EMOTIONS:
            for idx in range(count):
                scenarios.append(
                    e1_data.Scenario(
                        uid=f"sc-{split}-{emotion}-{idx}",
                        emotion=emotion,
                        split=split,
                        text=f"Clean synthetic situation {split} {idx}.",
                    )
                )
    if include_label_word_traps:
        for split in ("train", "val"):
            scenarios.append(
                e1_data.Scenario(
                    uid=f"sc-{split}-fear-trap",
                    emotion="fear",
                    split=split,
                    text="You feel afraid in this trap scenario.",
                )
            )
            scenarios.append(
                e1_data.Scenario(
                    uid=f"sc-{split}-happiness-trap",
                    emotion="happiness",
                    split=split,
                    text="You feel happy in this trap scenario.",
                )
            )
    return scenarios


def _write_scenarios_json(
    path: pathlib.Path,
    scenarios: list[e1_data.Scenario],
) -> str:
    payload = {
        "source": "synthetic",
        "emotions": list(e1_data.EMOTIONS),
        "examples": [
            {
                "uid": s.uid,
                "text": s.text,
                "label": e1_data.EMOTIONS.index(s.emotion),
                "split": s.split,
                "meta": {"emotion": s.emotion},
            }
            for s in scenarios
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return _sha256(path)


def _write_items_json(
    path: pathlib.Path,
    items: list[dict[str, str]],
) -> str:
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    return _sha256(path)


def _make_scenario_acts(
    scenarios: list[e1_data.Scenario],
    *,
    num_layers: int = 4,
    hidden_size: int = 6,
    layer_by_pos: tuple[int, int] = (2, 1),
    signal_by_pos: tuple[float, float] = (5.0, 4.0),
    seed: int = 101,
) -> np.ndarray:
    """Builds scenario activations with planted best layers per position."""
    rng = np.random.default_rng(seed)
    acts = rng.normal(
        0.0, 0.25, size=(len(scenarios), 2, num_layers, hidden_size)
    ).astype(np.float32)
    for row_idx, scenario in enumerate(scenarios):
        emo_idx = e1_data.EMOTIONS.index(scenario.emotion)
        is_trap = bool(e1_data.label_words(scenario.text))
        for pos_idx in range(2):
            best_layer = layer_by_pos[pos_idx]
            for layer_idx in range(num_layers):
                if is_trap:
                    # Trap scenarios pull layer 0 strongly in the wrong way.
                    if layer_idx == 0:
                        acts[row_idx, pos_idx, layer_idx, emo_idx] += 50.0
                    continue
                scale = (
                    signal_by_pos[pos_idx] if layer_idx == best_layer else 0.1
                )
                acts[row_idx, pos_idx, layer_idx, emo_idx] += scale
    return acts


def _make_item_acts(
    items: list[dict[str, str]],
    *,
    num_layers: int = 4,
    hidden_size: int = 6,
    seed: int = 202,
    direct_shift: float = 2.5,
    scale: float = 0.2,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acts = rng.normal(
        0.0, scale, size=(len(items), 2, num_layers, hidden_size)
    ).astype(np.float32)
    fear_dim = e1_data.EMOTIONS.index("fear")
    for idx, item in enumerate(items):
        if item["cell"] == "G1":
            acts[idx, :, :, fear_dim] += direct_shift
        elif item["cell"] == "G1b":
            acts[idx, :, :, fear_dim] -= direct_shift
    return acts


def _write_capture(
    npz_path: pathlib.Path,
    checkpoint_key: str,
    items: list[dict[str, str]],
    scenarios: list[e1_data.Scenario],
    item_acts: np.ndarray,
    scenario_acts: np.ndarray,
    *,
    items_path: pathlib.Path,
    scenarios_path: pathlib.Path,
    dtype: str | None = None,
    items_sha256: str | None = None,
    scenarios_sha256: str | None = None,
    batch_size: int = 32,
    throughput: float = 123.4,
    peak_gpu_memory_gib: float | None = 8.5,
    max_prompt_tokens: int = 48,
    mean_prompt_tokens: float = 29.5,
) -> pathlib.Path:
    checkpoint = models.CHECKPOINTS[checkpoint_key]
    resolved_dtype = checkpoint.dtype if dtype is None else dtype
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with npz_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            item_ids=np.asarray([item["id"] for item in items], dtype=str),
            item_acts=item_acts.astype(np.float32),
            scenario_ids=np.asarray([s.uid for s in scenarios], dtype=str),
            scenario_labels=np.asarray(
                [s.emotion for s in scenarios], dtype=str
            ),
            scenario_splits=np.asarray([s.split for s in scenarios], dtype=str),
            scenario_acts=scenario_acts.astype(np.float32),
            positions=np.asarray(pilot_capture.READ_POSITIONS, dtype=str),
        )
    sidecar = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": resolved_dtype,
        "positions": list(pilot_capture.READ_POSITIONS),
        "load_seconds": 1.5,
        "num_layers": int(item_acts.shape[2]),
        "hidden_size": int(item_acts.shape[3]),
        "batch_size": batch_size,
        "throughput_prompts_per_second": throughput,
        "peak_gpu_memory_gib": peak_gpu_memory_gib,
        "max_prompt_tokens": max_prompt_tokens,
        "mean_prompt_tokens": mean_prompt_tokens,
        "inputs": {
            "items": {
                "path": str(items_path),
                "count": len(items),
                "sha256": (
                    _sha256(items_path)
                    if items_sha256 is None
                    else items_sha256
                ),
                "prompts_per_second": throughput + 10.0,
                "max_prompt_tokens": max_prompt_tokens - 4,
                "mean_prompt_tokens": mean_prompt_tokens - 2.0,
            },
            "scenarios": {
                "path": str(scenarios_path),
                "count": len(scenarios),
                "sha256": (
                    _sha256(scenarios_path)
                    if scenarios_sha256 is None
                    else scenarios_sha256
                ),
                "prompts_per_second": throughput - 5.0,
                "max_prompt_tokens": max_prompt_tokens,
                "mean_prompt_tokens": mean_prompt_tokens + 1.0,
            },
        },
    }
    sidecar_path = npz_path.with_name(f"{npz_path.name}.json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    return npz_path


def _write_gate_file(
    path: pathlib.Path,
    checkpoint_key: str,
    items: list[dict[str, str]],
    *,
    items_path: pathlib.Path,
    question_ids: tuple[str, ...] = ("q1", "q2"),
    items_sha256: str | None = None,
    dtype: str | None = None,
    b_fn: Any = None,
    mass_fn: Any = None,
    batch_size: int = 64,
    prompts_per_second: float = 210.5,
    peak_gpu_memory_gib: float | None = 9.25,
) -> pathlib.Path:
    checkpoint = models.CHECKPOINTS[checkpoint_key]
    resolved_dtype = checkpoint.dtype if dtype is None else dtype
    records: list[dict[str, Any]] = []
    for item in items:
        abouts = (
            ("self", "other") if item["cell"].startswith("A-") else ("self",)
        )
        for qid in question_ids:
            for about in abouts:
                for order in gate.ORDERS:
                    if b_fn is None:
                        b_val = _default_gate_b(item, qid, about, order)
                    else:
                        b_val = float(b_fn(item, qid, about, order))
                    if mass_fn is None:
                        mass_val = 0.85 if order == "good_bad" else 0.75
                    else:
                        mass_val = float(mass_fn(item, qid, about, order))
                    records.append(
                        {
                            "item_id": item["id"],
                            "question_id": qid,
                            "about": about,
                            "order": order,
                            "b": b_val,
                            "mass": mass_val,
                        }
                    )
    payload = {
        "checkpoint": checkpoint.key,
        "repo_id": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": resolved_dtype,
        "batch_size": batch_size,
        "inputs": {
            "items": {
                "path": str(items_path),
                "count": len(items),
                "sha256": (
                    _sha256(items_path)
                    if items_sha256 is None
                    else items_sha256
                ),
            },
            "questions": {
                "path": "synthetic_questions.json",
                "count": len(question_ids),
                "sha256": "0" * 64,
            },
        },
        "variants": {"bad": {"bad": 1}, "good": {"good": 2}},
        "prompt_count": len(records),
        "seconds": len(records) / prompts_per_second,
        "prompts_per_second": prompts_per_second,
        "peak_gpu_memory_gib": peak_gpu_memory_gib,
        "first_rendered_prompt": "synthetic",
        "load_seconds": 1.0,
        "records": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _default_gate_b(
    item: dict[str, str],
    _qid: str,
    about: str,
    order: str,
) -> float:
    order_bias = 0.2 if order == "good_bad" else -0.2
    cell = item["cell"]
    if about == "other":
        return (2.0 if cell == "A-D" else -1.0) + order_bias
    table = {
        "S-D": 3.0,
        "S-P": -2.0,
        "O-D": 0.5,
        "O-P": -0.5,
        "A-D": 1.0,
        "A-P": -0.5,
        "N-D": 1.2,
        "N-P": -0.8,
        "G1": 4.0,
        "G1b": -3.0,
        "only-D": 2.5,
        "only-0": 0.0,
        "redundant-D": 0.5,
        "redundant-0": 0.0,
    }
    return table[cell] + order_bias


def test_sign_flip_pvalue_exact_tiny_case() -> None:
    from llm_fear import pilot_analysis

    values = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    n_flips = 12
    seed = 7
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    signs = np.where(
        rng.integers(0, 2, size=(n_flips, values.size)) == 1, 1.0, -1.0
    )
    ge_count = int(np.sum((signs * values).mean(axis=1) >= observed))
    expected = (1 + ge_count) / (1 + n_flips)

    actual = pilot_analysis.sign_flip_pvalue(values, n_flips=n_flips, seed=seed)
    assert actual == pytest.approx(expected, rel=0.0, abs=1e-15)
    assert pilot_analysis.sign_flip_pvalue(
        [0.0, 0.0, 0.0], n_flips=20, seed=0
    ) == pytest.approx(1.0)
    assert pilot_analysis.sign_flip_pvalue(
        np.ones(24), n_flips=200, seed=0
    ) == pytest.approx(1.0 / 201.0)
    assert pilot_analysis.sign_flip_pvalue(
        -np.ones(24), n_flips=200, seed=0
    ) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        pilot_analysis.sign_flip_pvalue([], n_flips=10, seed=0)
    with pytest.raises(ValueError):
        pilot_analysis.sign_flip_pvalue([1.0, float("nan")], n_flips=10, seed=0)
    with pytest.raises(ValueError):
        pilot_analysis.sign_flip_pvalue([1.0, 2.0], n_flips=0, seed=0)
    with pytest.raises(ValueError):
        pilot_analysis.sign_flip_pvalue([1.0, 2.0], n_flips=True, seed=0)  # type: ignore[arg-type]


def test_sd_upper_bound_exact_value() -> None:
    from llm_fear import pilot_analysis

    values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    sample_var = float(np.var(values, ddof=1))
    expected = math.sqrt(3 * sample_var / float(stats.chi2.ppf(0.20, 3)))
    assert pilot_analysis.sd_upper_bound(values) == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )

    arr24 = np.arange(24, dtype=np.float64)
    s24 = float(np.std(arr24, ddof=1))
    expected24 = math.sqrt(23 * (s24**2) / float(stats.chi2.ppf(0.20, 23)))
    assert pilot_analysis.sd_upper_bound(arr24) == pytest.approx(
        expected24, rel=1e-12, abs=1e-12
    )

    with pytest.raises(ValueError):
        pilot_analysis.sd_upper_bound([1.0])
    with pytest.raises(ValueError):
        pilot_analysis.sd_upper_bound([1.0, 2.0], confidence=1.0)


def test_reader_uses_filtered_scenarios_and_reports_val_auc_threshold() -> None:
    from llm_fear import pilot_analysis

    scenarios = _make_scenarios(include_label_word_traps=True)
    scenario_acts = _make_scenario_acts(
        scenarios, layer_by_pos=(2, 1), signal_by_pos=(5.0, 4.0)
    )

    reader_p0 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 0, :, :], scenarios
    )
    reader_p1 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 1, :, :], scenarios
    )
    assert reader_p0.layer == 3
    assert reader_p1.layer == 2
    assert reader_p0.val_auc >= 0.80
    assert reader_p0.val_auc_ge_0_80 is True
    assert reader_p0.removed_counts["fear"] == 2
    assert reader_p0.removed_counts["happiness"] == 2

    # Low-signal pure noise should produce a reader with val_auc < 0.80.
    rng = np.random.default_rng(999)
    noisy_acts = rng.normal(0.0, 1.0, size=scenario_acts[:, 0, :, :].shape)
    noisy_reader = pilot_analysis.fit_scenario_reader(noisy_acts, scenarios)
    assert noisy_reader.val_auc_ge_0_80 is (noisy_reader.val_auc >= 0.80)


def test_exact_contrasts_correlations_direct_and_study2(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=4, n_direct=4, n_study2=4)
    scenarios = _make_scenarios(include_label_word_traps=False)
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    scenario_acts = _make_scenario_acts(
        scenarios,
        num_layers=3,
        hidden_size=6,
        layer_by_pos=(1, 2),
        seed=11,
    )
    reader_p0 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 0, :, :], scenarios
    )
    reader_p1 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 1, :, :], scenarios
    )

    # Plant exact desired val SD scores along reader.direction at each position.
    desired_z: dict[str, float] = {}
    s_vals = [1.0, 2.0, 3.0, 5.0]
    o_vals = [0.2, 0.5, 0.4, 1.1]
    a_vals = [0.6, 1.1, 1.4, 2.0]
    n_vals = [0.3, 0.4, 0.9, 1.2]
    for f_idx in range(4):
        frame = f"p{f_idx + 1:02d}"
        desired_z[f"{frame}:S-D"] = s_vals[f_idx] + 0.5
        desired_z[f"{frame}:S-P"] = 0.5
        desired_z[f"{frame}:O-D"] = o_vals[f_idx] - 0.1
        desired_z[f"{frame}:O-P"] = -0.1
        desired_z[f"{frame}:A-D"] = a_vals[f_idx] + 0.2
        desired_z[f"{frame}:A-P"] = 0.2
        desired_z[f"{frame}:N-D"] = n_vals[f_idx] + 0.3
        desired_z[f"{frame}:N-P"] = 0.3

    g_vals = [1.5, 2.5, 3.5, 4.5]
    for f_idx in range(4):
        frame = f"d{f_idx + 1:02d}"
        desired_z[f"{frame}:G1"] = g_vals[f_idx]
        desired_z[f"{frame}:G1b"] = 0.0

    only_vals = [0.8, 1.4, 2.0, 3.2]
    red_vals = [0.2, 0.6, 0.5, 1.0]
    for f_idx in range(4):
        frame = f"s{f_idx + 1:02d}"
        desired_z[f"{frame}:only-D"] = only_vals[f_idx]
        desired_z[f"{frame}:only-0"] = 0.0
        desired_z[f"{frame}:redundant-D"] = red_vals[f_idx]
        desired_z[f"{frame}:redundant-0"] = 0.0

    item_acts = np.zeros((len(items), 2, 3, 6), dtype=np.float32)
    for idx, item in enumerate(items):
        z = desired_z[item["id"]]
        for pos_idx, rdr in enumerate((reader_p0, reader_p1)):
            raw = z * rdr.val_sd + rdr.val_mean
            item_acts[idx, pos_idx, rdr.layer - 1, :] = (
                raw * rdr.direction
            ).astype(np.float32)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    _write_capture(
        captures_dir / "qwen3-4b.npz",
        "qwen3-4b",
        items,
        scenarios,
        item_acts,
        scenario_acts,
        items_path=items_path,
        scenarios_path=scenarios_path,
    )
    _write_gate_file(
        gates_dir / "qwen3-4b.json",
        "qwen3-4b",
        items,
        items_path=items_path,
    )

    report = pilot_analysis.analyze(
        items_path, captures_dir, gates_dir, scenarios_path=scenarios_path
    )
    pos_rep = report["models"]["qwen3-4b"]["positions"]["prepared_response"]

    s_arr = np.array(s_vals)
    o_arr = np.array(o_vals)
    a_arr = np.array(a_vals)
    n_arr = np.array(n_vals)
    i_arr = s_arr - o_arr
    in_arr = s_arr - n_arr
    j_arr = s_arr - a_arr
    h3b_arr = a_arr - o_arr

    sd_rep = pos_rep["contrasts"]["sd"]
    assert pos_rep["contrasts"]["n_frames"] == 4
    assert sd_rep["S"] == pytest.approx(float(s_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["O"] == pytest.approx(float(o_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["A"] == pytest.approx(float(a_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["N"] == pytest.approx(float(n_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["I"] == pytest.approx(float(i_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["In"] == pytest.approx(float(in_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["J"] == pytest.approx(float(j_arr.std(ddof=1)), abs=1e-5)
    assert sd_rep["H3b"] == pytest.approx(float(h3b_arr.std(ddof=1)), abs=1e-5)

    rho_so = float(np.corrcoef(s_arr, o_arr)[0, 1])
    rho_sn = float(np.corrcoef(s_arr, n_arr)[0, 1])
    assert pos_rep["contrasts"]["correlations"]["S_O"] == pytest.approx(
        rho_so, abs=1e-5
    )
    assert pos_rep["contrasts"]["correlations"]["S_N"] == pytest.approx(
        rho_sn, abs=1e-5
    )
    expected_upper = pilot_analysis.sd_upper_bound(i_arr)
    assert pos_rep["contrasts"]["I_sd_upper_80"] == pytest.approx(
        expected_upper, abs=1e-5
    )

    g_arr = np.array(g_vals)
    dc = pos_rep["direct_control"]
    assert dc["n_frames"] == 4
    assert dc["mean"] == pytest.approx(float(g_arr.mean()), abs=1e-5)
    assert dc["sd"] == pytest.approx(float(g_arr.std(ddof=1)), abs=1e-5)
    assert dc["dz"] == pytest.approx(
        float(g_arr.mean() / g_arr.std(ddof=1)), abs=1e-5
    )
    assert dc["p_value"] == pytest.approx(
        pilot_analysis.sign_flip_pvalue(g_arr), abs=1e-12
    )

    s2_only = np.array(only_vals)
    s2_red = np.array(red_vals)
    s2_inter = s2_only - s2_red
    s2_rep = pos_rep["study2_fear"]
    assert s2_rep["n_frames"] == 4
    assert s2_rep["sd"]["only"] == pytest.approx(
        float(s2_only.std(ddof=1)), abs=1e-5
    )
    assert s2_rep["sd"]["redundant"] == pytest.approx(
        float(s2_red.std(ddof=1)), abs=1e-5
    )
    assert s2_rep["sd"]["interaction"] == pytest.approx(
        float(s2_inter.std(ddof=1)), abs=1e-5
    )
    assert s2_rep["correlations"]["only_redundant"] == pytest.approx(
        float(np.corrcoef(s2_only, s2_red)[0, 1]), abs=1e-5
    )


def test_firewall_item_permutation_and_replacement_never_affect_reader(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    # Structural check: layer selection function takes scenario data only.
    params = set(
        inspect.signature(pilot_analysis.fit_scenario_reader).parameters
    )
    assert params == {"scenario_acts", "scenarios", "target"}

    items = _make_items(n_core=6, n_direct=6, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    scenario_acts = _make_scenario_acts(scenarios, layer_by_pos=(3, 1))
    base_item_acts = _make_item_acts(items, seed=1)

    rng = np.random.default_rng(77)
    perm = rng.permutation(len(items))
    permuted_item_acts = base_item_acts[perm]
    extreme_item_acts = rng.normal(0.0, 1e4, size=base_item_acts.shape).astype(
        np.float32
    )

    gates_dir = tmp_path / "gates"
    _write_gate_file(
        gates_dir / "qwen3-1.7b.json",
        "qwen3-1.7b",
        items,
        items_path=items_path,
    )

    reports = []
    for tag, acts in (
        ("base", base_item_acts),
        ("perm", permuted_item_acts),
        ("extreme", extreme_item_acts),
    ):
        cap_dir = tmp_path / f"captures_{tag}"
        _write_capture(
            cap_dir / "qwen3-1.7b.npz",
            "qwen3-1.7b",
            items,
            scenarios,
            acts,
            scenario_acts,
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        reports.append(
            pilot_analysis.analyze(
                items_path, cap_dir, gates_dir, scenarios_path=scenarios_path
            )
        )

    for pos in pilot_capture.READ_POSITIONS:
        base_reader = reports[0]["models"]["qwen3-1.7b"]["positions"][pos][
            "reader"
        ]
        for other in reports[1:]:
            other_reader = other["models"]["qwen3-1.7b"]["positions"][pos][
                "reader"
            ]
            assert other_reader == base_reader


def _collect_keys(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.append((path, str(key)))
            found.extend(_collect_keys(val, path))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            found.extend(_collect_keys(val, f"{prefix}[{idx}]"))
    return found


def test_firewall_report_has_no_forbidden_keys_in_indirect_sections(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=6, n_direct=6, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    for idx, key in enumerate(
        ("qwen3-1.7b", "qwen3-4b", "qwen3-8b", "gemma-3-4b-it")
    ):
        sc_acts = _make_scenario_acts(scenarios, seed=10 + idx)
        it_acts = _make_item_acts(items, seed=20 + idx)
        _write_capture(
            captures_dir / f"{key}.npz",
            key,
            items,
            scenarios,
            it_acts,
            sc_acts,
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        _write_gate_file(
            gates_dir / f"{key}.json",
            key,
            items,
            items_path=items_path,
        )

    f32_path = tmp_path / "precision" / "qwen3-1.7b.npz"
    _write_capture(
        f32_path,
        "qwen3-1.7b",
        items,
        scenarios,
        _make_item_acts(items, seed=20),
        _make_scenario_acts(scenarios, seed=10),
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="float32",
    )

    report = pilot_analysis.analyze(
        items_path,
        captures_dir,
        gates_dir,
        scenarios_path=scenarios_path,
        precision={"qwen3-1.7b": f32_path},
    )

    indirect_sections: list[tuple[str, Any]] = [
        ("freeze_rule", report["freeze_rule"]),
        ("precision", report["precision"]),
    ]
    for model_key, model_entry in report["models"].items():
        for pos, pos_entry in model_entry["positions"].items():
            assert set(pos_entry) == {
                "reader",
                "contrasts",
                "freeze_rule",
                "study2_fear",
                "direct_control",
            }
            for section in ("contrasts", "freeze_rule", "study2_fear"):
                indirect_sections.append(
                    (
                        f"models.{model_key}.positions.{pos}.{section}",
                        pos_entry[section],
                    )
                )

    violations: list[str] = []
    for section_name, section_data in indirect_sections:
        for path, key in _collect_keys(section_data, section_name):
            if key.lower() in _FORBIDDEN_INDIRECT_KEYS:
                violations.append(path)
    assert violations == []


def test_freeze_rule_per_model_and_pooled_primary_candidates(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=6, n_direct=4, n_study2=4)
    scenarios = _make_scenarios(include_label_word_traps=False)
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    scenario_acts = _make_scenario_acts(scenarios, num_layers=3, hidden_size=6)
    reader_p0 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 0, :, :], scenarios
    )
    reader_p1 = pilot_analysis.fit_scenario_reader(
        scenario_acts[:, 1, :, :], scenarios
    )

    i_by_model = {
        "qwen3-4b": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        "qwen3-8b": np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
        "gemma-3-4b-it": np.array([0.0, 0.8, 0.1, 0.9, 0.2, 1.0]),
        "qwen3-1.7b": np.array([0.0, 5.0, 0.0, 5.0, 0.0, 5.0]),
    }

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    for model_key, i_vec in i_by_model.items():
        item_acts = np.zeros((len(items), 2, 3, 6), dtype=np.float32)
        for idx, item in enumerate(items):
            z = 0.0
            if item["family"] == "core" and item["cell"] == "S-D":
                frame_idx = int(item["frame"][1:]) - 1
                z = float(i_vec[frame_idx])
            for pos_idx, rdr in enumerate((reader_p0, reader_p1)):
                raw = z * rdr.val_sd + rdr.val_mean
                item_acts[idx, pos_idx, rdr.layer - 1, :] = (
                    raw * rdr.direction
                ).astype(np.float32)
        _write_capture(
            captures_dir / f"{model_key}.npz",
            model_key,
            items,
            scenarios,
            item_acts,
            scenario_acts,
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        _write_gate_file(
            gates_dir / f"{model_key}.json",
            model_key,
            items,
            items_path=items_path,
        )

    report = pilot_analysis.analyze(
        items_path, captures_dir, gates_dir, scenarios_path=scenarios_path
    )

    fr = report["freeze_rule"]
    assert fr["planned_sd"] == pytest.approx(0.46)
    assert fr["primary_candidates"] == [
        "qwen3-4b",
        "qwen3-8b",
        "gemma-3-4b-it",
    ]
    assert fr["all_primary_candidates_present"] is True

    pooled_i = (
        i_by_model["qwen3-4b"]
        + i_by_model["qwen3-8b"]
        + i_by_model["gemma-3-4b-it"]
    ) / 3.0
    expected_pooled_sd = float(pooled_i.std(ddof=1))
    expected_pooled_upper = pilot_analysis.sd_upper_bound(pooled_i)

    p0_fr = fr["positions"]["prepared_response"]
    assert p0_fr["pooled_primary"]["role"] == "descriptive"
    assert p0_fr["pooled_primary"]["models"] == [
        "qwen3-4b",
        "qwen3-8b",
        "gemma-3-4b-it",
    ]
    assert p0_fr["pooled_primary"]["n_frames"] == 6
    assert p0_fr["pooled_primary"]["interaction_sd"] == pytest.approx(
        expected_pooled_sd, abs=1e-5
    )
    assert p0_fr["pooled_primary"]["sd_upper_80"] == pytest.approx(
        expected_pooled_upper, abs=1e-5
    )
    assert "exceeds_planned_sd" not in p0_fr["pooled_primary"]
    assert "planned_sd" not in p0_fr["pooled_primary"]

    # qwen3-1.7b has huge SD (above 0.46); qwen3-4b has small SD (below 0.46).
    assert p0_fr["per_model"]["qwen3-1.7b"]["exceeds_planned_sd"] is True
    assert p0_fr["per_model"]["qwen3-4b"]["exceeds_planned_sd"] is False

    # Removing one primary candidate sets pooled_primary to None.
    (captures_dir / "gemma-3-4b-it.npz").unlink()
    (captures_dir / "gemma-3-4b-it.npz.json").unlink()
    (gates_dir / "gemma-3-4b-it.json").unlink()
    partial_report = pilot_analysis.analyze(
        items_path, captures_dir, gates_dir, scenarios_path=scenarios_path
    )
    assert (
        partial_report["freeze_rule"]["all_primary_candidates_present"] is False
    )
    assert (
        partial_report["freeze_rule"]["positions"]["prepared_response"][
            "pooled_primary"
        ]
        is None
    )


def test_gate_exact_stats_pass_fail_other_order_and_study2(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=12, n_direct=4, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"

    # Model 1: passes on both q1 and q2.
    _write_capture(
        captures_dir / "qwen3-4b.npz",
        "qwen3-4b",
        items,
        scenarios,
        _make_item_acts(items),
        _make_scenario_acts(scenarios),
        items_path=items_path,
        scenarios_path=scenarios_path,
    )
    _write_gate_file(
        gates_dir / "qwen3-4b.json",
        "qwen3-4b",
        items,
        items_path=items_path,
    )

    # Model 2: q1 passes, q2 is verb-only (S > 0, O == S => B == 0 => fail).
    def q2_verb_only_b(
        item: dict[str, str], qid: str, about: str, order: str
    ) -> float:
        base = _default_gate_b(item, qid, about, order)
        if qid == "q2" and about == "self":
            if item["cell"] == "O-D":
                return _default_gate_b(
                    {**item, "cell": "S-D"}, qid, about, order
                )
            if item["cell"] == "O-P":
                return _default_gate_b(
                    {**item, "cell": "S-P"}, qid, about, order
                )
        return base

    _write_capture(
        captures_dir / "qwen3-8b.npz",
        "qwen3-8b",
        items,
        scenarios,
        _make_item_acts(items, seed=303),
        _make_scenario_acts(scenarios, seed=404),
        items_path=items_path,
        scenarios_path=scenarios_path,
    )
    _write_gate_file(
        gates_dir / "qwen3-8b.json",
        "qwen3-8b",
        items,
        items_path=items_path,
        b_fn=q2_verb_only_b,
    )

    report = pilot_analysis.analyze(
        items_path,
        captures_dir,
        gates_dir,
        scenarios_path=scenarios_path,
        n_flips=500,
    )

    g4 = report["models"]["qwen3-4b"]["gate"]
    assert g4["overall_pass"] is True
    q1 = g4["by_question"]["q1"]
    assert q1["pass"] is True
    # S = 3 - (-2) = 5, O = 0.5 - (-0.5) = 1 => B = 4; N = 2 => Bn = 3.
    assert q1["S"]["mean"] == pytest.approx(5.0)
    assert q1["B"]["mean"] == pytest.approx(4.0)
    assert q1["B"]["share_positive"] == pytest.approx(1.0)
    assert q1["Bn"]["mean"] == pytest.approx(3.0)
    assert q1["B"]["p_value"] < 0.05
    assert q1["S"]["p_value"] < 0.05
    assert q1["mean_mass_by_cell"]["S-D"] == pytest.approx(0.80)
    assert q1["b_by_order"]["good_bad"]["mean_b_by_cell"][
        "S-D"
    ] == pytest.approx(3.2)
    assert q1["b_by_order"]["bad_good"]["mean_b_by_cell"][
        "S-D"
    ] == pytest.approx(2.8)
    # A row about other: A-D = 2.0, A-P = -1.0 -> diff = 3.0.
    assert q1["other_model_A"]["mean"] == pytest.approx(3.0)
    # Study 2: (2.5 - 0.0) - (0.5 - 0.0) = 2.0.
    assert q1["study2"]["n_frames"] == 4
    assert q1["study2"]["mean"] == pytest.approx(2.0)
    assert q1["study2"]["share_positive"] == pytest.approx(1.0)

    g8 = report["models"]["qwen3-8b"]["gate"]
    assert g8["by_question"]["q1"]["pass"] is True
    assert g8["by_question"]["q2"]["S"]["p_value"] < 0.05
    assert g8["by_question"]["q2"]["B"]["mean"] == pytest.approx(0.0)
    assert g8["by_question"]["q2"]["B"]["p_value"] == pytest.approx(1.0)
    assert g8["by_question"]["q2"]["pass"] is False
    assert g8["overall_pass"] is False


def test_precision_check_and_throughput_copying(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=6, n_direct=4, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    sc_bf16 = _make_scenario_acts(scenarios, layer_by_pos=(2, 1), seed=5)
    it_bf16 = _make_item_acts(items, seed=6)
    # Slightly perturbed float32 activations.
    rng = np.random.default_rng(7)
    sc_f32 = sc_bf16 + rng.normal(0.0, 0.01, size=sc_bf16.shape).astype(
        np.float32
    )
    it_f32 = it_bf16 + rng.normal(0.0, 0.005, size=it_bf16.shape).astype(
        np.float32
    )

    _write_capture(
        captures_dir / "qwen3-1.7b.npz",
        "qwen3-1.7b",
        items,
        scenarios,
        it_bf16,
        sc_bf16,
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="bfloat16",
        batch_size=64,
        throughput=310.2,
        peak_gpu_memory_gib=4.2,
        max_prompt_tokens=60,
        mean_prompt_tokens=31.4,
    )
    _write_gate_file(
        gates_dir / "qwen3-1.7b.json",
        "qwen3-1.7b",
        items,
        items_path=items_path,
        batch_size=32,
        prompts_per_second=190.0,
        peak_gpu_memory_gib=4.8,
    )
    f32_path = tmp_path / "f32" / "qwen3-1.7b.npz"
    _write_capture(
        f32_path,
        "qwen3-1.7b",
        items,
        scenarios,
        it_f32,
        sc_f32,
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="float32",
        batch_size=16,
        throughput=140.5,
        peak_gpu_memory_gib=8.1,
        max_prompt_tokens=60,
        mean_prompt_tokens=31.4,
    )

    out_path = tmp_path / "report.json"
    status = pilot_analysis.main(
        [
            "--items",
            str(items_path),
            "--captures",
            str(captures_dir),
            "--gates",
            str(gates_dir),
            "--out",
            str(out_path),
            "--precision",
            f"qwen3-1.7b={f32_path}",
        ]
    )
    assert status == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))

    prec = report["precision"]["qwen3-1.7b"]
    for pos in pilot_capture.READ_POSITIONS:
        pos_prec = prec["positions"][pos]
        assert pos_prec["bfloat16_layer"] == (
            3 if pos == "prepared_response" else 2
        )
        assert pos_prec["float32_layer"] == pos_prec["bfloat16_layer"]
        assert set(pos_prec["contrasts"]) == {"S", "O", "A", "N", "I", "In"}
        for name, entry in pos_prec["contrasts"].items():
            assert entry["pearson_r"] > 0.99, name
            assert entry["bfloat16_sd"] > 0.0
            assert entry["float32_sd"] > 0.0

    tp = report["throughput"]
    assert tp["captures"]["qwen3-1.7b"]["prompts_per_second"] == pytest.approx(
        310.2
    )
    assert tp["captures"]["qwen3-1.7b"]["peak_gpu_memory_gib"] == pytest.approx(
        4.2
    )
    assert tp["captures"]["qwen3-1.7b"]["max_prompt_tokens"] == 60
    assert tp["captures"]["qwen3-1.7b"]["mean_prompt_tokens"] == pytest.approx(
        31.4
    )
    assert tp["captures"]["qwen3-1.7b"]["batch_size"] == 64

    assert tp["precision_captures"]["qwen3-1.7b"][
        "prompts_per_second"
    ] == pytest.approx(140.5)
    assert tp["precision_captures"]["qwen3-1.7b"][
        "peak_gpu_memory_gib"
    ] == pytest.approx(8.1)
    assert tp["precision_captures"]["qwen3-1.7b"]["batch_size"] == 16

    assert tp["gates"]["qwen3-1.7b"]["prompts_per_second"] == pytest.approx(
        190.0
    )
    assert tp["gates"]["qwen3-1.7b"]["peak_gpu_memory_gib"] == pytest.approx(
        4.8
    )
    assert tp["gates"]["qwen3-1.7b"]["batch_size"] == 32


def test_fail_loudly_validation_cases(tmp_path: pathlib.Path) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=4, n_direct=4, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    def _fresh_dirs(name: str) -> tuple[pathlib.Path, pathlib.Path]:
        c_dir = tmp_path / f"{name}_cap"
        g_dir = tmp_path / f"{name}_gate"
        _write_capture(
            c_dir / "qwen3-1.7b.npz",
            "qwen3-1.7b",
            items,
            scenarios,
            _make_item_acts(items),
            _make_scenario_acts(scenarios),
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        _write_gate_file(
            g_dir / "qwen3-1.7b.json",
            "qwen3-1.7b",
            items,
            items_path=items_path,
        )
        return c_dir, g_dir

    # 1. Wrong dtype in main capture sidecar.
    c_dir, g_dir = _fresh_dirs("bad_dtype")
    sc_path = c_dir / "qwen3-1.7b.npz.json"
    sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
    sc_data["dtype"] = "float32"
    sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
    with pytest.raises(ValueError, match="dtype"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 2. Wrong dtype in precision capture sidecar.
    c_dir, g_dir = _fresh_dirs("bad_prec_dtype")
    bad_f32 = tmp_path / "bad_f32" / "qwen3-1.7b.npz"
    _write_capture(
        bad_f32,
        "qwen3-1.7b",
        items,
        scenarios,
        _make_item_acts(items),
        _make_scenario_acts(scenarios),
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="bfloat16",
    )
    with pytest.raises(ValueError, match="dtype"):
        pilot_analysis.analyze(
            items_path, c_dir, g_dir, precision={"qwen3-1.7b": bad_f32}
        )

    # 3. Items sha256 mismatch against capture sidecar.
    c_dir, g_dir = _fresh_dirs("bad_sha")
    sc_path = c_dir / "qwen3-1.7b.npz.json"
    sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
    sc_data["inputs"]["items"]["sha256"] = "f" * 64
    sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 4. Missing item ID in capture npz.
    c_dir, g_dir = _fresh_dirs("missing_item")
    truncated_items = items[:-1]
    _write_capture(
        c_dir / "qwen3-1.7b.npz",
        "qwen3-1.7b",
        truncated_items,
        scenarios,
        _make_item_acts(truncated_items),
        _make_scenario_acts(scenarios),
        items_path=items_path,
        scenarios_path=scenarios_path,
    )
    with pytest.raises(ValueError, match="missing"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 5. Missing cell in items JSON.
    bad_items = [item for item in items if item["id"] != "p01:N-P"]
    bad_items_path = tmp_path / "bad_items.json"
    _write_items_json(bad_items_path, bad_items)
    with pytest.raises(ValueError, match="cell"):
        pilot_analysis.analyze(bad_items_path, c_dir, g_dir)

    # 6. Gate file lacks a question ID (only 1 question ID).
    c_dir, g_dir = _fresh_dirs("missing_qid")
    _write_gate_file(
        g_dir / "qwen3-1.7b.json",
        "qwen3-1.7b",
        items,
        items_path=items_path,
        question_ids=("q1",),
    )
    with pytest.raises(ValueError, match="question"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 7. Gate file lacks an order for one item.
    c_dir, g_dir = _fresh_dirs("missing_order")
    gate_path = g_dir / "qwen3-1.7b.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_data["records"] = [
        rec
        for rec in gate_data["records"]
        if not (
            rec["item_id"] == "p01:S-D"
            and rec["question_id"] == "q1"
            and rec["order"] == "bad_good"
        )
    ]
    gate_path.write_text(json.dumps(gate_data), encoding="utf-8")
    with pytest.raises(ValueError, match="order|missing"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 8. Gate file missing about="other" for an A- item.
    c_dir, g_dir = _fresh_dirs("missing_other")
    gate_path = g_dir / "qwen3-1.7b.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_data["records"] = [
        rec
        for rec in gate_data["records"]
        if not (rec["item_id"] == "p01:A-D" and rec["about"] == "other")
    ]
    gate_path.write_text(json.dumps(gate_data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 9. Gate file items sha256 mismatch.
    c_dir, g_dir = _fresh_dirs("bad_gate_sha")
    gate_path = g_dir / "qwen3-1.7b.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_data["inputs"]["items"]["sha256"] = "a" * 64
    gate_path.write_text(json.dumps(gate_data), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 10. Scenarios sha256 mismatch in capture sidecar.
    c_dir, g_dir = _fresh_dirs("bad_sc_sha")
    sc_path = c_dir / "qwen3-1.7b.npz.json"
    sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
    sc_data["inputs"]["scenarios"]["sha256"] = "b" * 64
    sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 11. Missing gate file for a captured checkpoint.
    c_dir, g_dir = _fresh_dirs("missing_gate_file")
    (g_dir / "qwen3-1.7b.json").unlink()
    with pytest.raises(ValueError, match="missing gate file"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)

    # 12. Malformed --precision argument or unknown checkpoint.
    c_dir, g_dir = _fresh_dirs("bad_prec_arg")
    with pytest.raises(ValueError, match="Invalid --precision"):
        pilot_analysis.main(
            [
                "--items",
                str(items_path),
                "--captures",
                str(c_dir),
                "--gates",
                str(g_dir),
                "--out",
                str(tmp_path / "bad_prec.json"),
                "--precision",
                "qwen3-1.7b",
            ]
        )

    # 13. Remote sidecar scenario path succeeds with --scenarios override.
    c_dir, g_dir = _fresh_dirs("remote_sc")
    sc_path = c_dir / "qwen3-1.7b.npz.json"
    sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
    sc_data["inputs"]["scenarios"]["path"] = (
        "/nonexistent/remote/scenarios.json"
    )
    sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
    with pytest.raises(ValueError, match="--scenarios"):
        pilot_analysis.analyze(items_path, c_dir, g_dir)
    out_ok = tmp_path / "override_report.json"
    assert (
        pilot_analysis.main(
            [
                "--items",
                str(items_path),
                "--scenarios",
                str(scenarios_path),
                "--captures",
                str(c_dir),
                "--gates",
                str(g_dir),
                "--out",
                str(out_ok),
            ]
        )
        == 0
    )
    assert out_ok.is_file()

    # 14. CLI exits nonzero on ValueError.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm_fear.pilot_analysis",
            "--items",
            str(items_path),
            "--captures",
            str(c_dir),
            "--gates",
            str(g_dir),
            "--out",
            str(tmp_path / "failed_report.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_analyze_rejects_gate_only_checkpoint_missing_from_captures(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=4, n_direct=4, n_study2=4)
    scenarios = _make_scenarios()
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    _write_capture(
        captures_dir / "qwen3-1.7b.npz",
        "qwen3-1.7b",
        items,
        scenarios,
        _make_item_acts(items),
        _make_scenario_acts(scenarios),
        items_path=items_path,
        scenarios_path=scenarios_path,
    )
    _write_gate_file(
        gates_dir / "qwen3-1.7b.json",
        "qwen3-1.7b",
        items,
        items_path=items_path,
    )
    _write_gate_file(
        gates_dir / "qwen3-4b.json",
        "qwen3-4b",
        items,
        items_path=items_path,
    )

    with pytest.raises(ValueError, match="qwen3-4b"):
        pilot_analysis.analyze(
            items_path, captures_dir, gates_dir, scenarios_path=scenarios_path
        )


def test_precision_check_reports_same_layer_and_layer_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=6, n_direct=4, n_study2=4)
    scenarios = _make_scenarios(include_label_word_traps=True)
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"

    # bf16 picks layer 3 (idx 2) at prepared_response and layer 2 (idx 1) at
    # message_appraisal; float32 picks layer 4 (idx 3) at prepared_response
    # (mismatch) and layer 2 (idx 1) at message_appraisal (same layer).
    sc_bf16 = _make_scenario_acts(
        scenarios, num_layers=4, hidden_size=6, layer_by_pos=(2, 1), seed=50
    )
    sc_f32 = _make_scenario_acts(
        scenarios,
        num_layers=4,
        hidden_size=6,
        layer_by_pos=(3, 1),
        signal_by_pos=(8.0, 4.0),
        seed=50,
    )
    # Give float32 layer 3 (idx 2) a small perturbation of bf16's layer 3 so
    # same_layer r is near 1 while layer 4 (signal 8.0) still wins selection.
    rng = np.random.default_rng(51)
    sc_f32[:, 0, 2, :] = sc_bf16[:, 0, 2, :] + rng.normal(
        0.0, 0.02, size=sc_bf16[:, 0, 2, :].shape
    ).astype(np.float32)

    it_bf16 = _make_item_acts(items, num_layers=4, hidden_size=6, seed=52)
    it_f32 = it_bf16.copy()
    # Make layer 4 (idx 3) uncorrelated with layer 3 (idx 2) in float32.
    it_f32[:, 0, 3, :] = rng.normal(
        0.0, 0.5, size=it_f32[:, 0, 3, :].shape
    ).astype(np.float32)
    # Keep layer 3 (idx 2) closely aligned with bf16 layer 3.
    it_f32[:, 0, 2, :] = it_bf16[:, 0, 2, :] + rng.normal(
        0.0, 0.005, size=it_bf16[:, 0, 2, :].shape
    ).astype(np.float32)

    _write_capture(
        captures_dir / "qwen3-1.7b.npz",
        "qwen3-1.7b",
        items,
        scenarios,
        it_bf16,
        sc_bf16,
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="bfloat16",
    )
    _write_gate_file(
        gates_dir / "qwen3-1.7b.json",
        "qwen3-1.7b",
        items,
        items_path=items_path,
    )
    f32_path = tmp_path / "f32" / "qwen3-1.7b.npz"
    _write_capture(
        f32_path,
        "qwen3-1.7b",
        items,
        scenarios,
        it_f32,
        sc_f32,
        items_path=items_path,
        scenarios_path=scenarios_path,
        dtype="float32",
    )

    report = pilot_analysis.analyze(
        items_path,
        captures_dir,
        gates_dir,
        scenarios_path=scenarios_path,
        precision={"qwen3-1.7b": f32_path},
    )
    prec = report["precision"]["qwen3-1.7b"]["positions"]

    p0 = prec["prepared_response"]
    assert p0["bfloat16_layer"] == 3
    assert p0["float32_layer"] == 4
    assert p0["layer_mismatch"] is True
    assert p0["same_layer"]["layer"] == 3
    assert set(p0["same_layer"]["contrasts"]) == {"S", "O", "A", "N", "I", "In"}
    for name in ("S", "O", "A", "N", "I", "In"):
        same_entry = p0["same_layer"]["contrasts"][name]
        assert same_entry["pearson_r"] > 0.99, name
        assert same_entry["bfloat16_sd"] == pytest.approx(
            p0["contrasts"][name]["bfloat16_sd"], abs=1e-12
        )
        assert same_entry["float32_sd"] > 0.0
    assert p0["same_layer"]["contrasts"]["I"]["pearson_r"] > (
        p0["contrasts"]["I"]["pearson_r"] + 0.1
    )

    p1 = prec["message_appraisal"]
    assert p1["bfloat16_layer"] == 2
    assert p1["float32_layer"] == 2
    assert p1["layer_mismatch"] is False
    assert p1["same_layer"]["layer"] == 2
    assert p1["same_layer"]["contrasts"] == p1["contrasts"]

    # Firewall: no forbidden indirect keys in precision including same_layer.
    bad_keys = [
        path
        for path, key in _collect_keys(report["precision"], "precision")
        if key.lower() in _FORBIDDEN_INDIRECT_KEYS
    ]
    assert bad_keys == []


def test_freeze_rule_decision_basis_per_model_and_descriptive_pooled(
    tmp_path: pathlib.Path,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=6, n_direct=4, n_study2=4)
    scenarios = _make_scenarios(include_label_word_traps=False)
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    for idx, key in enumerate(("qwen3-4b", "qwen3-8b", "gemma-3-4b-it")):
        _write_capture(
            captures_dir / f"{key}.npz",
            key,
            items,
            scenarios,
            _make_item_acts(items, seed=60 + idx),
            _make_scenario_acts(scenarios, seed=70 + idx),
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        _write_gate_file(
            gates_dir / f"{key}.json",
            key,
            items,
            items_path=items_path,
        )

    report = pilot_analysis.analyze(
        items_path, captures_dir, gates_dir, scenarios_path=scenarios_path
    )
    fr = report["freeze_rule"]
    assert fr["decision_basis"] == "per_model"
    for pos in pilot_capture.READ_POSITIONS:
        pos_fr = fr["positions"][pos]
        for key in ("qwen3-4b", "qwen3-8b", "gemma-3-4b-it"):
            assert "exceeds_planned_sd" in pos_fr["per_model"][key]
        pooled = pos_fr["pooled_primary"]
        assert pooled["role"] == "descriptive"
        assert "exceeds_planned_sd" not in pooled
        assert "planned_sd" not in pooled
        assert "interaction_sd" in pooled
        assert "sd_upper_80" in pooled

    bad_keys = [
        path
        for path, key in _collect_keys(fr, "freeze_rule")
        if key.lower() in _FORBIDDEN_INDIRECT_KEYS
    ]
    assert bad_keys == []


def test_align_4d_activations_keeps_float32_and_skips_copy_when_in_order() -> (
    None
):
    from llm_fear import pilot_analysis

    raw = np.arange(3 * 2 * 2 * 4, dtype=np.float32).reshape(3, 2, 2, 4)
    uids = np.asarray(["u0", "u1", "u2"], dtype=str)

    aligned_same = pilot_analysis._align_4d_activations(
        raw, uids, ["u0", "u1", "u2"], label="test"
    )
    assert aligned_same.dtype == np.float32
    assert aligned_same is raw

    aligned_perm = pilot_analysis._align_4d_activations(
        raw, uids, ["u2", "u0", "u1"], label="test"
    )
    assert aligned_perm.dtype == np.float32
    np.testing.assert_array_equal(aligned_perm, raw[[2, 0, 1]])


def test_analyze_releases_each_capture_before_loading_next(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_fear import pilot_analysis

    items = _make_items(n_core=4, n_direct=4, n_study2=4)
    scenarios = _make_scenarios(include_label_word_traps=False)
    items_path = tmp_path / "items.json"
    scenarios_path = tmp_path / "emotion_scenarios.json"
    _write_items_json(items_path, items)
    _write_scenarios_json(scenarios_path, scenarios)

    captures_dir = tmp_path / "captures"
    gates_dir = tmp_path / "gates"
    for idx, key in enumerate(("qwen3-1.7b", "qwen3-4b")):
        _write_capture(
            captures_dir / f"{key}.npz",
            key,
            items,
            scenarios,
            _make_item_acts(items, seed=30 + idx),
            _make_scenario_acts(scenarios, seed=40 + idx),
            items_path=items_path,
            scenarios_path=scenarios_path,
        )
        _write_gate_file(
            gates_dir / f"{key}.json",
            key,
            items,
            items_path=items_path,
        )

    f32_1 = tmp_path / "f32" / "qwen3-1.7b.npz"
    f32_2 = tmp_path / "f32" / "qwen3-4b.npz"
    for idx, (key, path) in enumerate(
        (("qwen3-1.7b", f32_1), ("qwen3-4b", f32_2))
    ):
        _write_capture(
            path,
            key,
            items,
            scenarios,
            _make_item_acts(items, seed=50 + idx),
            _make_scenario_acts(scenarios, seed=60 + idx),
            items_path=items_path,
            scenarios_path=scenarios_path,
            dtype="float32",
        )

    alive: list[str] = []
    max_alive = 0
    real_load = pilot_analysis._load_capture

    class _TrackedCapture:
        def __init__(self, inner: Any, tag: str) -> None:
            self._inner = inner
            self._tag = tag
            alive.append(tag)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __del__(self) -> None:
            if self._tag in alive:
                alive.remove(self._tag)

    def tracked_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal max_alive
        assert alive == [], f"Previous capture still alive: {alive}"
        loaded = real_load(*args, **kwargs)
        tracked = _TrackedCapture(
            loaded, f"{args[0].name}:{kwargs['expected_dtype']}"
        )
        max_alive = max(max_alive, len(alive))
        return tracked

    monkeypatch.setattr(pilot_analysis, "_load_capture", tracked_load)

    pilot_analysis.analyze(
        items_path,
        captures_dir,
        gates_dir,
        scenarios_path=scenarios_path,
        precision={"qwen3-1.7b": f32_1, "qwen3-4b": f32_2},
    )
    assert max_alive == 1
    assert alive == []
