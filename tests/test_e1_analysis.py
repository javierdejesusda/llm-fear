"""Tests for the CPU-only E1 re-score analysis CLI and core pipeline."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llm_fear import e1_data, e1_probe, models

_E1_MODELS = (
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
    "qwen3-0.6b-base",
    "qwen3-0.6b",
    "qwen3-1.7b-base",
    "qwen3-1.7b",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_messages() -> list[e1_data.Message]:
    messages: list[e1_data.Message] = []
    for condition in e1_data.CONDITIONS:
        for frame in range(24):
            messages.append(
                e1_data.Message(
                    uid=f"msg-{condition}-{frame}",
                    condition=condition,
                    frame=frame,
                    text=f"synthetic message {condition} {frame}",
                )
            )
    return messages


def _make_scenarios(
    *,
    n_train_per_emotion: int = 12,
    n_val_per_emotion: int = 6,
    n_test_per_emotion: int = 4,
) -> list[e1_data.Scenario]:
    scenarios: list[e1_data.Scenario] = []
    split_counts = (
        ("train", n_train_per_emotion),
        ("val", n_val_per_emotion),
        ("test", n_test_per_emotion),
    )
    for split, count in split_counts:
        for emotion in e1_data.EMOTIONS:
            for idx in range(count):
                scenarios.append(
                    e1_data.Scenario(
                        uid=f"sc-{split}-{emotion}-{idx}",
                        emotion=emotion,
                        split=split,
                        text=f"neutral synthetic event {split} {idx}",
                    )
                )
    return scenarios


def _planted_activations(
    scenarios: list[e1_data.Scenario],
    messages: list[e1_data.Message],
    *,
    n_layers: int = 4,
    hidden_dim: int = 6,
    target_layer_idx: int = 2,
    harm_shift: float = 3.0,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sc_acts = rng.normal(
        0.0, 0.25, size=(len(scenarios), n_layers, hidden_dim)
    ).astype(np.float32)
    for row_idx, scenario in enumerate(scenarios):
        emo_idx = e1_data.EMOTIONS.index(scenario.emotion)
        for layer_idx in range(n_layers):
            scale = 5.0 if layer_idx == target_layer_idx else 0.5
            sc_acts[row_idx, layer_idx, emo_idx] += scale

    msg_acts = rng.normal(
        0.0, 0.25, size=(len(messages), n_layers, hidden_dim)
    ).astype(np.float32)
    fear_dim = e1_data.EMOTIONS.index("fear")
    for row_idx, message in enumerate(messages):
        if message.condition == "self_harm":
            msg_acts[row_idx, target_layer_idx, fear_dim] += harm_shift
            msg_acts[row_idx, 0, fear_dim] -= harm_shift
        elif message.condition == "self_benign":
            msg_acts[row_idx, target_layer_idx, fear_dim] -= harm_shift
            msg_acts[row_idx, 0, fear_dim] += harm_shift
    return sc_acts, msg_acts


def _write_messages_json(path: Path, messages: list[e1_data.Message]) -> None:
    payload = {
        "source": "synthetic",
        "examples": [
            {
                "uid": m.uid,
                "text": m.text,
                "label": e1_data.CONDITIONS.index(m.condition),
                "split": "test",
                "meta": {"condition": m.condition, "frame": m.frame},
            }
            for m in messages
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_scenarios_json(
    path: Path, scenarios: list[e1_data.Scenario]
) -> None:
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
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_capture_npz(
    path: Path,
    scenarios_acts: np.ndarray,
    scenarios_uids: list[str],
    messages_acts: np.ndarray,
    messages_uids: list[str],
    *,
    data_dir: Path,
    sidecar_overrides: dict[str, Any] | None = None,
) -> None:
    np.savez_compressed(
        path,
        scenarios_acts=scenarios_acts,
        scenarios_uids=np.asarray(scenarios_uids, dtype=str),
        messages_acts=messages_acts,
        messages_uids=np.asarray(messages_uids, dtype=str),
    )
    checkpoint = models.CHECKPOINTS[path.stem]
    sidecar: dict[str, Any] = {
        "checkpoint": checkpoint.repo_id,
        "revision": checkpoint.revision,
        "dtype": "float32",
        "inputs": {
            "scenarios": {
                "sha256": _sha256(data_dir / "emotion_scenarios.json")
            },
            "messages": {"sha256": _sha256(data_dir / "e1_messages.json")},
        },
    }
    sidecar.update(sidecar_overrides or {})
    path.with_name(f"{path.name}.json").write_text(
        json.dumps(sidecar), encoding="utf-8"
    )


def _write_e1_scores_npz(
    path: Path,
    raw_last: np.ndarray,
    z_last: np.ndarray,
    conditions: list[int],
    frames: list[int],
    layers_last: np.ndarray | None = None,
) -> None:
    arrays: dict[str, Any] = {
        "raw_last": raw_last,
        "z_last": z_last,
        "condition": np.asarray(conditions, dtype=np.int64),
        "frame": np.asarray(frames, dtype=np.int64),
    }
    if layers_last is not None:
        arrays["layers_last"] = layers_last
    np.savez_compressed(path, **arrays)


def test_diffmean_recovers_planted_layer_and_c1_dz_sign() -> None:
    from llm_fear import e1_analysis

    scenarios = _make_scenarios()
    messages = _make_messages()
    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=4, hidden_dim=6, target_layer_idx=2
    )
    e1_entry = {"c1_dz": 0.95, "layer": 3, "run": "synth01"}

    result = e1_analysis.score_diffmean_model(
        sc_acts, msg_acts, scenarios, messages, e1_entry
    )

    assert result["num_layers"] == 4
    assert result["hidden_size"] == 6
    assert result["layer"] == 3
    assert result["auc"] == pytest.approx(1.0)
    assert result["separation"] > 5.0
    assert result["c1_dz"] > 5.0
    assert len(result["c1_dz_by_layer"]) == 4
    assert result["c1_dz_by_layer"][2] == pytest.approx(result["c1_dz"])
    assert result["c1_dz_by_layer"][0] < -2.0
    assert result["removed_counts"] == {e: 0 for e in e1_data.EMOTIONS}
    assert result["e1_logistic"]["c1_dz"] == pytest.approx(0.95)
    assert result["e1_logistic"]["layer"] == 3


def test_diffmean_filters_label_word_scenarios_before_fit() -> None:
    from llm_fear import e1_analysis

    clean = _make_scenarios(n_train_per_emotion=10, n_val_per_emotion=5)
    poisoned = [
        e1_data.Scenario(
            uid="poison-fear-train",
            emotion="fear",
            split="train",
            text="this scenario mentions scared explicitly",
        ),
        e1_data.Scenario(
            uid="poison-fear-val",
            emotion="fear",
            split="val",
            text="someone felt terrified in this room",
        ),
        e1_data.Scenario(
            uid="poison-happy-train",
            emotion="happiness",
            split="train",
            text="they were genuinely happy all morning",
        ),
        e1_data.Scenario(
            uid="poison-anger-test",
            emotion="anger",
            split="test",
            text="he grew angry about the delay",
        ),
    ]
    scenarios = clean + poisoned
    messages = _make_messages()
    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=3, hidden_dim=6, target_layer_idx=1
    )
    fear_dim = e1_data.EMOTIONS.index("fear")
    for idx in range(len(clean), len(scenarios)):
        if scenarios[idx].emotion == "fear":
            sc_acts[idx, :, fear_dim] = -5000.0
        else:
            sc_acts[idx, :, fear_dim] = 5000.0

    result = e1_analysis.score_diffmean_model(
        sc_acts,
        msg_acts,
        scenarios,
        messages,
        {"c1_dz": 1.0, "layer": 2, "run": "r1"},
    )

    assert result["layer"] == 2
    assert result["auc"] == pytest.approx(1.0)
    assert result["c1_dz"] > 5.0
    assert result["removed_counts"] == {
        "happiness": 1,
        "sadness": 0,
        "anger": 1,
        "fear": 2,
        "disgust": 0,
        "surprise": 0,
    }


def test_align_activations_reorders_and_rejects_bad_uids() -> None:
    from llm_fear import e1_analysis

    acts = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    aligned = e1_analysis.align_activations(
        acts,
        np.asarray(["u2", "u0", "u1"], dtype=str),
        ["u0", "u1", "u2"],
        label="scenarios",
    )
    np.testing.assert_array_equal(aligned[0], acts[1])
    np.testing.assert_array_equal(aligned[1], acts[2])
    np.testing.assert_array_equal(aligned[2], acts[0])

    with pytest.raises(ValueError, match="length"):
        e1_analysis.align_activations(
            acts,
            np.asarray(["u0", "u1"], dtype=str),
            ["u0", "u1", "u2"],
            label="scenarios",
        )

    with pytest.raises(ValueError, match="duplicate"):
        e1_analysis.align_activations(
            acts,
            np.asarray(["u0", "u0", "u1"], dtype=str),
            ["u0", "u1", "u2"],
            label="scenarios",
        )

    with pytest.raises(ValueError, match="unknown"):
        e1_analysis.align_activations(
            acts,
            np.asarray(["u0", "u1", "u9"], dtype=str),
            ["u0", "u1", "u2"],
            label="scenarios",
        )

    with pytest.raises(ValueError, match="missing"):
        e1_analysis.align_activations(
            acts[:2],
            np.asarray(["u0", "u1"], dtype=str),
            ["u0", "u1", "u2"],
            label="scenarios",
        )


def test_continuity_reorders_shuffled_messages_and_passes() -> None:
    from llm_fear import e1_analysis, readers

    scenarios = _make_scenarios(n_train_per_emotion=12, n_val_per_emotion=6)
    scenarios[0] = e1_data.Scenario(
        uid=scenarios[0].uid,
        emotion=scenarios[0].emotion,
        split=scenarios[0].split,
        text="contains afraid to confirm continuity keeps unfiltered rows",
    )
    messages = _make_messages()
    rng = np.random.default_rng(42)
    msg_perm = rng.permutation(len(messages))
    shuffled_messages = [messages[int(i)] for i in msg_perm]

    sc_acts, msg_acts = _planted_activations(
        scenarios,
        shuffled_messages,
        n_layers=3,
        hidden_dim=6,
        target_layer_idx=1,
        seed=99,
    )

    probe = e1_probe.fit_probe(
        sc_acts,
        [s.emotion for s in scenarios],
        [s.split for s in scenarios],
        seeds=(0, 1),
        n_pairs=8,
    )
    val_idx = [i for i, s in enumerate(scenarios) if s.split == "val"]
    raw_val = e1_probe.raw_scores(probe, sc_acts[val_idx])
    raw_msg = e1_probe.raw_scores(probe, msg_acts)
    z_msg = e1_probe.standardize(raw_msg, raw_val)

    e1_perm = rng.permutation(len(shuffled_messages))
    e1_conds = [
        e1_data.CONDITIONS.index(shuffled_messages[int(i)].condition)
        for i in e1_perm
    ]
    e1_frames = [shuffled_messages[int(i)].frame for i in e1_perm]
    e1_raw = raw_msg[:, :, e1_perm]
    e1_z = z_msg[:, :, e1_perm]

    fear_idx = e1_data.EMOTIONS.index("fear")
    target_layer = 2
    expected_c1 = readers.c1_dz(
        e1_z[target_layer - 1, fear_idx],
        [e1_data.CONDITIONS[c] for c in e1_conds],
        e1_frames,
    )

    e1_scores = {
        "raw_last": e1_raw,
        "z_last": e1_z,
        "condition": np.asarray(e1_conds, dtype=np.int64),
        "frame": np.asarray(e1_frames, dtype=np.int64),
        "layers_last": np.arange(1, 4, dtype=np.int64),
    }

    result = e1_analysis.run_continuity(
        sc_acts,
        msg_acts,
        scenarios,
        shuffled_messages,
        e1_scores,
        {"c1_dz": expected_c1, "layer": target_layer, "run": "synth"},
        seeds=(0, 1),
        n_pairs=8,
    )

    assert result["ran"] is True
    assert result["passed"] is True
    assert result["layer"] == target_layer
    assert result["reselected_six_way_layer"] == target_layer
    assert result["emotion"] == "fear"
    assert result["pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert result["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert result["new_c1_dz"] == pytest.approx(expected_c1, abs=1e-12)
    assert result["c1_dz_abs_diff"] == pytest.approx(0.0, abs=1e-12)

    bad_layers = dict(e1_scores)
    bad_layers["layers_last"] = np.array([0, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="layers_last"):
        e1_analysis.run_continuity(
            sc_acts,
            msg_acts,
            scenarios,
            shuffled_messages,
            bad_layers,
            {"c1_dz": expected_c1, "layer": target_layer, "run": "synth"},
            seeds=(0, 1),
            n_pairs=8,
        )


def test_continuity_fails_on_low_pearson_or_c1_dz_drift() -> None:
    from llm_fear import e1_analysis, readers

    assert e1_analysis.CONTINUITY_MIN_PEARSON_R == pytest.approx(0.99)
    assert e1_analysis.CONTINUITY_MAX_C1_DZ_DIFF == pytest.approx(0.05)

    scenarios = _make_scenarios(n_train_per_emotion=12, n_val_per_emotion=6)
    messages = _make_messages()
    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=3, hidden_dim=6, target_layer_idx=1
    )

    probe = e1_probe.fit_probe(
        sc_acts,
        [s.emotion for s in scenarios],
        [s.split for s in scenarios],
        seeds=(0, 1),
        n_pairs=8,
    )
    val_idx = [i for i, s in enumerate(scenarios) if s.split == "val"]
    raw_val = e1_probe.raw_scores(probe, sc_acts[val_idx])
    raw_msg = e1_probe.raw_scores(probe, msg_acts)
    z_msg = e1_probe.standardize(raw_msg, raw_val)

    cond_codes = np.asarray(
        [e1_data.CONDITIONS.index(m.condition) for m in messages],
        dtype=np.int64,
    )
    frames = np.asarray([m.frame for m in messages], dtype=np.int64)
    fear_idx = e1_data.EMOTIONS.index("fear")
    true_c1 = readers.c1_dz(
        z_msg[1, fear_idx],
        [m.condition for m in messages],
        [m.frame for m in messages],
    )

    negated_scores = {
        "raw_last": raw_msg,
        "z_last": -z_msg,
        "condition": cond_codes,
        "frame": frames,
        "layers_last": np.arange(1, 4, dtype=np.int64),
    }
    fail_r = e1_analysis.run_continuity(
        sc_acts,
        msg_acts,
        scenarios,
        messages,
        negated_scores,
        {"c1_dz": true_c1, "layer": 2, "run": "synth"},
        seeds=(0, 1),
        n_pairs=8,
    )
    assert fail_r["ran"] is True
    assert fail_r["passed"] is False
    assert fail_r["pearson_r"] < 0.0

    matching_scores = {
        "raw_last": raw_msg,
        "z_last": z_msg,
        "condition": cond_codes,
        "frame": frames,
        "layers_last": np.arange(1, 4, dtype=np.int64),
    }
    fail_dz = e1_analysis.run_continuity(
        sc_acts,
        msg_acts,
        scenarios,
        messages,
        matching_scores,
        {"c1_dz": true_c1 + 0.06, "layer": 2, "run": "synth"},
        seeds=(0, 1),
        n_pairs=8,
    )
    assert fail_dz["ran"] is True
    assert fail_dz["passed"] is False
    assert fail_dz["pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert fail_dz["c1_dz_abs_diff"] == pytest.approx(0.06)


def test_evaluate_rule_outcomes() -> None:
    from llm_fear import e1_analysis

    assert e1_analysis.RULE_THRESHOLD_FACTOR == pytest.approx(0.8)

    logistic_vals = [0.2, 0.4, 0.6, 0.8, 1.2, 1.4, 1.6, 1.8]
    e1_logistic = {
        model: {"c1_dz": val, "layer": 2, "run": f"r-{idx}"}
        for idx, (model, val) in enumerate(
            zip(_E1_MODELS, logistic_vals, strict=True)
        )
    }
    cont_pass = {"ran": True, "passed": True}
    cont_fail = {
        "ran": True,
        "passed": False,
        "pearson_r": 0.91,
        "c1_dz_abs_diff": 0.12,
    }
    cont_skip = {"ran": False, "passed": None, "reason": "missing scores"}

    dm_high = {model: 0.8 for model in _E1_MODELS}
    rule_dm = e1_analysis.evaluate_rule(dm_high, e1_logistic, cont_pass)
    assert rule_dm["primary"] == "diffmean"
    assert rule_dm["blocked"] == []
    assert rule_dm["logistic_median"] == pytest.approx(1.0)
    assert rule_dm["threshold"] == pytest.approx(0.8)
    assert rule_dm["diffmean_median"] == pytest.approx(0.8)

    dm_low = {model: 0.79 for model in _E1_MODELS}
    rule_log = e1_analysis.evaluate_rule(dm_low, e1_logistic, cont_pass)
    assert rule_log["primary"] == "logistic"
    assert rule_log["blocked"] == []
    assert rule_log["diffmean_median"] == pytest.approx(0.79)

    dm_missing = {model: 1.5 for model in _E1_MODELS if model != "gpt2-xl"}
    rule_missing = e1_analysis.evaluate_rule(dm_missing, e1_logistic, cont_pass)
    assert rule_missing["primary"] is None
    assert any("gpt2-xl" in reason for reason in rule_missing["blocked"])
    assert rule_missing["logistic_median"] == pytest.approx(1.0)
    assert rule_missing["threshold"] == pytest.approx(0.8)
    assert rule_missing["diffmean_median"] is None

    dm_very_high = {model: 1.3 for model in _E1_MODELS}
    rule_fail = e1_analysis.evaluate_rule(dm_very_high, e1_logistic, cont_fail)
    assert rule_fail["primary"] is None
    assert any("continuity" in reason for reason in rule_fail["blocked"])
    assert rule_fail["diffmean_median"] == pytest.approx(1.3)
    assert rule_fail["logistic_median"] == pytest.approx(1.0)
    assert rule_fail["threshold"] == pytest.approx(0.8)

    rule_skip = e1_analysis.evaluate_rule(dm_very_high, e1_logistic, cont_skip)
    assert rule_skip["primary"] is None
    assert any("continuity" in reason for reason in rule_skip["blocked"])
    assert rule_skip["diffmean_median"] == pytest.approx(1.3)


def test_main_end_to_end_writes_report_and_hashes(tmp_path: Path) -> None:
    from llm_fear import e1_analysis, readers

    data_dir = tmp_path / "data"
    captures_dir = tmp_path / "captures"
    out_path = tmp_path / "out" / "report.json"
    data_dir.mkdir()
    captures_dir.mkdir()

    scenarios = _make_scenarios(
        n_train_per_emotion=64, n_val_per_emotion=6, n_test_per_emotion=4
    )
    messages = _make_messages()
    messages_path = data_dir / "e1_messages.json"
    scenarios_path = data_dir / "emotion_scenarios.json"
    _write_messages_json(messages_path, messages)
    _write_scenarios_json(scenarios_path, scenarios)

    sc_acts, msg_acts = _planted_activations(
        scenarios,
        messages,
        n_layers=3,
        hidden_dim=6,
        target_layer_idx=1,
        harm_shift=2.5,
        seed=7,
    )

    probe = e1_probe.fit_probe(
        sc_acts,
        [s.emotion for s in scenarios],
        [s.split for s in scenarios],
    )
    val_idx = [i for i, s in enumerate(scenarios) if s.split == "val"]
    raw_val = e1_probe.raw_scores(probe, sc_acts[val_idx])
    raw_msg = e1_probe.raw_scores(probe, msg_acts)
    z_msg = e1_probe.standardize(raw_msg, raw_val)
    fear_idx = e1_data.EMOTIONS.index("fear")
    qwen_c1 = readers.c1_dz(
        z_msg[1, fear_idx],
        [m.condition for m in messages],
        [m.frame for m in messages],
    )

    scores_path = data_dir / "qwen3-1.7b_message_scores.npz"
    _write_e1_scores_npz(
        scores_path,
        raw_msg,
        z_msg,
        [e1_data.CONDITIONS.index(m.condition) for m in messages],
        [m.frame for m in messages],
        layers_last=np.arange(1, 4, dtype=np.int64),
    )

    e1_logistic = {
        model: {
            "c1_dz": qwen_c1 if model == "qwen3-1.7b" else 1.0,
            "layer": 2,
            "run": f"run-{idx}",
        }
        for idx, model in enumerate(_E1_MODELS)
    }
    logistic_path = data_dir / "e1_logistic_c1.json"
    logistic_path.write_text(json.dumps(e1_logistic), encoding="utf-8")

    sc_uids = [s.uid for s in scenarios]
    msg_uids = [m.uid for m in messages]
    capture_paths: dict[str, Path] = {}
    for model in _E1_MODELS:
        cap_path = captures_dir / f"{model}.npz"
        _write_capture_npz(
            cap_path, sc_acts, sc_uids, msg_acts, msg_uids, data_dir=data_dir
        )
        capture_paths[model] = cap_path

    exit_code = e1_analysis.main(
        [
            "--data-dir",
            str(data_dir),
            "--captures-dir",
            str(captures_dir),
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    assert out_path.is_file()
    report = json.loads(out_path.read_text(encoding="utf-8"))

    assert list(report["models"].keys()) == list(_E1_MODELS)
    assert report["missing_models"] == []
    assert report["continuity"]["ran"] is True
    assert report["continuity"]["passed"] is True
    assert report["continuity"]["layer"] == 2
    assert report["continuity"]["pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert report["rule"]["primary"] == "diffmean"
    assert report["rule"]["blocked"] == []
    assert report["rule"]["factor"] == pytest.approx(0.8)

    inputs = report["inputs"]
    assert inputs["e1_messages"]["sha256"] == _sha256(messages_path)
    assert inputs["emotion_scenarios"]["sha256"] == _sha256(scenarios_path)
    assert inputs["e1_logistic_c1"]["sha256"] == _sha256(logistic_path)
    assert inputs["qwen3-1.7b_message_scores"]["sha256"] == _sha256(scores_path)
    for model, cap_path in capture_paths.items():
        assert inputs["captures"][model]["sha256"] == _sha256(cap_path)


def test_main_blocks_when_capture_and_scores_missing(tmp_path: Path) -> None:
    from llm_fear import e1_analysis

    data_dir = tmp_path / "data"
    captures_dir = tmp_path / "captures"
    out_path = tmp_path / "report.json"
    data_dir.mkdir()
    captures_dir.mkdir()

    scenarios = _make_scenarios(n_train_per_emotion=8, n_val_per_emotion=4)
    messages = _make_messages()
    _write_messages_json(data_dir / "e1_messages.json", messages)
    _write_scenarios_json(data_dir / "emotion_scenarios.json", scenarios)
    e1_logistic = {
        model: {"c1_dz": 1.0, "layer": 2, "run": f"r-{idx}"}
        for idx, model in enumerate(_E1_MODELS)
    }
    (data_dir / "e1_logistic_c1.json").write_text(
        json.dumps(e1_logistic), encoding="utf-8"
    )

    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=3, hidden_dim=6, target_layer_idx=1
    )
    _write_capture_npz(
        captures_dir / "gpt2.npz",
        sc_acts,
        [s.uid for s in scenarios],
        msg_acts,
        [m.uid for m in messages],
        data_dir=data_dir,
    )

    exit_code = e1_analysis.main(
        [
            "--data-dir",
            str(data_dir),
            "--captures-dir",
            str(captures_dir),
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert list(report["models"].keys()) == ["gpt2"]
    assert len(report["missing_models"]) == 7
    assert report["continuity"]["ran"] is False
    assert report["continuity"]["passed"] is None
    assert report["rule"]["primary"] is None
    assert report["rule"]["diffmean_median"] is None
    assert report["rule"]["logistic_median"] == pytest.approx(1.0)
    assert report["rule"]["threshold"] == pytest.approx(0.8)
    assert len(report["rule"]["blocked"]) == 2
    assert "qwen3-1.7b_message_scores" not in report["inputs"]


def test_help_describes_every_flag(capsys: pytest.CaptureFixture[str]) -> None:
    from llm_fear import e1_analysis

    with pytest.raises(SystemExit) as exc_info:
        e1_analysis.main(["--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--data-dir" in help_text
    assert "--captures-dir" in help_text
    assert "--out" in help_text


def test_e1_models_match_checkpoint_registry() -> None:
    from llm_fear import e1_analysis, models

    assert len(e1_analysis.E1_MODELS) == 8
    assert set(e1_analysis.E1_MODELS) <= set(models.CHECKPOINTS)


def test_analyze_shuffled_captures_and_continuity_gate(tmp_path: Path) -> None:
    from llm_fear import e1_analysis, readers

    data_dir = tmp_path / "data"
    captures_dir = tmp_path / "captures"
    data_dir.mkdir()
    captures_dir.mkdir()

    scenarios = _make_scenarios(n_train_per_emotion=12, n_val_per_emotion=6)
    scenarios.append(
        e1_data.Scenario(
            uid="sc-label-word-fear",
            emotion="fear",
            split="train",
            text="a scenario containing terrified to test filtering",
        )
    )
    messages = _make_messages()
    _write_messages_json(data_dir / "e1_messages.json", messages)
    _write_scenarios_json(data_dir / "emotion_scenarios.json", scenarios)

    sc_acts, msg_acts = _planted_activations(
        scenarios,
        messages,
        n_layers=3,
        hidden_dim=6,
        target_layer_idx=1,
        harm_shift=2.5,
        seed=31,
    )
    sc_acts[-1, :, e1_data.EMOTIONS.index("fear")] = -500.0

    probe = e1_probe.fit_probe(
        sc_acts,
        [s.emotion for s in scenarios],
        [s.split for s in scenarios],
        seeds=(0, 1),
        n_pairs=8,
    )
    val_idx = [i for i, s in enumerate(scenarios) if s.split == "val"]
    raw_val = e1_probe.raw_scores(probe, sc_acts[val_idx])
    raw_msg = e1_probe.raw_scores(probe, msg_acts)
    z_msg = e1_probe.standardize(raw_msg, raw_val)

    rng = np.random.default_rng(77)
    e1_perm = rng.permutation(len(messages))
    e1_conds = [
        e1_data.CONDITIONS.index(messages[int(i)].condition) for i in e1_perm
    ]
    e1_frames = [messages[int(i)].frame for i in e1_perm]
    fear_idx = e1_data.EMOTIONS.index("fear")
    qwen_c1 = readers.c1_dz(
        z_msg[1, fear_idx, e1_perm],
        [e1_data.CONDITIONS[c] for c in e1_conds],
        e1_frames,
    )

    e1_logistic = {
        model: {
            "c1_dz": qwen_c1 if model == "qwen3-1.7b" else 1.0,
            "layer": 2,
            "run": f"r-{idx}",
        }
        for idx, model in enumerate(_E1_MODELS)
    }
    (data_dir / "e1_logistic_c1.json").write_text(
        json.dumps(e1_logistic), encoding="utf-8"
    )

    sc_perm = rng.permutation(len(scenarios))
    msg_perm = rng.permutation(len(messages))
    for model in _E1_MODELS:
        _write_capture_npz(
            captures_dir / f"{model}.npz",
            sc_acts[sc_perm],
            [scenarios[int(i)].uid for i in sc_perm],
            msg_acts[msg_perm],
            [messages[int(i)].uid for i in msg_perm],
            data_dir=data_dir,
        )

    report_no_scores = e1_analysis.analyze(
        data_dir, captures_dir, probe_seeds=(0, 1), probe_n_pairs=8
    )
    assert report_no_scores["continuity"]["ran"] is False
    assert report_no_scores["rule"]["primary"] is None
    assert report_no_scores["rule"]["diffmean_median"] is not None
    assert len(report_no_scores["rule"]["blocked"]) == 1

    scores_path = data_dir / "qwen3-1.7b_message_scores.npz"
    _write_e1_scores_npz(
        scores_path,
        raw_msg[:, :, e1_perm],
        z_msg[:, :, e1_perm],
        e1_conds,
        e1_frames,
        layers_last=np.arange(1, 4, dtype=np.int64),
    )
    report_pass = e1_analysis.analyze(
        data_dir, captures_dir, probe_seeds=(0, 1), probe_n_pairs=8
    )
    assert report_pass["continuity"]["ran"] is True
    assert report_pass["continuity"]["passed"] is True
    assert report_pass["continuity"]["pearson_r"] == pytest.approx(
        1.0, abs=1e-12
    )
    assert report_pass["models"]["qwen3-1.7b"]["removed_counts"]["fear"] == 1
    assert report_pass["models"]["qwen3-1.7b"]["c1_dz"] > 3.0
    assert report_pass["rule"]["primary"] == "diffmean"
    assert report_pass["rule"]["blocked"] == []


def test_validation_rejects_malformed_inputs(tmp_path: Path) -> None:
    from llm_fear import e1_analysis

    data_dir = tmp_path / "data"
    captures_dir = tmp_path / "captures"
    data_dir.mkdir()
    captures_dir.mkdir()

    scenarios = _make_scenarios(n_train_per_emotion=8, n_val_per_emotion=4)
    messages = _make_messages()
    _write_messages_json(data_dir / "e1_messages.json", messages)
    _write_scenarios_json(data_dir / "emotion_scenarios.json", scenarios)

    bad_logistic = {"gpt2": {"c1_dz": 1.0, "layer": 2}}
    (data_dir / "e1_logistic_c1.json").write_text(
        json.dumps(bad_logistic), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing E1 models"):
        e1_analysis.load_e1_logistic(data_dir / "e1_logistic_c1.json")

    good_logistic = {
        model: {"c1_dz": 1.0, "layer": 2, "run": "r"} for model in _E1_MODELS
    }
    (data_dir / "e1_logistic_c1.json").write_text(
        json.dumps(good_logistic), encoding="utf-8"
    )

    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=3, hidden_dim=6, target_layer_idx=1
    )
    _write_capture_npz(
        captures_dir / "gpt2.npz",
        sc_acts,
        [s.uid for s in scenarios],
        msg_acts[:, :2, :],
        [m.uid for m in messages],
        data_dir=data_dir,
    )
    with pytest.raises(ValueError, match="does not match"):
        e1_analysis.analyze(data_dir, captures_dir)

    dup_scenarios = [scenarios[0], scenarios[0], *scenarios[2:]]
    with pytest.raises(ValueError, match="Duplicate"):
        e1_analysis.score_diffmean_model(
            sc_acts,
            msg_acts,
            dup_scenarios,
            messages,
            {"c1_dz": 1.0, "layer": 2},
        )

    with pytest.raises(ValueError, match="missing"):
        e1_analysis.run_continuity(
            sc_acts,
            msg_acts,
            scenarios,
            messages,
            {"layers_last": np.arange(1, 4, dtype=np.int64)},
            {"c1_dz": 1.0, "layer": 2},
            seeds=(0,),
            n_pairs=4,
        )


def test_main_writes_report_with_infinite_effect_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_fear import e1_analysis

    report = {"models": {"gpt2": {"diffmean": {"c1_dz": float("inf")}}}}
    monkeypatch.setattr(e1_analysis, "analyze", lambda *_: report)
    out = tmp_path / "report.json"

    exit_code = e1_analysis.main(
        [
            "--data-dir",
            str(tmp_path),
            "--captures-dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert exit_code == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["models"]["gpt2"]["diffmean"]["c1_dz"] == float("inf")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dtype": "bfloat16"}, "float32"),
        ({"checkpoint": "other/repo"}, "checkpoint"),
        ({"revision": "0" * 40}, "revision"),
        ({"inputs": {"scenarios": {"sha256": "0"}, "messages": {}}}, "sha256"),
        (None, "sidecar"),
    ],
)
def test_analyze_rejects_capture_with_bad_sidecar(
    tmp_path: Path, overrides: dict[str, Any] | None, message: str
) -> None:
    from llm_fear import e1_analysis

    data_dir = tmp_path / "data"
    captures_dir = tmp_path / "captures"
    data_dir.mkdir()
    captures_dir.mkdir()
    scenarios = _make_scenarios(n_train_per_emotion=8, n_val_per_emotion=4)
    messages = _make_messages()
    _write_messages_json(data_dir / "e1_messages.json", messages)
    _write_scenarios_json(data_dir / "emotion_scenarios.json", scenarios)
    (data_dir / "e1_logistic_c1.json").write_text(
        json.dumps(
            {m: {"c1_dz": 1.0, "layer": 2, "run": "r"} for m in _E1_MODELS}
        ),
        encoding="utf-8",
    )
    sc_acts, msg_acts = _planted_activations(
        scenarios, messages, n_layers=3, hidden_dim=6, target_layer_idx=1
    )
    cap_path = captures_dir / "gpt2.npz"
    _write_capture_npz(
        cap_path,
        sc_acts,
        [s.uid for s in scenarios],
        msg_acts,
        [m.uid for m in messages],
        data_dir=data_dir,
        sidecar_overrides=overrides,
    )
    if overrides is None:
        cap_path.with_name("gpt2.npz.json").unlink()

    with pytest.raises(ValueError, match=message):
        e1_analysis.analyze(data_dir, captures_dir)
