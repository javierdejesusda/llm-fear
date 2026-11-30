"""Tests for WP13 reader reconstruction (A0) and the frame split."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest

from llm_fear import e1_data, main_pass, models, wp13_readers


@pytest.fixture(scope="module")
def tiny_main_pass(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[object, object, main_pass.DatasetPaths, pathlib.Path, dict]:
    from test_main_pass import (
        _FakeCausalLM,
        _FakeTokenizer,
        _write_tiny_datasets,
    )

    root = tmp_path_factory.mktemp("wp13_main_pass")
    paths = _write_tiny_datasets(root)
    tokenizer = _FakeTokenizer(family="qwen3")
    model = _FakeCausalLM(vocab_size=800, hidden=12, num_layers=4).eval()
    summary = main_pass.run_model_pass(
        model=model,
        tokenizer=tokenizer,
        checkpoint=models.CHECKPOINTS["qwen3-4b"],
        datasets=paths,
        out_dir=root / "out",
        batch_size=8,
        n_random=4,
        n_shuffled=4,
    )
    npz_path = root / "out" / "qwen3-4b" / "projections.npz"
    return model, tokenizer, paths, npz_path, summary


def test_reconstruct_readers_matches_saved_main_pass_projections(
    tiny_main_pass: tuple,
) -> None:
    model, tokenizer, paths, npz_path, summary = tiny_main_pass
    recon = wp13_readers.reconstruct_readers(
        model,
        tokenizer,
        models.CHECKPOINTS["qwen3-4b"],
        paths,
        batch_size=8,
    )
    p0 = summary["position_summaries"]["prepared_response"]

    assert recon.primary_layer == p0["primary_layer"]
    assert recon.fear_directions.shape == (4, 12)
    assert recon.emotion_directions.shape == (6, 4, 12)
    np.testing.assert_allclose(
        recon.emotion_directions[e1_data.EMOTIONS.index("fear")],
        recon.fear_directions,
    )
    assert len(recon.core_item_ids) == 4 * 8
    assert recon.core_proj_valsd.shape == (32, 4)
    with np.load(npz_path) as npz:
        np.testing.assert_allclose(
            recon.fear_val_means, npz["pos_fear_val_means"][0], rtol=1e-6
        )
        np.testing.assert_allclose(
            recon.fear_val_sds, npz["pos_fear_val_sds"][0], rtol=1e-6
        )
    vad = summary["vad_orthogonalization"]
    cos = float(
        recon.valence_direction @ recon.fear_directions[recon.primary_layer - 1]
    )
    assert cos == pytest.approx(vad["cos_fear_valence"], abs=1e-6)

    report = wp13_readers.compare_with_saved(recon, npz_path, band=(2, 3))

    assert report["passed"] is True
    assert report["checked_layers"] == sorted({2, 3, recon.primary_layer})
    assert len(report["per_layer"]) == 4
    for row in report["per_layer"]:
        assert row["pearson_r"] >= 0.9999
        assert row["max_abs_diff_valsd"] < 1e-4


def test_compare_with_saved_fails_when_projections_differ(
    tiny_main_pass: tuple,
    tmp_path: pathlib.Path,
) -> None:
    model, tokenizer, paths, npz_path, _ = tiny_main_pass
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, models.CHECKPOINTS["qwen3-4b"], paths, batch_size=8
    )
    with np.load(npz_path) as npz:
        payload = {key: npz[key] for key in npz.files}
    noise = np.random.default_rng(0).standard_normal(
        payload["pos_fear_all_layers"].shape
    )
    payload["pos_fear_all_layers"] = (
        payload["pos_fear_all_layers"] + 10.0 * noise
    ).astype(np.float32)
    bad_path = tmp_path / "projections.npz"
    np.savez(bad_path, **payload)

    report = wp13_readers.compare_with_saved(recon, bad_path, band=(2, 3))

    assert report["passed"] is False


def test_save_and_load_directions_round_trip_as_float32(
    tiny_main_pass: tuple,
    tmp_path: pathlib.Path,
) -> None:
    model, tokenizer, paths, _, _ = tiny_main_pass
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, models.CHECKPOINTS["qwen3-4b"], paths, batch_size=8
    )
    out = tmp_path / "directions.npz"

    wp13_readers.save_directions(recon, out)
    loaded = wp13_readers.load_directions(out)

    assert loaded["primary_layer"] == recon.primary_layer
    for key in (
        "fear_directions",
        "emotion_directions",
        "valence_direction",
        "fear_val_means",
        "fear_val_sds",
    ):
        assert loaded[key].dtype == np.float32
    np.testing.assert_allclose(
        loaded["fear_directions"], recon.fear_directions, rtol=1e-6
    )
    assert tuple(loaded["emotion_names"]) == e1_data.EMOTIONS


def test_frame_split_permutes_sorted_ids_with_fixed_seed() -> None:
    ids = [f"c{idx:03d}" for idx in range(152, 0, -1)]

    split = wp13_readers.frame_split(ids)

    expected = np.random.default_rng(13013).permutation(sorted(ids)).tolist()
    assert split["calibration"] == expected[:32]
    assert split["test"] == expected[32:]
    assert len(split["test"]) == 120
    assert wp13_readers.frame_split(list(reversed(ids))) == split


def test_frame_split_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        wp13_readers.frame_split(
            ["c001", "c001", *[f"x{i}" for i in range(40)]]
        )


def test_write_frame_split_writes_json_and_refuses_a_different_file(
    tmp_path: pathlib.Path,
) -> None:
    ids = [f"c{idx:03d}" for idx in range(1, 153)]
    path = tmp_path / "wp13" / "frame_split.json"

    written = wp13_readers.write_frame_split(path, ids)
    again = wp13_readers.write_frame_split(path, ids)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["seed"] == 13013
    assert payload["calibration"] == written["calibration"]
    assert payload["test"] == written["test"]
    assert again == written
    with pytest.raises(ValueError, match="differs"):
        wp13_readers.write_frame_split(path, ids[:-1])


def test_verify_frame_split_checks_test_frames_and_split_contents(
    tmp_path: pathlib.Path,
) -> None:
    ids = [f"c{idx:03d}" for idx in range(1, 45)]
    path = tmp_path / "frame_split.json"
    split = wp13_readers.write_frame_split(path, ids)

    info = wp13_readers.verify_frame_split(path, list(reversed(split["test"])))
    assert info["n_test"] == len(split["test"])
    assert info["n_calibration"] == wp13_readers.N_CALIBRATION_FRAMES
    assert info["seed"] == wp13_readers.FRAME_SPLIT_SEED
    assert info["sha256"] == main_pass._sha256_file(path)

    with pytest.raises(ValueError, match="test frame"):
        wp13_readers.verify_frame_split(path, split["test"][:-1])
    swapped = [*split["test"][:-1], split["calibration"][0]]
    with pytest.raises(ValueError, match="test frame"):
        wp13_readers.verify_frame_split(path, swapped)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["test"] = list(reversed(payload["test"]))
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="frame_split"):
        wp13_readers.verify_frame_split(tampered, payload["test"])
    with pytest.raises(FileNotFoundError):
        wp13_readers.verify_frame_split(tmp_path / "missing.json", [])


def test_reconstruct_readers_chunks_stay_batch_aligned(
    tiny_main_pass: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer, paths, npz_path, _ = tiny_main_pass
    monkeypatch.setattr(wp13_readers, "_BATCHES_PER_CHUNK", 1)

    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, models.CHECKPOINTS["qwen3-4b"], paths, batch_size=8
    )
    report = wp13_readers.compare_with_saved(recon, npz_path, band=(2, 3))

    assert report["passed"] is True
    assert max(r["max_abs_diff_valsd"] for r in report["per_layer"]) < 1e-4


def test_compare_with_saved_rejects_layer_count_mismatch(
    tiny_main_pass: tuple,
    tmp_path: pathlib.Path,
) -> None:
    model, tokenizer, paths, npz_path, _ = tiny_main_pass
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, models.CHECKPOINTS["qwen3-4b"], paths, batch_size=8
    )
    with np.load(npz_path) as npz:
        payload = {key: npz[key] for key in npz.files}
    payload["pos_fear_all_layers"] = payload["pos_fear_all_layers"][..., :3]
    payload["pos_fear_val_means"] = payload["pos_fear_val_means"][..., :3]
    payload["pos_fear_val_sds"] = payload["pos_fear_val_sds"][..., :3]
    short_path = tmp_path / "projections.npz"
    np.savez(short_path, **payload)

    with pytest.raises(ValueError, match="layer count"):
        wp13_readers.compare_with_saved(recon, short_path, band=(2, 3))


def test_fit_emobank_valence_all_layers_matches_primary_layer_vad(
    tiny_main_pass: tuple,
) -> None:
    model, tokenizer, paths, _, _ = tiny_main_pass
    checkpoint = models.CHECKPOINTS["qwen3-4b"]
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, checkpoint, paths, batch_size=8
    )

    val_dirs = wp13_readers.fit_emobank_valence_all_layers(
        model, tokenizer, checkpoint, paths.emobank, batch_size=8
    )

    assert val_dirs.shape == (4, 12)
    np.testing.assert_allclose(np.linalg.norm(val_dirs, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        val_dirs[recon.primary_layer - 1], recon.valence_direction, atol=1e-6
    )


def test_orthogonalize_directions_removes_reference_component_per_layer() -> (
    None
):
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((4, 12))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    raw = rng.standard_normal((4, 12))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)

    orth = wp13_readers.orthogonalize_directions(raw, ref)

    assert orth.shape == (4, 12)
    np.testing.assert_allclose(np.linalg.norm(orth, axis=1), 1.0, atol=1e-12)
    dots = np.einsum("lh,lh->l", orth, ref)
    np.testing.assert_allclose(dots, 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="collinear"):
        wp13_readers.orthogonalize_directions(ref, ref)


def test_capture_val_scenarios_matches_fear_val_stats(
    tiny_main_pass: tuple,
) -> None:
    model, tokenizer, paths, _, _ = tiny_main_pass
    checkpoint = models.CHECKPOINTS["qwen3-4b"]
    recon = wp13_readers.reconstruct_readers(
        model, tokenizer, checkpoint, paths, batch_size=8, include_valence=False
    )

    va_acts = wp13_readers.capture_val_scenarios(
        model, tokenizer, checkpoint, paths.scenarios, batch_size=8
    )

    assert va_acts.ndim == 3
    assert va_acts.shape[1:] == (4, 12)
    projs = np.einsum(
        "nlh,lh->nl", va_acts.astype(np.float64), recon.fear_directions
    )
    np.testing.assert_allclose(
        projs.mean(axis=0), recon.fear_val_means, rtol=1e-5
    )
    np.testing.assert_allclose(
        projs.std(axis=0, ddof=1), recon.fear_val_sds, rtol=1e-5
    )


def test_derive_named_seed_matches_seed_sequence_and_rejects_empty() -> None:
    digest = hashlib.sha256(b"primary:A1").digest()
    hi = int.from_bytes(digest[:4], "big")
    lo = int.from_bytes(digest[4:8], "big")
    expected = int(
        np.random.SeedSequence(13013, spawn_key=(5, hi, lo)).generate_state(
            1, dtype=np.uint32
        )[0]
    )

    assert wp13_readers.derive_named_seed(13013, 5, "primary:A1") == expected
    assert wp13_readers.derive_named_seed(13013, 7, "primary:A1") != expected
    with pytest.raises(ValueError, match="non-empty"):
        wp13_readers.derive_named_seed(13013, 5, "")
