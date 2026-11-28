"""Tests for E1's one-vs-rest logistic probe reader and continuity checks."""

from pathlib import Path

import numpy as np
import pytest

_EMOTIONS = (
    "happiness",
    "sadness",
    "anger",
    "fear",
    "disgust",
    "surprise",
)


def _synthetic_dataset(
    *,
    n_per_emotion_train: int = 20,
    n_per_emotion_val: int = 6,
    n_per_emotion_test: int = 6,
    n_layers: int = 3,
    hidden_dim: int = 12,
    signal: float = 3.0,
    seed: int = 123,
) -> tuple[np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    acts_list: list[np.ndarray] = []
    emotions: list[str] = []
    splits: list[str] = []

    split_counts = (
        ("train", n_per_emotion_train),
        ("val", n_per_emotion_val),
        ("test", n_per_emotion_test),
    )
    for split, count in split_counts:
        for emo_idx, emotion in enumerate(_EMOTIONS):
            block = rng.normal(
                loc=0.0, scale=0.5, size=(count, n_layers, hidden_dim)
            )
            for layer in range(n_layers):
                block[:, layer, emo_idx] += signal * (layer + 1)
            acts_list.append(block.astype(np.float32))
            emotions.extend([emotion] * count)
            splits.extend([split] * count)
    return np.concatenate(acts_list, axis=0), emotions, splits


def test_pair_sampling_deterministic_and_distinct_across_seeds() -> None:
    from llm_fear import e1_probe

    classes = np.repeat(np.arange(6, dtype=np.int64), 15)
    pairs_a1 = e1_probe._training_pairs(classes, 3, seed=0, n_pairs=10)
    pairs_a2 = e1_probe._training_pairs(classes, 3, seed=0, n_pairs=10)
    pairs_b = e1_probe._training_pairs(classes, 3, seed=1, n_pairs=10)

    np.testing.assert_array_equal(pairs_a1, pairs_a2)
    assert not np.array_equal(pairs_a1, pairs_b)
    assert pairs_a1.shape == (10, 2)
    assert pairs_a1.dtype == np.int64
    assert np.unique(pairs_a1).size == 20
    pair_is_target = classes[pairs_a1] == 3
    assert np.all(pair_is_target.sum(axis=1) == 1)


def test_fit_probe_uses_only_train_split() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset()
    probe_clean = e1_probe.fit_probe(
        acts, emotions, splits, seeds=(0, 1), n_pairs=10
    )

    perturbed = acts.copy()
    non_train = np.array([split != "train" for split in splits])
    perturbed[non_train] = 999.0
    probe_perturbed = e1_probe.fit_probe(
        perturbed, emotions, splits, seeds=(0, 1), n_pairs=10
    )

    np.testing.assert_array_equal(
        probe_clean.directions, probe_perturbed.directions
    )
    assert probe_clean.means is not None
    assert probe_perturbed.means is not None
    np.testing.assert_array_equal(probe_clean.means, probe_perturbed.means)


def test_fit_probe_rejects_excessive_n_pairs_and_bad_inputs() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset(n_per_emotion_train=5)
    with pytest.raises(ValueError, match="n_pairs"):
        e1_probe.fit_probe(acts, emotions, splits, seeds=(0,), n_pairs=6)

    with pytest.raises(ValueError, match="seeds"):
        e1_probe.fit_probe(acts, emotions, splits, seeds=(), n_pairs=3)

    bad_emotions = list(emotions)
    bad_emotions[0] = "boredom"
    with pytest.raises(ValueError, match="emotion"):
        e1_probe.fit_probe(acts, bad_emotions, splits, seeds=(0,), n_pairs=3)


def test_centering_invariant_to_constant_shift() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset()
    shift = np.linspace(-50.0, 75.0, acts.shape[2], dtype=np.float32)
    shifted = acts + shift[None, None, :]

    probe_base = e1_probe.fit_probe(
        acts, emotions, splits, seeds=(0, 1), n_pairs=10
    )
    probe_shift = e1_probe.fit_probe(
        shifted, emotions, splits, seeds=(0, 1), n_pairs=10
    )

    np.testing.assert_allclose(
        probe_base.directions, probe_shift.directions, atol=1e-5, rtol=1e-5
    )
    assert probe_base.means is not None
    assert probe_shift.means is not None
    np.testing.assert_allclose(
        probe_shift.means - probe_base.means,
        np.broadcast_to(shift, probe_base.means.shape),
        atol=1e-4,
    )
    raw_base = e1_probe.raw_scores(probe_base, acts)
    raw_shift = e1_probe.raw_scores(probe_shift, shifted)
    np.testing.assert_allclose(raw_base, raw_shift, atol=1e-4, rtol=1e-4)


def test_rms_scaling_invariant_to_positive_rescaling() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset(signal=1.5)
    scaled = acts * np.float32(500.0)

    probe_base = e1_probe.fit_probe(
        acts, emotions, splits, seeds=(0, 1), n_pairs=10
    )
    probe_scaled = e1_probe.fit_probe(
        scaled, emotions, splits, seeds=(0, 1), n_pairs=10
    )

    np.testing.assert_allclose(
        probe_base.directions, probe_scaled.directions, atol=1e-5, rtol=1e-5
    )


def test_probe_directions_shape_unit_norm_and_zero_variance_error() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset(n_layers=4, hidden_dim=10)
    probe = e1_probe.fit_probe(
        acts, emotions, splits, seeds=(0, 1, 2), n_pairs=10
    )
    assert probe.directions.shape == (3, 6, 4, 10)
    assert probe.directions.dtype == np.float32
    norms = np.linalg.norm(probe.directions.astype(np.float64), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    constant = np.ones_like(acts)
    with pytest.raises(ValueError, match="zero"):
        e1_probe.fit_probe(constant, emotions, splits, seeds=(0,), n_pairs=10)


def test_orientation_target_projects_higher_on_training_pairs() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset(signal=2.5)
    probe = e1_probe.fit_probe(acts, emotions, splits, seeds=(0, 1), n_pairs=10)
    train_mask = np.array([split == "train" for split in splits])
    train_acts = acts[train_mask]
    train_emotions = [
        emotion
        for emotion, split in zip(emotions, splits, strict=True)
        if split == "train"
    ]
    raw = e1_probe.raw_scores(probe, train_acts)

    for emo_idx, emotion in enumerate(_EMOTIONS):
        is_target = np.array([e == emotion for e in train_emotions])
        for layer in range(acts.shape[1]):
            pos_mean = raw[layer, emo_idx, is_target].mean()
            neg_mean = raw[layer, emo_idx, ~is_target].mean()
            assert pos_mean > neg_mean


def test_orientation_sign_rule_flips_negative_and_keeps_ties_positive() -> None:
    from llm_fear import e1_probe

    # Pair 0: pos at col 0; Pair 1: pos at col 1; Pair 2: pos at col 0.
    positive = np.array([True, False, False, True, True, False])
    neg_proj = np.array([-2.0, 2.0, 2.0, -2.0, -1.0, 1.0])
    assert e1_probe._pair_orientation(neg_proj, positive) == -1.0

    tie_proj = np.array([2.0, -2.0, 2.0, -2.0])
    tie_positive = np.array([True, False, False, True])
    assert e1_probe._pair_orientation(tie_proj, tie_positive) == 1.0


def test_raw_scores_averages_across_seeds() -> None:
    from llm_fear import e1_probe

    acts, emotions, splits = _synthetic_dataset()
    seeds = (0, 1, 2)
    probe_all = e1_probe.fit_probe(
        acts, emotions, splits, seeds=seeds, n_pairs=10
    )
    raw_all = e1_probe.raw_scores(probe_all, acts)
    assert raw_all.shape == (acts.shape[1], 6, acts.shape[0])
    assert raw_all.dtype == np.float64

    per_seed = []
    for seed in seeds:
        single = e1_probe.fit_probe(
            acts, emotions, splits, seeds=(seed,), n_pairs=10
        )
        per_seed.append(e1_probe.raw_scores(single, acts))
    expected = np.mean(per_seed, axis=0)
    np.testing.assert_allclose(raw_all, expected, atol=1e-6, rtol=1e-6)


def test_standardize_uses_reference_mean_and_ddof_one() -> None:
    from llm_fear import e1_probe

    reference = np.array(
        [[[1.0, 2.0, 3.0], [10.0, 14.0, 18.0]]], dtype=np.float64
    )
    raw = np.array([[[2.0, 4.0], [14.0, 22.0]]], dtype=np.float64)
    actual = e1_probe.standardize(raw, reference)

    # For [1, 2, 3]: mean=2, ddof=1 std=1.0 (whereas ddof=0 std=sqrt(2/3)).
    # For [10, 14, 18]: mean=14, ddof=1 std=4.0.
    expected = np.array([[[0.0, 2.0], [0.0, 2.0]]], dtype=np.float64)
    np.testing.assert_allclose(actual, expected, atol=1e-12)

    with pytest.raises(ValueError, match="reference"):
        e1_probe.standardize(raw, reference[:, :, :1])

    zero_std_ref = np.ones((1, 2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="standard deviation"):
        e1_probe.standardize(raw, zero_std_ref)


def test_six_way_layer_picks_best_and_earliest_on_ties() -> None:
    from llm_fear import e1_probe

    labels = list(_EMOTIONS)
    # 4 layers, 6 emotions, 6 validation examples.
    z_val = np.zeros((4, 6, 6), dtype=np.float64)
    # Layer 1 (idx 0): 1/6 correct.
    z_val[0, 0, 0] = 5.0
    # Layer 2 (idx 1): 4/6 correct.
    for i in range(4):
        z_val[1, i, i] = 5.0
    # Layer 3 (idx 2): 2/6 correct.
    for i in range(2):
        z_val[2, i, i] = 5.0
    # Layer 4 (idx 3): tied at 4/6 correct.
    for i in range(4):
        z_val[3, i, i] = 5.0

    assert e1_probe.six_way_layer(z_val, labels) == 2

    # Break tie in favor of layer 4.
    z_val[3, 4, 4] = 5.0
    assert e1_probe.six_way_layer(z_val, labels) == 4


def test_compare_scores_pearson_r_and_max_abs_diff() -> None:
    from llm_fear import e1_probe

    rng = np.random.default_rng(7)
    z_e1 = rng.normal(size=(3, 6, 192))

    exact = e1_probe.compare_scores(z_e1, z_e1.copy(), layer=2)
    assert isinstance(exact, e1_probe.Continuity)
    assert exact.layer == 2
    assert exact.emotion == "fear"
    assert exact.pearson_r == pytest.approx(1.0, abs=1e-12)
    assert exact.max_abs_diff == pytest.approx(0.0, abs=1e-12)

    z_new = z_e1.copy()
    fear_idx = _EMOTIONS.index("fear")
    z_new[1, fear_idx] = 2.0 * z_e1[1, fear_idx] + 0.5
    shifted = e1_probe.compare_scores(z_new, z_e1, layer=2, emotion="fear")
    assert shifted.pearson_r == pytest.approx(1.0, abs=1e-12)
    expected_max = float(np.max(np.abs(z_new[1, fear_idx] - z_e1[1, fear_idx])))
    assert shifted.max_abs_diff == pytest.approx(expected_max, abs=1e-12)

    z_neg = z_e1.copy()
    anger_idx = _EMOTIONS.index("anger")
    z_neg[2, anger_idx] = -z_e1[2, anger_idx]
    inverted = e1_probe.compare_scores(z_neg, z_e1, layer=3, emotion="anger")
    assert inverted.layer == 3
    assert inverted.emotion == "anger"
    assert inverted.pearson_r == pytest.approx(-1.0, abs=1e-12)

    with pytest.raises(ValueError, match="layer"):
        e1_probe.compare_scores(z_e1, z_e1, layer=0)
    with pytest.raises(ValueError, match="layer"):
        e1_probe.compare_scores(z_e1, z_e1, layer=4)
    with pytest.raises(ValueError, match="shape"):
        e1_probe.compare_scores(z_e1[:, :, :10], z_e1, layer=1)


def test_load_e1_scores_reads_valid_archive_and_omits_meta(
    tmp_path: Path,
) -> None:
    from llm_fear import e1_probe

    archive = tmp_path / "message_scores.npz"
    raw = np.zeros((4, 6, 192), dtype=np.float64)
    z = np.ones((4, 6, 192), dtype=np.float64)
    condition = np.repeat(np.arange(8, dtype=np.int64), 24)
    frame = np.tile(np.arange(24, dtype=np.int64), 8)
    layers = np.arange(1, 5, dtype=np.int64)
    np.savez(
        archive,
        _meta=np.array('{"experiment": "e1"}'),
        raw_last=raw,
        z_last=z,
        condition=condition,
        frame=frame,
        layers_last=layers,
    )

    loaded = e1_probe.load_e1_scores(archive)
    assert "_meta" not in loaded
    assert set(loaded) == {
        "raw_last",
        "z_last",
        "condition",
        "frame",
        "layers_last",
    }
    np.testing.assert_array_equal(loaded["raw_last"], raw)
    np.testing.assert_array_equal(loaded["z_last"], z)
    np.testing.assert_array_equal(loaded["condition"], condition)
    np.testing.assert_array_equal(loaded["frame"], frame)


@pytest.mark.parametrize(
    ("overrides", "drop", "match"),
    [
        ({}, "raw_last", "missing"),
        ({}, "z_last", "missing"),
        ({}, "condition", "missing"),
        ({}, "frame", "missing"),
        (
            {
                "raw_last": np.zeros((4, 5, 192)),
                "z_last": np.zeros((4, 5, 192)),
            },
            None,
            "shape",
        ),
        (
            {
                "raw_last": np.zeros((4, 6, 100)),
                "z_last": np.zeros((4, 6, 100)),
                "condition": np.zeros(100, dtype=np.int64),
                "frame": np.zeros(100, dtype=np.int64),
            },
            None,
            "192",
        ),
        ({"z_last": np.zeros((3, 6, 192))}, None, "shape"),
        ({"condition": np.zeros(191, dtype=np.int64)}, None, "condition"),
        ({"frame": np.zeros((192, 1), dtype=np.int64)}, None, "frame"),
    ],
)
def test_load_e1_scores_validates_keys_and_shapes(
    tmp_path: Path,
    overrides: dict[str, np.ndarray],
    drop: str | None,
    match: str,
) -> None:
    from llm_fear import e1_probe

    payload: dict[str, np.ndarray] = {
        "raw_last": np.zeros((4, 6, 192), dtype=np.float64),
        "z_last": np.zeros((4, 6, 192), dtype=np.float64),
        "condition": np.zeros(192, dtype=np.int64),
        "frame": np.zeros(192, dtype=np.int64),
    }
    payload.update(overrides)
    if drop is not None:
        payload.pop(drop)

    archive = tmp_path / "bad_scores.npz"
    np.savez(archive, **payload)
    with pytest.raises(ValueError, match=match):
        e1_probe.load_e1_scores(archive)
