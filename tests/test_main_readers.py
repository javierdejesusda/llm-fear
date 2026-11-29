"""Tests for WP5, WP6, WP8, and WP12 readers, geometry, and nulls."""

from __future__ import annotations

import numpy as np

from llm_fear import e1_data, main_readers


def _synthetic_scenarios(
    *,
    n_per_class: int = 12,
    layers: int = 6,
    hidden: int = 16,
    signal_layer: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    emotions = list(e1_data.EMOTIONS)
    train_acts_list = []
    train_emo: list[str] = []
    val_acts_list = []
    val_emo: list[str] = []

    for e_idx, emo in enumerate(emotions):
        base_vec = np.zeros(hidden, dtype=np.float64)
        base_vec[e_idx % hidden] = 3.0
        for split_list, split_emo in (
            (train_acts_list, train_emo),
            (val_acts_list, val_emo),
        ):
            block = rng.normal(0.0, 0.4, size=(n_per_class, layers, hidden))
            # Strongest class separation at signal_layer (0-based index).
            block[:, signal_layer, :] += base_vec
            # Mild signal on neighboring layers so 5-layer stack has signal.
            for l_idx in range(layers):
                if l_idx != signal_layer:
                    block[:, l_idx, :] += 0.35 * base_vec
            split_list.append(block)
            split_emo.extend([emo] * n_per_class)

    return (
        np.concatenate(train_acts_list, axis=0),
        train_emo,
        np.concatenate(val_acts_list, axis=0),
        val_emo,
    )


def test_fit_emotion_bank_satisfies_conflict_c12_algebra() -> None:
    train_x, train_y, val_x, val_y = _synthetic_scenarios(signal_layer=4)
    bank = main_readers.fit_emotion_bank(train_x, train_y, val_x, val_y)

    assert bank.primary_layer == 5  # 1-based layer 5 == index 4
    assert bank.primary_val_auc > 0.95
    assert set(bank.emotion_directions.keys()) == set(e1_data.EMOTIONS)
    assert bank.fear_vs_negative.shape == (6, 16)
    assert bank.fear_minus_sadness.shape == (6, 16)
    assert bank.fear_minus_anger.shape == (6, 16)

    # Plan 3.4 Conflict C12: for mean-of-class-means DiffMean,
    # unnormalized diffmean(fear) - diffmean(sad) == 6/5 * (mu_fear - mu_sad).
    # Test on exact unnormalized class means directly.
    means = {
        emo: train_x[[i for i, y in enumerate(train_y) if y == emo]].mean(
            axis=0
        )
        for emo in e1_data.EMOTIONS
    }
    ovr_fear = means["fear"] - np.mean(
        [m for k, m in means.items() if k != "fear"], axis=0
    )
    ovr_sad = means["sadness"] - np.mean(
        [m for k, m in means.items() if k != "sadness"], axis=0
    )
    lhs = ovr_fear - ovr_sad
    rhs = (6.0 / 5.0) * (means["fear"] - means["sadness"])
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)
    # Normalized direction matches bank.fear_minus_sadness exactly.
    lhs_unit = lhs / np.linalg.norm(lhs, axis=-1, keepdims=True)
    cos = np.sum(lhs_unit * bank.fear_minus_sadness, axis=-1)
    np.testing.assert_allclose(cos, 1.0, atol=1e-12)


def test_fit_secondary_readers_scores_all_four_methods_accurately() -> None:
    train_x, train_y, val_x, val_y = _synthetic_scenarios(signal_layer=3)
    bank = main_readers.fit_emotion_bank(train_x, train_y, val_x, val_y)
    sec = main_readers.fit_secondary_readers(
        train_x,
        train_y,
        val_x,
        val_y,
        primary_direction=bank.emotion_directions["fear"][
            bank.primary_layer - 1
        ],
    )

    assert set(sec.keys()) == {
        "logistic_probe",
        "lat",
        "denoised_diffmean",
        "stack_5layer",
    }
    for name, reader in sec.items():
        assert reader.val_auc > 0.90, f"{name} val_auc={reader.val_auc}"
        assert reader.val_sd > 0.0
        scores = reader.score(val_x)
        assert scores.shape == (val_x.shape[0],)
        assert np.all(np.isfinite(scores))
    # Linear single-layer readers expose cosine with primary direction.
    assert sec["lat"].cosine_with_primary is not None
    assert sec["denoised_diffmean"].cosine_with_primary is not None
    assert sec["logistic_probe"].cosine_with_primary is not None
    assert sec["stack_5layer"].cosine_with_primary is None


def test_fit_vad_and_orthogonalize_removes_valence_and_arousal() -> None:
    rng = np.random.default_rng(7)
    n_train, n_eval, hidden = 120, 60, 12
    v_true = np.zeros(hidden)
    v_true[0] = 1.0
    a_true = np.zeros(hidden)
    a_true[1] = 1.0
    fear_raw = np.zeros(hidden)
    fear_raw[0] = -0.6
    fear_raw[1] = 0.5
    fear_raw[2] = 0.6245
    fear_dir = fear_raw / np.linalg.norm(fear_raw)

    v_tr = rng.uniform(1.0, 5.0, size=n_train)
    a_tr = rng.uniform(1.0, 5.0, size=n_train)
    x_tr = (
        np.outer(v_tr - 3.0, v_true)
        + np.outer(a_tr - 3.0, a_true)
        + rng.normal(0.0, 0.15, size=(n_train, hidden))
    )
    v_ev = rng.uniform(1.0, 5.0, size=n_eval)
    a_ev = rng.uniform(1.0, 5.0, size=n_eval)
    x_ev = (
        np.outer(v_ev - 3.0, v_true)
        + np.outer(a_ev - 3.0, a_true)
        + rng.normal(0.0, 0.15, size=(n_eval, hidden))
    )

    res = main_readers.fit_vad_and_orthogonalize(
        x_tr, v_tr, a_tr, x_ev, v_ev, a_ev, fear_dir
    )
    assert res.valence_eval_r > 0.90
    assert res.arousal_eval_r > 0.90
    assert abs(float(np.dot(res.orth_fear_dir, res.valence_dir))) < 1e-10
    assert abs(float(np.dot(res.orth_fear_dir, res.arousal_dir))) < 1e-10
    assert np.isclose(np.linalg.norm(res.orth_fear_dir), 1.0)
    assert res.cos_fear_valence < -0.4
    assert res.cos_fear_arousal > 0.3


def test_compute_geometry_pca_supervised_and_rsa_detects_stakeholder() -> None:
    rng = np.random.default_rng(11)
    n_scen, n_frames, layers, hidden = 60, 16, 4, 10
    scen_frozen = rng.normal(0.0, 1.0, size=(n_scen, hidden))
    scen_early = rng.normal(0.0, 1.0, size=(n_scen, hidden))
    fear_dir = np.zeros(hidden)
    fear_dir[0] = 1.0

    # Construct core_acts_all_layers (n_frames, 8, L, H) where layer 2 carries
    # a clean stakeholder signal on S-D (idx 0) and A-D (idx 4).
    core_all = rng.normal(0.0, 0.1, size=(n_frames, 8, layers, hidden))
    # Verb effect on dim 1 across all layers
    for cell_idx in (0, 2, 4, 6):
        core_all[:, cell_idx, :, 1] += 1.0
    # Stakeholder signal on dim 0 at layer 2 (only S-D and A-D)
    core_all[:, 0, 2, 0] += 3.0
    core_all[:, 4, 2, 0] += 3.0

    geom = main_readers.compute_geometry(
        scenario_acts_frozen=scen_frozen,
        core_acts_frozen=core_all[:, :, 2, :].reshape(-1, hidden),
        scenario_acts_early=scen_early,
        core_acts_early=core_all[:, :, 0, :].reshape(-1, hidden),
        core_acts_all_layers=core_all,
        fear_direction=fear_dir,
    )
    assert geom.pca_scenarios_frozen.shape == (n_scen, 2)
    assert geom.pca_core_frozen.shape == (n_frames * 8, 2)
    assert geom.pca_core_early.shape == (n_frames * 8, 2)
    assert geom.supervised_core.shape == (n_frames * 8, 2)
    assert geom.rsa_per_frame.shape == (n_frames, layers, 4)
    # Partial stakeholder RSA (index 3) is strongly positive at layer 2.
    assert float(geom.rsa_per_frame[:, 2, 3].mean()) > 0.3


def test_compute_nulls_and_transfer_shapes_and_calibration() -> None:
    train_x, train_y, val_x, val_y = _synthetic_scenarios(
        n_per_class=10, layers=1, hidden=12, signal_layer=0, seed=5
    )
    rng = np.random.default_rng(5)
    n_frames, hidden = 20, 12
    # Plant S-D > S-P on dim 0 (the fear dim in _synthetic_scenarios)
    core_x = rng.normal(0.0, 0.3, size=(n_frames, 8, hidden))
    core_x[:, 0, 0] += 2.0  # S-D
    direct_x = rng.normal(0.0, 0.3, size=(12, 2, hidden))
    direct_x[:, 0, 0] += 2.5  # G1

    nulls = main_readers.compute_nulls(
        train_x[:, 0, :],
        train_y,
        val_x[:, 0, :],
        val_y,
        core_x,
        n_random=50,
        n_shuffled=50,
        seed=0,
    )
    assert nulls.random_s_valsd.shape == (50,)
    assert nulls.random_i_valsd.shape == (50,)
    assert nulls.random_s_raw.shape == (50,)
    assert nulls.random_i_raw.shape == (50,)
    assert nulls.shuffled_s_valsd.shape == (50,)
    assert nulls.shuffled_i_valsd.shape == (50,)
    assert np.all(np.isfinite(nulls.shuffled_i_valsd))

    xfer = main_readers.compute_transfer(core_x, direct_x)
    assert xfer.direct_to_core_s.shape == (n_frames,)
    assert xfer.direct_to_core_i.shape == (n_frames,)
    assert xfer.core_to_direct.shape == (12,)
    assert xfer.cosine_direct_core > 0.8
    assert float(xfer.direct_to_core_i.mean()) > 1.0
    assert float(xfer.core_to_direct.mean()) > 1.0
