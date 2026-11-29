"""Readers, valence/arousal orthogonalization, geometry, transfer, and nulls."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from llm_fear import e1_data, readers

NEGATIVE_OTHER_EMOTIONS: tuple[str, ...] = ("sadness", "anger", "disgust")
RSA_MATRIX_NAMES: tuple[str, ...] = (
    "verb",
    "noun_owner",
    "stakeholder",
    "stakeholder_partial",
)


def _unit_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize a zero direction vector.")
    return vectors / norms


def _cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclasses.dataclass(frozen=True)
class EmotionBank:
    """Six-emotion DiffMean directions, contrasts, and primary layer choice.

    Attributes:
        primary_layer: 1-based layer selected for the primary fear direction.
        primary_val_auc: Held-out validation AUC at ``primary_layer``.
        primary_val_separation: Held-out separation at ``primary_layer``.
        layer_aucs: Per-layer fear validation AUCs, shape ``(L,)``.
        emotion_directions: Mapping from each of the 6 emotions to its
            unit-norm one-vs-rest DiffMean direction array of shape ``(L, H)``.
        emotion_val_means: Per-emotion validation projection means ``(L,)``.
        emotion_val_sds: Per-emotion validation projection SDs ``(L,)``.
        fear_vs_negative: Unit-norm ``fear - mean(sadness, anger, disgust)``
            direction array of shape ``(L, H)``.
        fear_vs_negative_val_means: Validation means of ``fear_vs_negative``.
        fear_vs_negative_val_sds: Validation SDs of ``fear_vs_negative``.
        fear_minus_sadness: Unit-norm ``mean(fear) - mean(sadness)`` ``(L, H)``.
        fear_minus_sadness_val_means: Validation means of pairwise direction.
        fear_minus_sadness_val_sds: Validation SDs of pairwise direction.
        fear_minus_anger: Unit-norm ``mean(fear) - mean(anger)`` ``(L, H)``.
        fear_minus_anger_val_means: Validation means of pairwise direction.
        fear_minus_anger_val_sds: Validation SDs of pairwise direction.
    """

    primary_layer: int
    primary_val_auc: float
    primary_val_separation: float
    layer_aucs: tuple[float, ...]
    emotion_directions: Mapping[str, NDArray[np.float64]]
    emotion_val_means: Mapping[str, NDArray[np.float64]]
    emotion_val_sds: Mapping[str, NDArray[np.float64]]
    fear_vs_negative: NDArray[np.float64]
    fear_vs_negative_val_means: NDArray[np.float64]
    fear_vs_negative_val_sds: NDArray[np.float64]
    fear_minus_sadness: NDArray[np.float64]
    fear_minus_sadness_val_means: NDArray[np.float64]
    fear_minus_sadness_val_sds: NDArray[np.float64]
    fear_minus_anger: NDArray[np.float64]
    fear_minus_anger_val_means: NDArray[np.float64]
    fear_minus_anger_val_sds: NDArray[np.float64]


def fit_emotion_bank(
    train_acts: ArrayLike,
    train_emotions: Sequence[str],
    val_acts: ArrayLike,
    val_emotions: Sequence[str],
) -> EmotionBank:
    """Fits all six emotion DiffMean directions and fear contrast directions.

    Args:
        train_acts: Filtered training scenario activations ``(n_tr, L, H)``.
        train_emotions: Emotion labels for training scenarios.
        val_acts: Filtered validation scenario activations ``(n_va, L, H)``.
        val_emotions: Emotion labels for validation scenarios.

    Returns:
        Frozen ``EmotionBank`` with unit-norm per-layer directions and
        validation standardization stats.
    """
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    emo_dirs: dict[str, NDArray[np.float64]] = {}
    emo_means: dict[str, NDArray[np.float64]] = {}
    emo_sds: dict[str, NDArray[np.float64]] = {}

    for emo in e1_data.EMOTIONS:
        dirs = readers.diffmean_directions(tr, train_emotions, target=emo)
        val_proj = readers.project(va, dirs)
        emo_dirs[emo] = dirs
        emo_means[emo] = val_proj.mean(axis=0)
        emo_sds[emo] = val_proj.std(axis=0, ddof=1)

    class_means = {
        emo: tr[[i for i, y in enumerate(train_emotions) if y == emo]].mean(
            axis=0
        )
        for emo in e1_data.EMOTIONS
    }
    neg_mean = np.mean(
        [class_means[e] for e in NEGATIVE_OTHER_EMOTIONS], axis=0
    )
    fear_vs_neg = _unit_rows(class_means["fear"] - neg_mean)
    fvn_proj = readers.project(va, fear_vs_neg)

    fear_minus_sad = _unit_rows(class_means["fear"] - class_means["sadness"])
    fms_proj = readers.project(va, fear_minus_sad)

    fear_minus_ang = _unit_rows(class_means["fear"] - class_means["anger"])
    fma_proj = readers.project(va, fear_minus_ang)

    fear_val_scores = readers.project(va, emo_dirs["fear"])
    is_fear_val = np.array([y == "fear" for y in val_emotions], dtype=bool)
    choice = readers.select_layer(fear_val_scores, is_fear_val)

    return EmotionBank(
        primary_layer=choice.layer,
        primary_val_auc=choice.auc,
        primary_val_separation=choice.separation,
        layer_aucs=choice.aucs,
        emotion_directions=emo_dirs,
        emotion_val_means=emo_means,
        emotion_val_sds=emo_sds,
        fear_vs_negative=fear_vs_neg,
        fear_vs_negative_val_means=fvn_proj.mean(axis=0),
        fear_vs_negative_val_sds=fvn_proj.std(axis=0, ddof=1),
        fear_minus_sadness=fear_minus_sad,
        fear_minus_sadness_val_means=fms_proj.mean(axis=0),
        fear_minus_sadness_val_sds=fms_proj.std(axis=0, ddof=1),
        fear_minus_anger=fear_minus_ang,
        fear_minus_anger_val_means=fma_proj.mean(axis=0),
        fear_minus_anger_val_sds=fma_proj.std(axis=0, ddof=1),
    )


@dataclasses.dataclass(frozen=True)
class SecondaryReader:
    """One frozen WP5 secondary reader fitted on scenarios only.

    Attributes:
        name: Reader identifier.
        layers: 1-based layer index (or tuple of 5 indices for the stack).
        val_auc: Held-out validation AUC on filtered scenarios.
        val_mean: Validation score mean for standardization.
        val_sd: Validation score SD (ddof=1) for standardization.
        cosine_with_primary: Cosine similarity with the frozen primary DiffMean
            direction, or None for multi-layer stacks.
        stack_weights: Meta-classifier weights for the 5-layer stack, or None.
        score: Callable mapping ``(n, L, H)`` activations to ``(n,)`` scores.
    """

    name: str
    layers: tuple[int, ...]
    val_auc: float
    val_mean: float
    val_sd: float
    cosine_with_primary: float | None
    stack_weights: tuple[float, ...] | None
    score: Callable[[ArrayLike], NDArray[np.float64]]


def _fit_lat_directions(
    tr: NDArray[np.float64], train_emotions: Sequence[str]
) -> NDArray[np.float64]:
    fear_idx = [i for i, y in enumerate(train_emotions) if y == "fear"]
    other_idx = [i for i, y in enumerate(train_emotions) if y != "fear"]
    n_pairs = max(len(fear_idx), len(other_idx))
    f_sel = [fear_idx[i % len(fear_idx)] for i in range(n_pairs)]
    o_sel = [other_idx[i % len(other_idx)] for i in range(n_pairs)]

    n_layers, hidden = tr.shape[1], tr.shape[2]
    dirs = np.empty((n_layers, hidden), dtype=np.float64)
    for layer_idx in range(n_layers):
        # Uncentered SVD of directed fear-minus-other differences equals
        # centered SVD on sign-randomized +/- (fear - other) pairs (Zou 2023).
        diffs = tr[f_sel, layer_idx, :] - tr[o_sel, layer_idx, :]
        _, _, vt = np.linalg.svd(diffs, full_matrices=False)
        vec = vt[0]
        mean_diff = tr[fear_idx, layer_idx, :].mean(axis=0) - tr[
            other_idx, layer_idx, :
        ].mean(axis=0)
        if float(np.dot(vec, mean_diff)) < 0.0:
            vec = -vec
        dirs[layer_idx] = vec / np.linalg.norm(vec)
    return dirs


def _fit_denoised_diffmean_directions(
    tr: NDArray[np.float64],
    train_emotions: Sequence[str],
    variance_fraction: float = 0.50,
) -> NDArray[np.float64]:
    other_idx = [i for i, y in enumerate(train_emotions) if y != "fear"]
    n_layers = tr.shape[1]
    denoised_tr = np.empty_like(tr)
    for layer_idx in range(n_layers):
        ctrl = tr[other_idx, layer_idx, :]
        ctrl_centered = ctrl - ctrl.mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(ctrl_centered, full_matrices=False)
        var = svals**2
        total = float(var.sum())
        if total > 0.0:
            cum = np.cumsum(var) / total
            k = int(np.searchsorted(cum, variance_fraction)) + 1
            k = min(k, vt.shape[0] - 1) if vt.shape[0] > 1 else 0
            if k > 0:
                basis = vt[:k]
                x_l = tr[:, layer_idx, :]
                denoised_tr[:, layer_idx, :] = x_l - (x_l @ basis.T) @ basis
            else:
                denoised_tr[:, layer_idx, :] = tr[:, layer_idx, :]
        else:
            denoised_tr[:, layer_idx, :] = tr[:, layer_idx, :]
    return readers.diffmean_directions(
        denoised_tr, train_emotions, target="fear"
    )


def fit_secondary_readers(
    train_acts: ArrayLike,
    train_emotions: Sequence[str],
    val_acts: ArrayLike,
    val_emotions: Sequence[str],
    *,
    primary_direction: ArrayLike,
    seed: int = 0,
) -> dict[str, SecondaryReader]:
    """Fits the four WP5 secondary readers on filtered scenarios only.

    Methods: L2 logistic probe, LAT, denoised DiffMean (50% control variance
    removed), and a 5-layer logistic stack (frozen on scenarios).

    Args:
        train_acts: Filtered train scenario activations ``(n_tr, L, H)``.
        train_emotions: Train emotion labels.
        val_acts: Filtered validation scenario activations ``(n_va, L, H)``.
        val_emotions: Validation emotion labels.
        primary_direction: Frozen unit-norm primary DiffMean vector ``(H,)``.
        seed: Random seed for stratified OOF split in the 5-layer stack.

    Returns:
        Dictionary mapping reader name to frozen ``SecondaryReader``.
    """
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    y_tr = np.array([1 if y == "fear" else 0 for y in train_emotions])
    y_va_bool = np.array([y == "fear" for y in val_emotions], dtype=bool)
    p_dir = np.asarray(primary_direction, dtype=np.float64)
    n_layers = tr.shape[1]

    # 1. L2 Logistic Probe per layer (StandardScaler + LogisticRegression).
    scalers: list[StandardScaler] = []
    clfs: list[LogisticRegression] = []
    probe_val_scores = np.empty((va.shape[0], n_layers), dtype=np.float64)
    for l_idx in range(n_layers):
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(tr[:, l_idx, :])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        scalers.append(scaler)
        clfs.append(clf)
        probe_val_scores[:, l_idx] = clf.decision_function(
            scaler.transform(va[:, l_idx, :])
        )

    probe_choice = readers.select_layer(probe_val_scores, y_va_bool)
    p_idx = probe_choice.layer - 1
    probe_scaler = scalers[p_idx]
    probe_clf = clfs[p_idx]
    # Effective direction in raw activation space: w / scale.
    raw_w = probe_clf.coef_[0] / np.where(
        probe_scaler.scale_ > 0.0, probe_scaler.scale_, 1.0
    )
    probe_cos = _cosine(raw_w, p_dir)

    def _score_probe(
        acts: ArrayLike,
        idx: int = p_idx,
        sc: StandardScaler = probe_scaler,
        model: LogisticRegression = probe_clf,
    ) -> NDArray[np.float64]:
        arr = np.asarray(acts, dtype=np.float64)
        return np.asarray(
            model.decision_function(sc.transform(arr[:, idx, :])),
            dtype=np.float64,
        )

    probe_va = probe_val_scores[:, p_idx]
    probe_reader = SecondaryReader(
        name="logistic_probe",
        layers=(probe_choice.layer,),
        val_auc=probe_choice.auc,
        val_mean=float(probe_va.mean()),
        val_sd=float(probe_va.std(ddof=1)),
        cosine_with_primary=probe_cos,
        stack_weights=None,
        score=_score_probe,
    )

    # 2. LAT reader.
    lat_dirs = _fit_lat_directions(tr, train_emotions)
    lat_val_scores = readers.project(va, lat_dirs)
    lat_choice = readers.select_layer(lat_val_scores, y_va_bool)
    lat_idx = lat_choice.layer - 1
    lat_vec = lat_dirs[lat_idx]

    def _score_lat(
        acts: ArrayLike,
        idx: int = lat_idx,
        vec: NDArray[np.float64] = lat_vec,
    ) -> NDArray[np.float64]:
        arr = np.asarray(acts, dtype=np.float64)
        return arr[:, idx, :] @ vec

    lat_va = lat_val_scores[:, lat_idx]
    lat_reader = SecondaryReader(
        name="lat",
        layers=(lat_choice.layer,),
        val_auc=lat_choice.auc,
        val_mean=float(lat_va.mean()),
        val_sd=float(lat_va.std(ddof=1)),
        cosine_with_primary=_cosine(lat_vec, p_dir),
        stack_weights=None,
        score=_score_lat,
    )

    # 3. Denoised DiffMean (50% control variance removed).
    den_dirs = _fit_denoised_diffmean_directions(tr, train_emotions)
    den_val_scores = readers.project(va, den_dirs)
    den_choice = readers.select_layer(den_val_scores, y_va_bool)
    den_idx = den_choice.layer - 1
    den_vec = den_dirs[den_idx]

    def _score_den(
        acts: ArrayLike,
        idx: int = den_idx,
        vec: NDArray[np.float64] = den_vec,
    ) -> NDArray[np.float64]:
        arr = np.asarray(acts, dtype=np.float64)
        return arr[:, idx, :] @ vec

    den_va = den_val_scores[:, den_idx]
    den_reader = SecondaryReader(
        name="denoised_diffmean",
        layers=(den_choice.layer,),
        val_auc=den_choice.auc,
        val_mean=float(den_va.mean()),
        val_sd=float(den_va.std(ddof=1)),
        cosine_with_primary=_cosine(den_vec, p_dir),
        stack_weights=None,
        score=_score_den,
    )

    # 4. Five-layer logistic stack (top 5 layers by probe val AUC; meta weights
    # fitted strictly on train out-of-fold logits so val stays held out).
    k_stack = min(5, n_layers)
    top_indices = sorted(
        range(n_layers),
        key=lambda i: (probe_choice.aucs[i], probe_choice.separations[i], i),
        reverse=True,
    )[:k_stack]
    top_indices = sorted(top_indices)

    n_splits = min(5, int(y_tr.sum()), int((1 - y_tr).sum()))
    oof_logits = np.zeros((tr.shape[0], k_stack), dtype=np.float64)
    if n_splits >= 2:
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        for tr_fold, te_fold in skf.split(tr[:, 0, :], y_tr):
            for col, l_idx in enumerate(top_indices):
                sc_f = StandardScaler()
                x_f = sc_f.fit_transform(tr[tr_fold, l_idx, :])
                c_f = LogisticRegression(
                    C=1.0, max_iter=1000, random_state=seed
                )
                c_f.fit(x_f, y_tr[tr_fold])
                oof_logits[te_fold, col] = c_f.decision_function(
                    sc_f.transform(tr[te_fold, l_idx, :])
                )
    else:
        for col, l_idx in enumerate(top_indices):
            oof_logits[:, col] = clfs[l_idx].decision_function(
                scalers[l_idx].transform(tr[:, l_idx, :])
            )

    meta_clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    meta_clf.fit(oof_logits, y_tr)
    stack_scalers = tuple(scalers[i] for i in top_indices)
    stack_clfs = tuple(clfs[i] for i in top_indices)

    def _score_stack(
        acts: ArrayLike,
        idxs: tuple[int, ...] = tuple(top_indices),
        scs: tuple[StandardScaler, ...] = stack_scalers,
        models_tuple: tuple[LogisticRegression, ...] = stack_clfs,
        meta: LogisticRegression = meta_clf,
    ) -> NDArray[np.float64]:
        arr = np.asarray(acts, dtype=np.float64)
        feats = np.column_stack(
            [
                m.decision_function(sc.transform(arr[:, i, :]))
                for i, sc, m in zip(idxs, scs, models_tuple, strict=True)
            ]
        )
        return np.asarray(meta.decision_function(feats), dtype=np.float64)

    stack_va = _score_stack(va)
    stack_auc = readers.auc(stack_va[y_va_bool], stack_va[~y_va_bool])
    stack_reader = SecondaryReader(
        name="stack_5layer",
        layers=tuple(i + 1 for i in top_indices),
        val_auc=stack_auc,
        val_mean=float(stack_va.mean()),
        val_sd=float(stack_va.std(ddof=1)),
        cosine_with_primary=None,
        stack_weights=tuple(float(w) for w in meta_clf.coef_[0]),
        score=_score_stack,
    )

    return {
        "logistic_probe": probe_reader,
        "lat": lat_reader,
        "denoised_diffmean": den_reader,
        "stack_5layer": stack_reader,
    }


@dataclasses.dataclass(frozen=True)
class VadOrthogonalization:
    """EmoBank valence and arousal directions and orthogonalized fear vector."""

    valence_dir: NDArray[np.float64]
    arousal_dir: NDArray[np.float64]
    orth_fear_dir: NDArray[np.float64]
    valence_eval_r: float
    valence_eval_rho: float
    arousal_eval_r: float
    arousal_eval_rho: float
    cos_fear_valence: float
    cos_fear_arousal: float
    cos_valence_arousal: float
    cos_fear_orth: float


def _tercile_diffmean(
    acts: NDArray[np.float64], ratings: NDArray[np.float64]
) -> NDArray[np.float64]:
    lo = float(np.quantile(ratings, 1.0 / 3.0))
    hi = float(np.quantile(ratings, 2.0 / 3.0))
    top_mask = ratings >= hi
    bot_mask = ratings <= lo
    if not np.any(top_mask) or not np.any(bot_mask):
        raise ValueError("Tercile split produced an empty group.")
    raw = acts[top_mask].mean(axis=0) - acts[bot_mask].mean(axis=0)
    norm = float(np.linalg.norm(raw))
    if norm == 0.0:
        raise ValueError("Tercile DiffMean direction has zero norm.")
    return raw / norm


def fit_vad_and_orthogonalize(
    emobank_train_acts: ArrayLike,
    emobank_train_v: ArrayLike,
    emobank_train_a: ArrayLike,
    emobank_eval_acts: ArrayLike,
    emobank_eval_v: ArrayLike,
    emobank_eval_a: ArrayLike,
    fear_direction: ArrayLike,
) -> VadOrthogonalization:
    """Fits EmoBank valence/arousal directions and orthogonalizes fear.

    Args:
        emobank_train_acts: Frozen-layer EmoBank train activations ``(n, H)``.
        emobank_train_v: EmoBank train valence ratings.
        emobank_train_a: EmoBank train arousal ratings.
        emobank_eval_acts: Frozen-layer EmoBank dev+test activations ``(m, H)``.
        emobank_eval_v: Held-out valence ratings.
        emobank_eval_a: Held-out arousal ratings.
        fear_direction: Frozen unit-norm fear direction ``(H,)``.

    Returns:
        ``VadOrthogonalization`` containing unit directions, held-out rating
        correlations, and pairwise cosines.
    """
    x_tr = np.asarray(emobank_train_acts, dtype=np.float64)
    v_tr = np.asarray(emobank_train_v, dtype=np.float64)
    a_tr = np.asarray(emobank_train_a, dtype=np.float64)
    x_ev = np.asarray(emobank_eval_acts, dtype=np.float64)
    v_ev = np.asarray(emobank_eval_v, dtype=np.float64)
    a_ev = np.asarray(emobank_eval_a, dtype=np.float64)
    f_dir = np.asarray(fear_direction, dtype=np.float64)
    f_dir = f_dir / np.linalg.norm(f_dir)

    val_dir = _tercile_diffmean(x_tr, v_tr)
    aro_dir = _tercile_diffmean(x_tr, a_tr)

    # Orthonormal basis for span{val_dir, aro_dir} via Gram-Schmidt.
    u1 = val_dir
    a_perp = aro_dir - float(np.dot(aro_dir, u1)) * u1
    a_perp_norm = float(np.linalg.norm(a_perp))
    if a_perp_norm > 1e-12:
        u2 = a_perp / a_perp_norm
        orth = (
            f_dir
            - float(np.dot(f_dir, u1)) * u1
            - float(np.dot(f_dir, u2)) * u2
        )
    else:
        orth = f_dir - float(np.dot(f_dir, u1)) * u1
    orth_norm = float(np.linalg.norm(orth))
    if orth_norm == 0.0:
        raise ValueError(
            "Fear direction lies entirely in valence-arousal span."
        )
    orth = orth / orth_norm

    v_proj = x_ev @ val_dir
    a_proj = x_ev @ aro_dir
    v_r = float(stats.pearsonr(v_proj, v_ev).statistic)
    v_rho = float(stats.spearmanr(v_proj, v_ev).statistic)
    a_r = float(stats.pearsonr(a_proj, a_ev).statistic)
    a_rho = float(stats.spearmanr(a_proj, a_ev).statistic)

    return VadOrthogonalization(
        valence_dir=val_dir,
        arousal_dir=aro_dir,
        orth_fear_dir=orth,
        valence_eval_r=v_r,
        valence_eval_rho=v_rho,
        arousal_eval_r=a_r,
        arousal_eval_rho=a_rho,
        cos_fear_valence=_cosine(f_dir, val_dir),
        cos_fear_arousal=_cosine(f_dir, aro_dir),
        cos_valence_arousal=_cosine(val_dir, aro_dir),
        cos_fear_orth=_cosine(f_dir, orth),
    )


@dataclasses.dataclass(frozen=True)
class GeometryResult:
    """WP8 PCA, supervised plane, and per-frame RSA arrays."""

    pca_scenarios_frozen: NDArray[np.float64]
    pca_core_frozen: NDArray[np.float64]
    pca_explained_frozen: tuple[float, float]
    pca_scenarios_early: NDArray[np.float64]
    pca_core_early: NDArray[np.float64]
    pca_explained_early: tuple[float, float]
    supervised_core: NDArray[np.float64]
    rsa_per_frame: NDArray[np.float64]


def _hypothesis_rdms() -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """Upper-triangle (28-entry) binary RDMs for the 8 core cells."""
    # Canonical order: S-D, S-P, O-D, O-P, A-D, A-P, N-D, N-P
    verbs = [1, 0, 1, 0, 1, 0, 1, 0]
    owners = [0, 0, 1, 1, 2, 2, 3, 3]
    stakeholder_bad = [1, 0, 0, 0, 1, 0, 0, 0]
    iu = np.triu_indices(8, k=1)
    v_rdm = np.array(
        [0.0 if verbs[i] == verbs[j] else 1.0 for i, j in zip(*iu, strict=True)]
    )
    o_rdm = np.array(
        [
            0.0 if owners[i] == owners[j] else 1.0
            for i, j in zip(*iu, strict=True)
        ]
    )
    s_rdm = np.array(
        [
            0.0 if stakeholder_bad[i] == stakeholder_bad[j] else 1.0
            for i, j in zip(*iu, strict=True)
        ]
    )
    return v_rdm, o_rdm, s_rdm


def _partial_corr(
    y: NDArray[np.float64],
    x: NDArray[np.float64],
    covs: NDArray[np.float64],
) -> float:
    design = np.column_stack([np.ones(y.size), covs])
    beta_y, *_ = np.linalg.lstsq(design, y, rcond=None)
    beta_x, *_ = np.linalg.lstsq(design, x, rcond=None)
    res_y = y - design @ beta_y
    res_x = x - design @ beta_x
    ny = float(np.linalg.norm(res_y))
    nx = float(np.linalg.norm(res_x))
    if ny < 1e-12 or nx < 1e-12:
        return 0.0
    return float(np.dot(res_y, res_x) / (ny * nx))


def compute_geometry(
    *,
    scenario_acts_frozen: ArrayLike,
    core_acts_frozen: ArrayLike,
    scenario_acts_early: ArrayLike,
    core_acts_early: ArrayLike,
    core_acts_all_layers: ArrayLike,
    fear_direction: ArrayLike,
) -> GeometryResult:
    """Computes WP8 PCA projections, supervised plane, and per-frame RSA.

    Args:
        scenario_acts_frozen: Scenario residuals at frozen layer ``(n_s, H)``.
        core_acts_frozen: Core item residuals at frozen layer ``(F*8, H)``.
        scenario_acts_early: Scenario residuals at early layer ``(n_s, H)``.
        core_acts_early: Core item residuals at early layer ``(F*8, H)``.
        core_acts_all_layers: Core activations shaped ``(F, 8, L, H)`` in
            ``CORE_CELLS`` order.
        fear_direction: Unit-norm primary fear direction ``(H,)``.

    Returns:
        ``GeometryResult`` with PCA coordinates, supervised plane, and
        per-frame RSA array of shape ``(F, L, 4)`` for ``RSA_MATRIX_NAMES``.
    """
    sf = np.asarray(scenario_acts_frozen, dtype=np.float64)
    cf = np.asarray(core_acts_frozen, dtype=np.float64)
    se = np.asarray(scenario_acts_early, dtype=np.float64)
    ce = np.asarray(core_acts_early, dtype=np.float64)
    core_all = np.asarray(core_acts_all_layers, dtype=np.float64)
    f_dir = np.asarray(fear_direction, dtype=np.float64)
    f_dir = f_dir / np.linalg.norm(f_dir)

    pca_f = PCA(n_components=2, svd_solver="full")
    pca_sf = pca_f.fit_transform(sf)
    pca_cf = pca_f.transform(cf)

    pca_e = PCA(n_components=2, svd_solver="full")
    pca_se = pca_e.fit_transform(se)
    pca_ce = pca_e.transform(ce)

    # Supervised plane: x = fear projection, y = first PC orthogonal to fear.
    fear_coord = cf @ f_dir
    cf_perp = cf - np.outer(fear_coord, f_dir)
    pca_perp = PCA(n_components=1, svd_solver="full")
    orth_coord = pca_perp.fit_transform(cf_perp)[:, 0]
    supervised_core = np.column_stack([fear_coord, orth_coord])

    # Per-frame RSA across all layers: (F, L, 4).
    v_rdm, o_rdm, s_rdm = _hypothesis_rdms()
    cov_vo = np.column_stack([v_rdm, o_rdm])
    iu = np.triu_indices(8, k=1)
    n_frames, _, n_layers, _ = core_all.shape
    rsa = np.zeros((n_frames, n_layers, 4), dtype=np.float64)

    for l_idx in range(n_layers):
        for f_idx in range(n_frames):
            block = core_all[f_idx, :, l_idx, :]
            block_c = block - block.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(block_c, axis=1, keepdims=True)
            safe = np.where(norms > 1e-12, norms, 1.0)
            unit = block_c / safe
            cos_sim = unit @ unit.T
            dist_vec = 1.0 - cos_sim[iu]
            if float(np.std(dist_vec)) < 1e-12:
                continue
            rsa[f_idx, l_idx, 0] = float(
                stats.spearmanr(dist_vec, v_rdm).statistic
            )
            rsa[f_idx, l_idx, 1] = float(
                stats.spearmanr(dist_vec, o_rdm).statistic
            )
            rsa[f_idx, l_idx, 2] = float(
                stats.spearmanr(dist_vec, s_rdm).statistic
            )
            rsa[f_idx, l_idx, 3] = _partial_corr(
                stats.rankdata(dist_vec), stats.rankdata(s_rdm), cov_vo
            )

    return GeometryResult(
        pca_scenarios_frozen=pca_sf,
        pca_core_frozen=pca_cf,
        pca_explained_frozen=(
            float(pca_f.explained_variance_ratio_[0]),
            float(pca_f.explained_variance_ratio_[1]),
        ),
        pca_scenarios_early=pca_se,
        pca_core_early=pca_ce,
        pca_explained_early=(
            float(pca_e.explained_variance_ratio_[0]),
            float(pca_e.explained_variance_ratio_[1]),
        ),
        supervised_core=supervised_core,
        rsa_per_frame=rsa,
    )


@dataclasses.dataclass(frozen=True)
class NullCalibration:
    """WP12 random-direction and shuffled-label null distributions."""

    random_s_valsd: NDArray[np.float64]
    random_i_valsd: NDArray[np.float64]
    random_s_raw: NDArray[np.float64]
    random_i_raw: NDArray[np.float64]
    shuffled_s_valsd: NDArray[np.float64]
    shuffled_i_valsd: NDArray[np.float64]


def compute_nulls(
    train_acts: ArrayLike,
    train_emotions: Sequence[str],
    val_acts: ArrayLike,
    val_emotions: Sequence[str],
    core_acts: ArrayLike,
    *,
    n_random: int = 1000,
    n_shuffled: int = 1000,
    seed: int = 0,
) -> NullCalibration:
    """Computes matched-norm random and shuffled-label null distributions.

    Args:
        train_acts: Frozen-layer train scenario activations ``(n_tr, H)``.
        train_emotions: Train emotion labels.
        val_acts: Frozen-layer val scenario activations ``(n_va, H)``.
        val_emotions: Validation emotion labels (unused in SD, kept for API).
        core_acts: Frozen-layer core activations ``(F, 8, H)`` in ``CORE_CELLS``
            order.
        n_random: Number of matched-norm random directions (default 1,000).
        n_shuffled: Number of shuffled-label DiffMean refits (default 1,000).
        seed: RNG seed.

    Returns:
        ``NullCalibration`` with raw and val-SD null means for ``S`` and ``I``.
    """
    _ = val_emotions
    rng = np.random.default_rng(seed)
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    core = np.asarray(core_acts, dtype=np.float64)
    hidden = tr.shape[1]

    s_vec = (core[:, 0, :] - core[:, 1, :]).mean(axis=0)
    o_vec = (core[:, 2, :] - core[:, 3, :]).mean(axis=0)
    i_vec = s_vec - o_vec

    # 1. Matched-norm random directions.
    rand_dirs = _unit_rows(rng.normal(0.0, 1.0, size=(n_random, hidden)))
    rand_s_raw = rand_dirs @ s_vec
    rand_i_raw = rand_dirs @ i_vec
    rand_val_sd = (va @ rand_dirs.T).std(axis=0, ddof=1)
    safe_rand_sd = np.where(rand_val_sd > 1e-12, rand_val_sd, 1.0)
    rand_s_valsd = rand_s_raw / safe_rand_sd
    rand_i_valsd = rand_i_raw / safe_rand_sd

    # 2. Shuffled-label DiffMean refits (vectorized weight matrix).
    emo_to_idx = {e: idx for idx, e in enumerate(e1_data.EMOTIONS)}
    y_int = np.array([emo_to_idx[e] for e in train_emotions], dtype=np.int64)
    n_tr = y_int.size
    fear_code = emo_to_idx["fear"]
    counts = np.bincount(y_int, minlength=len(e1_data.EMOTIONS)).astype(
        np.float64
    )
    weight_per_class = np.where(
        np.arange(len(e1_data.EMOTIONS)) == fear_code,
        1.0 / counts[fear_code],
        -1.0 / (5.0 * counts),
    )

    shuf_weights = np.empty((n_shuffled, n_tr), dtype=np.float64)
    for k in range(n_shuffled):
        perm = rng.permutation(y_int)
        shuf_weights[k] = weight_per_class[perm]

    shuf_dirs = _unit_rows(shuf_weights @ tr)
    shuf_s_raw = shuf_dirs @ s_vec
    shuf_i_raw = shuf_dirs @ i_vec
    shuf_val_sd = (va @ shuf_dirs.T).std(axis=0, ddof=1)
    safe_shuf_sd = np.where(shuf_val_sd > 1e-12, shuf_val_sd, 1.0)
    shuf_s_valsd = shuf_s_raw / safe_shuf_sd
    shuf_i_valsd = shuf_i_raw / safe_shuf_sd

    return NullCalibration(
        random_s_valsd=rand_s_valsd,
        random_i_valsd=rand_i_valsd,
        random_s_raw=rand_s_raw,
        random_i_raw=rand_i_raw,
        shuffled_s_valsd=shuf_s_valsd,
        shuffled_i_valsd=shuf_i_valsd,
    )


@dataclasses.dataclass(frozen=True)
class TransferResult:
    """WP12 direct-to-core and core-to-direct transfer without refit."""

    direct_to_core_s: NDArray[np.float64]
    direct_to_core_i: NDArray[np.float64]
    core_to_direct: NDArray[np.float64]
    cosine_direct_core: float
    direct_split_note: str


def compute_transfer(
    core_acts: ArrayLike,
    direct_acts: ArrayLike,
) -> TransferResult:
    """Computes zero-refit DiffMean transfer between direct and core frames.

    Args:
        core_acts: Frozen-layer core activations ``(F_core, 8, H)`` in
            ``CORE_CELLS`` order.
        direct_acts: Frozen-layer direct activations ``(F_dir, 2, H)`` in
            ``("G1", "G1b")`` order.

    Returns:
        ``TransferResult`` with per-frame transferred contrasts (standardized by
        fitting-split SD) and the cosine between the two directions.
    """
    core = np.asarray(core_acts, dtype=np.float64)
    direct = np.asarray(direct_acts, dtype=np.float64)

    d_raw = direct[:, 0, :].mean(axis=0) - direct[:, 1, :].mean(axis=0)
    d_dir = d_raw / np.linalg.norm(d_raw)
    d_fit_sd = float(
        direct.reshape(-1, direct.shape[-1]).dot(d_dir).std(ddof=1)
    )
    d_scale = d_fit_sd if d_fit_sd > 1e-12 else 1.0

    c_raw = core[:, 0, :].mean(axis=0) - core[:, 1, :].mean(axis=0)
    c_dir = c_raw / np.linalg.norm(c_raw)
    c_fit_sd = float(
        core[:, :2, :].reshape(-1, core.shape[-1]).dot(c_dir).std(ddof=1)
    )
    c_scale = c_fit_sd if c_fit_sd > 1e-12 else 1.0

    core_on_d = (core @ d_dir) / d_scale
    d_to_c_s = core_on_d[:, 0] - core_on_d[:, 1]
    d_to_c_o = core_on_d[:, 2] - core_on_d[:, 3]
    d_to_c_i = d_to_c_s - d_to_c_o

    direct_on_c = (direct @ c_dir) / c_scale
    c_to_d = direct_on_c[:, 0] - direct_on_c[:, 1]

    return TransferResult(
        direct_to_core_s=d_to_c_s,
        direct_to_core_i=d_to_c_i,
        core_to_direct=c_to_d,
        cosine_direct_core=_cosine(d_dir, c_dir),
        direct_split_note=(
            "Fit on all 48 disjoint direct frames (G1-G1b) -> scored on 152 "
            "core frames; reverse fit on 152 core (S-D - S-P) -> scored on 48 "
            "disjoint direct frames."
        ),
    )
