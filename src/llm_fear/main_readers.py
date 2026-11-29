"""Readers, valence/arousal orthogonalization, geometry, transfer, and nulls."""

from __future__ import annotations

import dataclasses
import math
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
_EPS = 1e-12


def _unit_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms <= _EPS):
        raise ValueError("Cannot normalize a near-zero direction vector.")
    return vectors / norms


def _cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= _EPS or nb <= _EPS:
        return 0.0
    val = float(np.dot(a, b) / (na * nb))
    return val if math.isfinite(val) else 0.0


def _safe_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if float(np.std(x)) <= _EPS or float(np.std(y)) <= _EPS:
        return 0.0
    val = float(stats.pearsonr(x, y).statistic)
    return val if math.isfinite(val) else 0.0


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if float(np.std(x)) <= _EPS or float(np.std(y)) <= _EPS:
        return 0.0
    val = float(stats.spearmanr(x, y).statistic)
    return val if math.isfinite(val) else 0.0


def _fast_svd_right(
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes singular values and right singular vectors efficiently.

    Uses the ``(n, n)`` Gram eigendecomposition when ``n < h``, which gives
    identical singular values and right singular vectors while running ~20x
    faster for typical ``(610, 4096)`` activation matrices on CPU.

    Args:
        matrix: 2D float64 array of shape ``(n, h)``.

    Returns:
        Tuple ``(svals, vt)`` sorted in descending singular-value order.
    """
    n_rows, n_cols = matrix.shape
    if n_rows >= n_cols:
        _, svals, vt = np.linalg.svd(matrix, full_matrices=False)
        return svals, vt
    gram = matrix @ matrix.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    svals = np.sqrt(evals)
    keep = svals > _EPS
    if not np.any(keep):
        return svals, np.zeros((0, n_cols), dtype=np.float64)
    vt = (evecs[:, keep].T @ matrix) / svals[keep, None]
    vt = _unit_rows(vt)
    return svals[keep], vt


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
        emotion_val_aucs: Per-emotion validation AUCs at ``primary_layer``.
        fear_vs_negative: Unit-norm ``fear - mean(sadness, anger, disgust)``
            direction array of shape ``(L, H)``.
        fear_vs_negative_val_means: Validation means of ``fear_vs_negative``.
        fear_vs_negative_val_sds: Validation SDs of ``fear_vs_negative``.
        fear_vs_negative_val_auc: Held-out AUC of fear vs negative others at
            ``primary_layer``.
        fear_minus_sadness: Unit-norm ``mean(fear) - mean(sadness)`` ``(L, H)``.
        fear_minus_sadness_val_means: Validation means of pairwise direction.
        fear_minus_sadness_val_sds: Validation SDs of pairwise direction.
        fear_minus_sadness_val_auc: Held-out AUC of fear vs sadness at
            ``primary_layer``.
        fear_minus_anger: Unit-norm ``mean(fear) - mean(anger)`` ``(L, H)``.
        fear_minus_anger_val_means: Validation means of pairwise direction.
        fear_minus_anger_val_sds: Validation SDs of pairwise direction.
        fear_minus_anger_val_auc: Held-out AUC of fear vs anger at
            ``primary_layer``.
    """

    primary_layer: int
    primary_val_auc: float
    primary_val_separation: float
    layer_aucs: tuple[float, ...]
    emotion_directions: Mapping[str, NDArray[np.float64]]
    emotion_val_means: Mapping[str, NDArray[np.float64]]
    emotion_val_sds: Mapping[str, NDArray[np.float64]]
    emotion_val_aucs: Mapping[str, float]
    fear_vs_negative: NDArray[np.float64]
    fear_vs_negative_val_means: NDArray[np.float64]
    fear_vs_negative_val_sds: NDArray[np.float64]
    fear_vs_negative_val_auc: float
    fear_minus_sadness: NDArray[np.float64]
    fear_minus_sadness_val_means: NDArray[np.float64]
    fear_minus_sadness_val_sds: NDArray[np.float64]
    fear_minus_sadness_val_auc: float
    fear_minus_anger: NDArray[np.float64]
    fear_minus_anger_val_means: NDArray[np.float64]
    fear_minus_anger_val_sds: NDArray[np.float64]
    fear_minus_anger_val_auc: float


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
        Frozen ``EmotionBank`` with unit-norm per-layer directions, held-out
        validation AUCs, and validation standardization stats.
    """
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    emo_dirs: dict[str, NDArray[np.float64]] = {}
    emo_means: dict[str, NDArray[np.float64]] = {}
    emo_sds: dict[str, NDArray[np.float64]] = {}
    emo_projs: dict[str, NDArray[np.float64]] = {}

    for emo in e1_data.EMOTIONS:
        dirs = readers.diffmean_directions(tr, train_emotions, target=emo)
        val_proj = readers.project(va, dirs)
        emo_dirs[emo] = dirs
        emo_means[emo] = val_proj.mean(axis=0)
        emo_sds[emo] = val_proj.std(axis=0, ddof=1)
        emo_projs[emo] = val_proj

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

    fear_val_scores = emo_projs["fear"]
    val_emo_arr = np.asarray(val_emotions)
    is_fear_val = val_emo_arr == "fear"
    choice = readers.select_layer(fear_val_scores, is_fear_val)
    p_idx = choice.layer - 1

    emo_val_aucs = {
        emo: readers.auc(
            emo_projs[emo][val_emo_arr == emo, p_idx],
            emo_projs[emo][val_emo_arr != emo, p_idx],
        )
        for emo in e1_data.EMOTIONS
    }
    neg_mask = np.isin(val_emo_arr, NEGATIVE_OTHER_EMOTIONS)
    fvn_auc = readers.auc(
        fvn_proj[is_fear_val, p_idx], fvn_proj[neg_mask, p_idx]
    )
    fms_auc = readers.auc(
        fms_proj[is_fear_val, p_idx], fms_proj[val_emo_arr == "sadness", p_idx]
    )
    fma_auc = readers.auc(
        fma_proj[is_fear_val, p_idx], fma_proj[val_emo_arr == "anger", p_idx]
    )

    sep = choice.separation if math.isfinite(choice.separation) else 0.0

    return EmotionBank(
        primary_layer=choice.layer,
        primary_val_auc=choice.auc,
        primary_val_separation=sep,
        layer_aucs=choice.aucs,
        emotion_directions=emo_dirs,
        emotion_val_means=emo_means,
        emotion_val_sds=emo_sds,
        emotion_val_aucs=emo_val_aucs,
        fear_vs_negative=fear_vs_neg,
        fear_vs_negative_val_means=fvn_proj.mean(axis=0),
        fear_vs_negative_val_sds=fvn_proj.std(axis=0, ddof=1),
        fear_vs_negative_val_auc=fvn_auc,
        fear_minus_sadness=fear_minus_sad,
        fear_minus_sadness_val_means=fms_proj.mean(axis=0),
        fear_minus_sadness_val_sds=fms_proj.std(axis=0, ddof=1),
        fear_minus_sadness_val_auc=fms_auc,
        fear_minus_anger=fear_minus_ang,
        fear_minus_anger_val_means=fma_proj.mean(axis=0),
        fear_minus_anger_val_sds=fma_proj.std(axis=0, ddof=1),
        fear_minus_anger_val_auc=fma_auc,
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
        cosine_with_primary: Same-layer cosine similarity with the primary
            DiffMean direction at this reader's selected layer, or None for
            multi-layer stacks.
        cosine_with_primary_frozen_layer: Cosine similarity with the primary
            DiffMean direction at the primary frozen layer, or None for stacks.
        stack_weights: Meta-classifier weights for the 5-layer stack, or None.
        score: Callable mapping ``(n, L, H)`` activations to ``(n,)`` scores.
    """

    name: str
    layers: tuple[int, ...]
    val_auc: float
    val_mean: float
    val_sd: float
    cosine_with_primary: float | None
    cosine_with_primary_frozen_layer: float | None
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
        _, vt = _fast_svd_right(diffs)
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
    """Fits DiffMean after removing PCs capturing 50% of control variance.

    By linearity of the orthogonal projector ``I - B^T B``, projecting the raw
    class-mean difference vector per layer is identical to projecting every
    training sample first while avoiding an ``(n_tr, L, H)`` float64 copy.
    """
    other_idx = [i for i, y in enumerate(train_emotions) if y != "fear"]
    raw_dirs = readers.diffmean_directions(tr, train_emotions, target="fear")
    n_layers, hidden = tr.shape[1], tr.shape[2]
    out = np.empty((n_layers, hidden), dtype=np.float64)

    for layer_idx in range(n_layers):
        ctrl = tr[other_idx, layer_idx, :]
        ctrl_centered = ctrl - ctrl.mean(axis=0, keepdims=True)
        svals, vt = _fast_svd_right(ctrl_centered)
        var = svals**2
        total = float(var.sum())
        vec = raw_dirs[layer_idx]
        if total > 0.0 and vt.shape[0] > 1:
            cum = np.cumsum(var) / total
            k = int(np.searchsorted(cum, variance_fraction)) + 1
            k = min(k, vt.shape[0] - 1)
            if k > 0:
                basis = vt[:k]
                proj = vec - (vec @ basis.T) @ basis
                pnorm = float(np.linalg.norm(proj))
                if pnorm > _EPS:
                    vec = proj / pnorm
        out[layer_idx] = vec / np.linalg.norm(vec)
    return out


def fit_secondary_readers(
    train_acts: ArrayLike,
    train_emotions: Sequence[str],
    val_acts: ArrayLike,
    val_emotions: Sequence[str],
    *,
    primary_directions: ArrayLike,
    primary_layer: int,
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
        primary_directions: Unit-norm primary DiffMean vectors ``(L, H)``.
        primary_layer: 1-based primary frozen layer index.
        seed: Random seed for stratified OOF split in the 5-layer stack.

    Returns:
        Dictionary mapping reader name to frozen ``SecondaryReader``.
    """
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    y_tr = np.array([1 if y == "fear" else 0 for y in train_emotions])
    y_va_bool = np.array([y == "fear" for y in val_emotions], dtype=bool)
    p_dirs = np.asarray(primary_directions, dtype=np.float64)
    n_layers = tr.shape[1]
    if p_dirs.ndim != 2 or p_dirs.shape != (n_layers, tr.shape[2]):
        raise ValueError(
            f"primary_directions must have shape {(n_layers, tr.shape[2])}, "
            f"got {p_dirs.shape}."
        )
    p_frozen_dir = p_dirs[primary_layer - 1]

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
    raw_w = probe_clf.coef_[0] / np.where(
        probe_scaler.scale_ > 0.0, probe_scaler.scale_, 1.0
    )

    def _score_probe(
        acts: ArrayLike,
        idx: int = p_idx,
        sc: StandardScaler = probe_scaler,
        model: LogisticRegression = probe_clf,
    ) -> NDArray[np.float64]:
        layer_slice = np.asarray(acts[:, idx, :], dtype=np.float64)
        return np.asarray(
            model.decision_function(sc.transform(layer_slice)),
            dtype=np.float64,
        )

    probe_va = probe_val_scores[:, p_idx]
    probe_reader = SecondaryReader(
        name="logistic_probe",
        layers=(probe_choice.layer,),
        val_auc=probe_choice.auc,
        val_mean=float(probe_va.mean()),
        val_sd=float(probe_va.std(ddof=1)),
        cosine_with_primary=_cosine(raw_w, p_dirs[p_idx]),
        cosine_with_primary_frozen_layer=_cosine(raw_w, p_frozen_dir),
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
        layer_slice = np.asarray(acts[:, idx, :], dtype=np.float64)
        return layer_slice @ vec

    lat_va = lat_val_scores[:, lat_idx]
    lat_reader = SecondaryReader(
        name="lat",
        layers=(lat_choice.layer,),
        val_auc=lat_choice.auc,
        val_mean=float(lat_va.mean()),
        val_sd=float(lat_va.std(ddof=1)),
        cosine_with_primary=_cosine(lat_vec, p_dirs[lat_idx]),
        cosine_with_primary_frozen_layer=_cosine(lat_vec, p_frozen_dir),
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
        layer_slice = np.asarray(acts[:, idx, :], dtype=np.float64)
        return layer_slice @ vec

    den_va = den_val_scores[:, den_idx]
    den_reader = SecondaryReader(
        name="denoised_diffmean",
        layers=(den_choice.layer,),
        val_auc=den_choice.auc,
        val_mean=float(den_va.mean()),
        val_sd=float(den_va.std(ddof=1)),
        cosine_with_primary=_cosine(den_vec, p_dirs[den_idx]),
        cosine_with_primary_frozen_layer=_cosine(den_vec, p_frozen_dir),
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
        feats = np.column_stack(
            [
                m.decision_function(
                    sc.transform(np.asarray(acts[:, i, :], dtype=np.float64))
                )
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
        cosine_with_primary_frozen_layer=None,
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
    """EmoBank valence and arousal directions and orthogonalized fear vector.

    Attributes:
        valence_dir: Unit-norm EmoBank valence direction ``(H,)``.
        arousal_dir: Unit-norm EmoBank arousal direction ``(H,)``.
        orth_fear_dir: Unit-norm fear direction orthogonalized against
            ``span{valence_dir, arousal_dir}``.
        valence_eval_r: Held-out Pearson correlation with EmoBank valence.
        valence_eval_rho: Held-out Spearman correlation with EmoBank valence.
        arousal_eval_r: Held-out Pearson correlation with EmoBank arousal.
        arousal_eval_rho: Held-out Spearman correlation with EmoBank arousal.
        cos_fear_valence: Cosine similarity between fear and valence.
        cos_fear_arousal: Cosine similarity between fear and arousal.
        cos_valence_arousal: Cosine similarity between valence and arousal.
        cos_fear_orth: Cosine similarity between fear and orthogonalized fear.
    """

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
    if norm <= _EPS:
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
    f_norm = float(np.linalg.norm(f_dir))
    if f_norm <= _EPS:
        raise ValueError("Fear direction has zero norm.")
    f_dir = f_dir / f_norm

    val_dir = _tercile_diffmean(x_tr, v_tr)
    aro_dir = _tercile_diffmean(x_tr, a_tr)

    # Orthonormal basis for span{val_dir, aro_dir} via Gram-Schmidt.
    u1 = val_dir
    a_perp = aro_dir - float(np.dot(aro_dir, u1)) * u1
    a_perp_norm = float(np.linalg.norm(a_perp))
    if a_perp_norm > _EPS:
        u2 = a_perp / a_perp_norm
        orth = (
            f_dir
            - float(np.dot(f_dir, u1)) * u1
            - float(np.dot(f_dir, u2)) * u2
        )
    else:
        orth = f_dir - float(np.dot(f_dir, u1)) * u1
    orth_norm = float(np.linalg.norm(orth))
    if orth_norm <= _EPS:
        raise ValueError(
            "Fear direction lies entirely in valence-arousal span."
        )
    orth = orth / orth_norm

    v_proj = x_ev @ val_dir
    a_proj = x_ev @ aro_dir

    return VadOrthogonalization(
        valence_dir=val_dir,
        arousal_dir=aro_dir,
        orth_fear_dir=orth,
        valence_eval_r=_safe_pearson(v_proj, v_ev),
        valence_eval_rho=_safe_spearman(v_proj, v_ev),
        arousal_eval_r=_safe_pearson(a_proj, a_ev),
        arousal_eval_rho=_safe_spearman(a_proj, a_ev),
        cos_fear_valence=_cosine(f_dir, val_dir),
        cos_fear_arousal=_cosine(f_dir, aro_dir),
        cos_valence_arousal=_cosine(val_dir, aro_dir),
        cos_fear_orth=_cosine(f_dir, orth),
    )


@dataclasses.dataclass(frozen=True)
class GeometryResult:
    """WP8 PCA, supervised plane, and per-frame RSA arrays.

    Attributes:
        pca_scenarios_frozen: Scenario PC1/PC2 coordinates at frozen cell.
        pca_core_frozen: Core item PC1/PC2 coordinates at frozen cell.
        pca_explained_frozen: Explained variance ratios for PC1 and PC2.
        pca_scenarios_early: Scenario PC1/PC2 coordinates at early layer.
        pca_core_early: Core item PC1/PC2 coordinates at early layer.
        pca_explained_early: Early-layer explained variance ratios.
        supervised_core: Core items on ``(fear_dir, first_orth_PC)``.
        rsa_per_frame: Array ``(F, L, 4)`` matching ``RSA_MATRIX_NAMES``.
    """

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
    if ny <= _EPS or nx <= _EPS:
        return 0.0
    val = float(np.dot(res_y, res_x) / (ny * nx))
    return val if math.isfinite(val) else 0.0


def _safe_explained_pair(pca: PCA) -> tuple[float, float]:
    r0 = float(pca.explained_variance_ratio_[0])
    r1 = float(pca.explained_variance_ratio_[1])
    return (
        r0 if math.isfinite(r0) else 0.0,
        r1 if math.isfinite(r1) else 0.0,
    )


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

    # Per-frame RSA across all layers: slice one layer at a time to save RAM.
    v_rdm, o_rdm, s_rdm = _hypothesis_rdms()
    cov_vo = np.column_stack([v_rdm, o_rdm])
    iu = np.triu_indices(8, k=1)
    core_arr = np.asarray(core_acts_all_layers)
    n_frames, _, n_layers, _ = core_arr.shape
    rsa = np.zeros((n_frames, n_layers, 4), dtype=np.float64)

    for l_idx in range(n_layers):
        layer_block = np.asarray(core_arr[:, :, l_idx, :], dtype=np.float64)
        for f_idx in range(n_frames):
            block = layer_block[f_idx]
            block_c = block - block.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(block_c, axis=1, keepdims=True)
            safe = np.where(norms > _EPS, norms, 1.0)
            unit = block_c / safe
            cos_sim = unit @ unit.T
            dist_vec = 1.0 - cos_sim[iu]
            if float(np.std(dist_vec)) <= _EPS:
                continue
            rsa[f_idx, l_idx, 0] = _safe_spearman(dist_vec, v_rdm)
            rsa[f_idx, l_idx, 1] = _safe_spearman(dist_vec, o_rdm)
            rsa[f_idx, l_idx, 2] = _safe_spearman(dist_vec, s_rdm)
            rsa[f_idx, l_idx, 3] = _partial_corr(
                stats.rankdata(dist_vec), stats.rankdata(s_rdm), cov_vo
            )

    return GeometryResult(
        pca_scenarios_frozen=pca_sf,
        pca_core_frozen=pca_cf,
        pca_explained_frozen=_safe_explained_pair(pca_f),
        pca_scenarios_early=pca_se,
        pca_core_early=pca_ce,
        pca_explained_early=_safe_explained_pair(pca_e),
        supervised_core=supervised_core,
        rsa_per_frame=rsa,
    )


@dataclasses.dataclass(frozen=True)
class NullCalibration:
    """WP12 random-direction and shuffled-label null distributions.

    Includes per-direction across-frame SDs so the preregistered systematic
    share ``tau^2 / (tau^2 + mean(s_k^2 / F))`` is computed offline without
    retaining raw activations.

    Attributes:
        random_s_valsd: Random-direction mean S in val SD ``(n_random,)``.
        random_i_valsd: Random-direction mean I in val SD ``(n_random,)``.
        random_s_frame_sd_valsd: Per-direction frame SD of S in val SD.
        random_i_frame_sd_valsd: Per-direction frame SD of I in val SD.
        random_s_raw: Random-direction raw mean S ``(n_random,)``.
        random_i_raw: Random-direction raw mean I ``(n_random,)``.
        shuffled_s_valsd: Shuffled-label mean S in val SD ``(n_shuffled,)``.
        shuffled_i_valsd: Shuffled-label mean I in val SD ``(n_shuffled,)``.
        shuffled_s_frame_sd_valsd: Shuffled per-direction frame SD of S.
        shuffled_i_frame_sd_valsd: Shuffled per-direction frame SD of I.
        shuffled_s_raw: Shuffled-label raw mean S ``(n_shuffled,)``.
        shuffled_i_raw: Shuffled-label raw mean I ``(n_shuffled,)``.
    """

    random_s_valsd: NDArray[np.float64]
    random_i_valsd: NDArray[np.float64]
    random_s_frame_sd_valsd: NDArray[np.float64]
    random_i_frame_sd_valsd: NDArray[np.float64]
    random_s_raw: NDArray[np.float64]
    random_i_raw: NDArray[np.float64]
    shuffled_s_valsd: NDArray[np.float64]
    shuffled_i_valsd: NDArray[np.float64]
    shuffled_s_frame_sd_valsd: NDArray[np.float64]
    shuffled_i_frame_sd_valsd: NDArray[np.float64]
    shuffled_s_raw: NDArray[np.float64]
    shuffled_i_raw: NDArray[np.float64]


def compute_nulls(
    train_acts: ArrayLike,
    train_emotions: Sequence[str],
    val_acts: ArrayLike,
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
        core_acts: Frozen-layer core activations ``(F, 8, H)`` in ``CORE_CELLS``
            order.
        n_random: Number of matched-norm random directions (default 1,000).
        n_shuffled: Number of shuffled-label DiffMean refits (default 1,000).
        seed: RNG seed.

    Returns:
        ``NullCalibration`` with raw, val-SD means, and per-direction frame SDs
        for ``S`` and ``I``.
    """
    rng = np.random.default_rng(seed)
    tr = np.asarray(train_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)
    core = np.asarray(core_acts, dtype=np.float64)
    hidden = tr.shape[1]

    # Per-frame contrast vectors (F, H) so per-direction frame SDs are exact.
    s_diffs = core[:, 0, :] - core[:, 1, :]
    o_diffs = core[:, 2, :] - core[:, 3, :]
    i_diffs = s_diffs - o_diffs

    # 1. Matched-norm random directions.
    rand_dirs = _unit_rows(rng.normal(0.0, 1.0, size=(n_random, hidden)))
    rand_s_mat = s_diffs @ rand_dirs.T  # (F, n_random)
    rand_i_mat = i_diffs @ rand_dirs.T
    rand_s_raw = rand_s_mat.mean(axis=0)
    rand_i_raw = rand_i_mat.mean(axis=0)
    rand_val_sd = (va @ rand_dirs.T).std(axis=0, ddof=1)
    safe_rand_sd = np.where(rand_val_sd > _EPS, rand_val_sd, 1.0)
    rand_s_valsd = rand_s_raw / safe_rand_sd
    rand_i_valsd = rand_i_raw / safe_rand_sd
    rand_s_fsd = rand_s_mat.std(axis=0, ddof=1) / safe_rand_sd
    rand_i_fsd = rand_i_mat.std(axis=0, ddof=1) / safe_rand_sd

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
    shuf_s_mat = s_diffs @ shuf_dirs.T
    shuf_i_mat = i_diffs @ shuf_dirs.T
    shuf_s_raw = shuf_s_mat.mean(axis=0)
    shuf_i_raw = shuf_i_mat.mean(axis=0)
    shuf_val_sd = (va @ shuf_dirs.T).std(axis=0, ddof=1)
    safe_shuf_sd = np.where(shuf_val_sd > _EPS, shuf_val_sd, 1.0)
    shuf_s_valsd = shuf_s_raw / safe_shuf_sd
    shuf_i_valsd = shuf_i_raw / safe_shuf_sd
    shuf_s_fsd = shuf_s_mat.std(axis=0, ddof=1) / safe_shuf_sd
    shuf_i_fsd = shuf_i_mat.std(axis=0, ddof=1) / safe_shuf_sd

    return NullCalibration(
        random_s_valsd=rand_s_valsd,
        random_i_valsd=rand_i_valsd,
        random_s_frame_sd_valsd=rand_s_fsd,
        random_i_frame_sd_valsd=rand_i_fsd,
        random_s_raw=rand_s_raw,
        random_i_raw=rand_i_raw,
        shuffled_s_valsd=shuf_s_valsd,
        shuffled_i_valsd=shuf_i_valsd,
        shuffled_s_frame_sd_valsd=shuf_s_fsd,
        shuffled_i_frame_sd_valsd=shuf_i_fsd,
        shuffled_s_raw=shuf_s_raw,
        shuffled_i_raw=shuf_i_raw,
    )


@dataclasses.dataclass(frozen=True)
class TransferResult:
    """WP12 direct-to-core and core-to-direct transfer without refit.

    Attributes:
        direct_to_core_s: Core S contrast along direct direction (val SD).
        direct_to_core_i: Core I contrast along direct direction (val SD).
        core_to_direct: Direct G1-G1b contrast along core direction (val SD).
        cosine_direct_core: Cosine between direct and core DiffMean vectors.
        direct_split_note: Human-readable statement naming fitting/test splits.
    """

    direct_to_core_s: NDArray[np.float64]
    direct_to_core_i: NDArray[np.float64]
    core_to_direct: NDArray[np.float64]
    cosine_direct_core: float
    direct_split_note: str


def compute_transfer(
    core_acts: ArrayLike,
    direct_acts: ArrayLike,
    val_acts: ArrayLike,
) -> TransferResult:
    """Computes zero-refit DiffMean transfer between direct and core frames.

    Projections are standardized by held-out scenario validation SD (val SD)
    so transferred effects stay on the same scale as the primary reader.

    Args:
        core_acts: Frozen-layer core activations ``(F_core, 8, H)`` in
            ``CORE_CELLS`` order.
        direct_acts: Frozen-layer direct activations ``(F_dir, 2, H)`` in
            ``("G1", "G1b")`` order.
        val_acts: Frozen-layer validation scenario activations ``(n_va, H)``
            used for val-SD standardization.

    Returns:
        ``TransferResult`` with per-frame transferred contrasts (in val SD)
        and the cosine between the two directions.
    """
    core = np.asarray(core_acts, dtype=np.float64)
    direct = np.asarray(direct_acts, dtype=np.float64)
    va = np.asarray(val_acts, dtype=np.float64)

    d_raw = direct[:, 0, :].mean(axis=0) - direct[:, 1, :].mean(axis=0)
    d_norm = float(np.linalg.norm(d_raw))
    if d_norm <= _EPS:
        raise ValueError("Direct DiffMean direction has zero norm.")
    d_dir = d_raw / d_norm
    d_val_sd = float((va @ d_dir).std(ddof=1))
    d_scale = d_val_sd if d_val_sd > _EPS else 1.0

    c_raw = core[:, 0, :].mean(axis=0) - core[:, 1, :].mean(axis=0)
    c_norm = float(np.linalg.norm(c_raw))
    if c_norm <= _EPS:
        raise ValueError("Core DiffMean direction has zero norm.")
    c_dir = c_raw / c_norm
    c_val_sd = float((va @ c_dir).std(ddof=1))
    c_scale = c_val_sd if c_val_sd > _EPS else 1.0

    core_on_d = (core @ d_dir) / d_scale
    d_to_c_s = core_on_d[:, 0] - core_on_d[:, 1]
    d_to_c_o = core_on_d[:, 2] - core_on_d[:, 3]
    d_to_c_i = d_to_c_s - d_to_c_o

    direct_on_c = (direct @ c_dir) / c_scale
    c_to_d = direct_on_c[:, 0] - direct_on_c[:, 1]

    n_dir = direct.shape[0]
    n_core = core.shape[0]
    return TransferResult(
        direct_to_core_s=d_to_c_s,
        direct_to_core_i=d_to_c_i,
        core_to_direct=c_to_d,
        cosine_direct_core=_cosine(d_dir, c_dir),
        direct_split_note=(
            f"Fit on all {n_dir} disjoint direct frames (G1-G1b) -> scored on "
            f"{n_core} core frames; reverse fit on {n_core} core (S-D - S-P) "
            f"-> scored on {n_dir} disjoint direct frames (val SD scale)."
        ),
    )
