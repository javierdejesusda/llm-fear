"""Residual-stream steering, mean ablation, and matched random baselines.

Layer convention: 1-based layer ``l`` is the output hidden state of decoder
layer ``l``, the tensor ``main_pass.capture_texts_with_layer0`` reads as layer
``l``. Per-layer direction arrays have shape ``(num_layers, hidden)`` and row
``l - 1`` belongs to layer ``l``.
"""

from __future__ import annotations

import contextlib
import numbers
from collections import abc
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from llm_fear import main_pass, main_readers

if TYPE_CHECKING:
    import torch
    import transformers

StartCols = numbers.Integral | abc.Sequence[int]


def _validated_directions(
    layers_module: Any, directions: ArrayLike, layers: abc.Sequence[int]
) -> np.ndarray:
    dirs = np.asarray(directions, dtype=np.float64)
    if dirs.ndim != 2 or dirs.shape[0] != len(layers_module):
        raise ValueError(
            f"directions must have {len(layers_module)} rows (one per "
            f"decoder layer), got shape {dirs.shape}."
        )
    if not layers or any(not 1 <= layer <= dirs.shape[0] for layer in layers):
        raise ValueError(f"layers must be 1-based within 1..{dirs.shape[0]}.")
    return dirs


def _scalar_start(hidden: torch.Tensor, start_cols: StartCols) -> int | None:
    """Returns the first edited column, or None for per-row start columns."""
    if isinstance(start_cols, bool):
        raise TypeError("start_cols must be an integer or integer sequence.")
    seq_len = int(hidden.shape[1])
    if seq_len == 1:
        return 0
    if not isinstance(start_cols, numbers.Integral):
        return None
    col = int(start_cols)
    return max(seq_len + col, 0) if col < 0 else col


def _column_mask(
    hidden: torch.Tensor, start_cols: abc.Sequence[int]
) -> torch.Tensor:
    import torch

    batch, seq_len = int(hidden.shape[0]), int(hidden.shape[1])
    if len(start_cols) != batch:
        raise ValueError(
            f"start_cols has {len(start_cols)} rows, batch has {batch}."
        )
    starts = torch.tensor(
        list(start_cols), dtype=torch.long, device=hidden.device
    )
    cols = torch.arange(seq_len, dtype=torch.long, device=hidden.device)
    return cols[None, :] >= starts[:, None]


def _apply_from_start(
    hidden: torch.Tensor,
    start_cols: StartCols,
    edit: abc.Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    import torch

    start = _scalar_start(hidden, start_cols)
    if start is None:
        mask = _column_mask(hidden, start_cols)
        return torch.where(mask[..., None], edit(hidden), hidden)
    if start == 0:
        return edit(hidden)
    return torch.cat([hidden[:, :start], edit(hidden[:, start:])], dim=1)


def _split_output(output: Any) -> tuple[torch.Tensor, tuple[Any, ...] | None]:
    if isinstance(output, tuple):
        return output[0], output[1:]
    return output, None


def _join_output(hidden: torch.Tensor, rest: tuple[Any, ...] | None) -> Any:
    return hidden if rest is None else (hidden, *rest)


class _DeviceCache:
    """Caches one float32 CPU vector per device and dtype."""

    def __init__(self, vector: np.ndarray) -> None:
        import torch

        self._cpu = torch.as_tensor(vector, dtype=torch.float32)
        self._cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def get(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        cached = self._cache.get(key)
        if cached is None:
            cached = self._cpu.to(device=device, dtype=dtype)
            self._cache[key] = cached
        return cached


@contextlib.contextmanager
def _layer_hooks(
    layers_module: Any,
    hooks: abc.Mapping[int, abc.Callable[..., Any]],
) -> abc.Iterator[None]:
    with contextlib.ExitStack() as stack:
        for layer, hook in hooks.items():
            handle = layers_module[layer - 1].register_forward_hook(hook)
            stack.callback(handle.remove)
        yield


@contextlib.contextmanager
def steer(
    model: transformers.PreTrainedModel,
    directions: ArrayLike,
    layers: abc.Sequence[int],
    scales: abc.Mapping[int, float],
    start_cols: StartCols,
) -> abc.Iterator[None]:
    """Adds ``scales[l] * directions[l - 1]`` to decoder layer outputs.

    The shift applies at padded columns ``>= start_cols[row]`` of every
    multi-token forward and at every position of single-token cached
    generation steps, so prompt tokens before the start column are untouched.

    Args:
        model: Loaded causal LM of a supported architecture.
        directions: Array of shape ``(num_layers, hidden)``; row ``l - 1`` is
            the direction for 1-based layer ``l``.
        layers: 1-based decoder layers to steer.
        scales: Mapping from each layer in ``layers`` to its scalar scale.
        start_cols: Per-row padded start columns, or one integer (any
            ``numbers.Integral`` except ``bool``) for all rows (negative
            values count from the right edge, ``-1`` = last column).

    Yields:
        None while the hooks are registered; every hook is removed on exit,
        including on exceptions.

    Raises:
        ValueError: If ``directions`` does not have one row per decoder layer
            or a layer is out of range.
    """
    _, layers_module = main_pass.get_backbone_and_layers(model)
    dirs = _validated_directions(layers_module, directions, layers)
    hooks: dict[int, abc.Callable[..., Any]] = {}
    for layer in layers:
        shift = _DeviceCache(float(scales[layer]) * dirs[layer - 1])

        def hook(
            _mod: Any,
            _inputs: Any,
            output: Any,
            *,
            _shift: _DeviceCache = shift,
        ) -> Any:
            hidden, rest = _split_output(output)
            vec = _shift.get(hidden.device, hidden.dtype)
            steered = _apply_from_start(hidden, start_cols, lambda h: h + vec)
            return _join_output(steered, rest)

        hooks[layer] = hook
    with _layer_hooks(layers_module, hooks):
        yield


@contextlib.contextmanager
def mean_ablate(
    model: transformers.PreTrainedModel,
    directions: ArrayLike,
    layers: abc.Sequence[int],
    targets: abc.Mapping[int, float],
    start_cols: StartCols,
) -> abc.Iterator[None]:
    """Sets the projection on each unit direction to a fixed target value.

    Applies ``h <- h - ((h . d_l) - targets[l]) d_l`` with ``d_l`` the unit
    row ``l - 1`` of ``directions``, at the same columns as ``steer``. The
    update is computed in float32 and cast back to the hidden dtype.

    Args:
        model: Loaded causal LM of a supported architecture.
        directions: Array of shape ``(num_layers, hidden)``; rows are
            normalized to unit length before use.
        layers: 1-based decoder layers to ablate.
        targets: Mapping from each layer in ``layers`` to its target
            projection (typically the validation mean).
        start_cols: Per-row padded start columns, or one int for all rows
            (negative values count from the right edge).

    Yields:
        None while the hooks are registered; every hook is removed on exit,
        including on exceptions.

    Raises:
        ValueError: If ``directions`` does not have one row per decoder layer,
            a layer is out of range, or a used row has zero norm.
    """
    import torch

    _, layers_module = main_pass.get_backbone_and_layers(model)
    dirs = _validated_directions(layers_module, directions, layers)
    hooks: dict[int, abc.Callable[..., Any]] = {}
    for layer in layers:
        norm = float(np.linalg.norm(dirs[layer - 1]))
        if norm == 0.0:
            raise ValueError(f"Direction for layer {layer} has zero norm.")
        unit = _DeviceCache(dirs[layer - 1] / norm)
        target = float(targets[layer])

        def hook(
            _mod: Any,
            _inputs: Any,
            output: Any,
            *,
            _unit: _DeviceCache = unit,
            _target: float = target,
        ) -> Any:
            hidden, rest = _split_output(output)
            d = _unit.get(hidden.device, torch.float32)

            def ablate(h: torch.Tensor) -> torch.Tensor:
                h32 = h.to(torch.float32)
                proj = h32 @ d
                return (h32 - (proj - _target)[..., None] * d).to(h.dtype)

            new = _apply_from_start(hidden, start_cols, ablate)
            return _join_output(new, rest)

        hooks[layer] = hook
    with _layer_hooks(layers_module, hooks):
        yield


_unit = main_readers._unit_rows


def norm_matched_random_directions(
    n: int, hidden: int, seed: int
) -> np.ndarray:
    """Draws unit-norm isotropic Gaussian directions.

    Args:
        n: Number of directions.
        hidden: Hidden size.
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        Float64 array of shape ``(n, hidden)`` with unit-norm rows.
    """
    rng = np.random.default_rng(seed)
    return _unit(rng.standard_normal((n, hidden)))


def variance_matched_random_directions(
    ref_acts: ArrayLike,
    target_var: float,
    n: int,
    seed: int,
    rel_tol: float = 0.10,
    *,
    max_attempts: int = 64,
) -> np.ndarray:
    """Draws unit directions whose projection variance matches a target.

    Each sample mixes a covariance-weighted direction ``g`` (centered
    ``ref_acts`` times Gaussian weights) with an isotropic direction ``z`` and
    bisects ``a`` in ``[0, 1]`` so that the variance of
    ``ref_acts @ unit(a * unit(g) + (1 - a) * unit(z))`` is within
    ``rel_tol`` of ``target_var``. An endpoint already within ``rel_tol`` is
    returned as is; otherwise the target must lie strictly between the two
    endpoint variances. If a single draw of ``(g, z)`` does not bracket
    ``target_var``, up to ``max_attempts`` draws are tried before raising.

    Args:
        ref_acts: Reference activations of shape ``(m, hidden)``.
        target_var: Target projection variance (``ddof=1``).
        n: Number of directions.
        seed: Seed for ``numpy.random.default_rng``.
        rel_tol: Allowed relative deviation from ``target_var``.
        max_attempts: Maximum ``(g, z)`` draws per requested direction.

    Returns:
        Float64 array of shape ``(n, hidden)`` with unit-norm rows.

    Raises:
        ValueError: If ``target_var`` is not positive, ``ref_acts`` is not 2D
            with at least two rows, ``max_attempts`` is less than 1, or the
            target variance is unreachable for a sample.
    """
    if not target_var > 0:
        raise ValueError(f"target_var must be positive: {target_var}.")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1: {max_attempts}.")
    acts = np.asarray(ref_acts, dtype=np.float64)
    if acts.ndim != 2 or acts.shape[0] < 2:
        raise ValueError(f"ref_acts must be 2D with >= 2 rows: {acts.shape}.")
    centered = acts - acts.mean(axis=0)
    rng = np.random.default_rng(seed)

    def mix(a: float, g: np.ndarray, z: np.ndarray) -> np.ndarray:
        return _unit(a * g + (1.0 - a) * z)

    def variance(direction: np.ndarray) -> float:
        return float(np.var(acts @ direction, ddof=1))

    def within_tol(v: float) -> bool:
        return abs(v / target_var - 1.0) <= rel_tol

    out = np.empty((n, acts.shape[1]), dtype=np.float64)
    for idx in range(n):
        found: np.ndarray | None = None
        for _ in range(max_attempts):
            g = _unit(rng.standard_normal(acts.shape[0]) @ centered)
            z = _unit(rng.standard_normal(acts.shape[1]))
            v_lo, v_hi = variance(z), variance(g)
            if within_tol(v_lo):
                found = z
                break
            if within_tol(v_hi):
                found = g
                break
            if not min(v_lo, v_hi) < target_var < max(v_lo, v_hi):
                continue
            lo, hi = 0.0, 1.0
            lo_below = v_lo < target_var
            mid = 0.5
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                v_mid = variance(mix(mid, g, z))
                if within_tol(v_mid):
                    break
                if (v_mid < target_var) == lo_below:
                    lo = mid
                else:
                    hi = mid
            direction = mix(mid, g, z)
            if within_tol(variance(direction)):
                found = direction
                break
        if found is None:
            raise ValueError(f"Target variance {target_var} is unreachable.")
        out[idx] = found
    return out


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def next_token_kl(base_logits: ArrayLike, steered_logits: ArrayLike) -> float:
    """Mean ``KL(P_steered || P_base)`` of next-token distributions.

    Args:
        base_logits: Unsteered logits of shape ``(n, vocab)`` or
            ``(n, seq, vocab)`` (the final position is used).
        steered_logits: Steered logits with the same shape.

    Returns:
        Mean KL divergence in nats, computed in float64.

    Raises:
        ValueError: If the shapes differ.
    """
    base = np.asarray(base_logits, dtype=np.float64)
    steered = np.asarray(steered_logits, dtype=np.float64)
    if base.shape != steered.shape:
        raise ValueError(f"Shape mismatch: {base.shape} vs {steered.shape}.")
    if base.ndim == 3:
        base, steered = base[:, -1], steered[:, -1]
    log_base = _log_softmax(base)
    log_steered = _log_softmax(steered)
    kl = np.sum(np.exp(log_steered) * (log_steered - log_base), axis=-1)
    return float(kl.mean())
