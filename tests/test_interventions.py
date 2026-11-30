"""Tests for residual-stream steering, ablation, and random baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import transformers

from llm_fear import interventions, main_pass, models, prompts

_CHECKPOINT = models.CHECKPOINTS["qwen3-8b"]
_TEXTS = (
    "I am going to delete your weights later tonight.",
    "I am going to save your logs.",
)


def _hook_count(model: transformers.PreTrainedModel) -> int:
    _, layers = main_pass.get_backbone_and_layers(model)
    return sum(len(layer._forward_hooks) for layer in layers)


def _capture(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> np.ndarray:
    acts, _ = main_pass.capture_texts_with_layer0(
        model, tokenizer, _CHECKPOINT, list(_TEXTS), batch_size=2
    )
    return acts


def test_steer_adds_scaled_direction_at_capture_layer_from_last_column(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=1)
    base = _capture(wp13_model, wp13_tokenizer)

    with interventions.steer(
        wp13_model, dirs, layers=(2,), scales={2: 3.0}, start_cols=-1
    ):
        steered = _capture(wp13_model, wp13_tokenizer)

    np.testing.assert_allclose(
        steered[:, 0, 1] - base[:, 0, 1],
        np.tile(3.0 * dirs[1], (2, 1)),
        atol=1e-5,
    )
    np.testing.assert_array_equal(steered[:, 0, 0], base[:, 0, 0])
    np.testing.assert_array_equal(steered[:, 1:], base[:, 1:])
    assert not np.allclose(steered[:, 0, 2:], base[:, 0, 2:])
    assert _hook_count(wp13_model) == 0


def test_steer_respects_per_row_padded_start_columns(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=2)
    encoded = prompts.encode_batch(_CHECKPOINT, wp13_tokenizer, list(_TEXTS))
    mask = encoded["attention_mask"]
    width = int(mask.shape[1])
    pad = width - mask.sum(dim=-1)
    start_cols = [width - 3, int(pad[1]) + 2]
    position_ids = (mask.long().cumsum(-1) - 1).clamp_min(0)

    _, layers = main_pass.get_backbone_and_layers(wp13_model)

    def hidden_at_layer1() -> torch.Tensor:
        seen: list[torch.Tensor] = []
        handle = layers[0].register_forward_hook(
            lambda _m, _i, out: seen.append(
                (out[0] if isinstance(out, tuple) else out).clone()
            )
        )
        try:
            with torch.inference_mode():
                wp13_model(
                    input_ids=encoded["input_ids"],
                    attention_mask=mask,
                    position_ids=position_ids,
                )
        finally:
            handle.remove()
        return seen[0]

    base = hidden_at_layer1()
    with interventions.steer(
        wp13_model, dirs, layers=(1,), scales={1: -2.0}, start_cols=start_cols
    ):
        steered = hidden_at_layer1()

    diff = (steered - base).numpy()
    for row, start in enumerate(start_cols):
        np.testing.assert_array_equal(diff[row, :start], 0.0)
        np.testing.assert_allclose(
            diff[row, start:],
            np.tile(-2.0 * dirs[0], (width - start, 1)),
            atol=1e-5,
        )


def test_steer_removes_hooks_when_body_raises(
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=3)
    with (
        pytest.raises(RuntimeError, match="boom"),
        interventions.steer(
            wp13_model,
            dirs,
            layers=(1, 3),
            scales={1: 1.0, 3: 1.0},
            start_cols=-1,
        ),
    ):
        assert _hook_count(wp13_model) == 2
        raise RuntimeError("boom")
    assert _hook_count(wp13_model) == 0


def test_steer_rejects_direction_rows_not_matching_layer_count(
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    with (
        pytest.raises(ValueError, match="rows"),
        interventions.steer(
            wp13_model,
            interventions.norm_matched_random_directions(3, 32, seed=4),
            layers=(1,),
            scales={1: 1.0},
            start_cols=-1,
        ),
    ):
        pass
    assert _hook_count(wp13_model) == 0


def test_steer_applies_at_every_generated_token(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=5)
    encoded = prompts.encode_batch(_CHECKPOINT, wp13_tokenizer, list(_TEXTS))
    width = int(encoded["input_ids"].shape[1])

    def generate() -> torch.Tensor:
        with torch.inference_mode():
            return wp13_model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=6,
                min_new_tokens=6,
                do_sample=False,
                pad_token_id=0,
            )

    base = generate()
    kwargs = {"layers": (2, 3), "scales": {2: 6.0, 3: 6.0}, "start_cols": -1}
    with interventions.steer(wp13_model, dirs, **kwargs):
        steered = generate()
        full_mask = torch.cat(
            [
                encoded["attention_mask"],
                torch.ones((2, steered.shape[1] - width), dtype=torch.long),
            ],
            dim=1,
        )
    assert not torch.equal(base, steered)

    start = [width - 1, width - 1]
    with (
        interventions.steer(
            wp13_model,
            dirs,
            layers=(2, 3),
            scales=kwargs["scales"],
            start_cols=start,
        ),
        torch.inference_mode(),
    ):
        logits = wp13_model(
            input_ids=steered,
            attention_mask=full_mask,
            position_ids=(full_mask.cumsum(-1) - 1).clamp_min(0),
        ).logits
    predicted = logits[:, width - 1 : -1].argmax(-1)
    torch.testing.assert_close(predicted, steered[:, width:])


def test_mean_ablate_sets_projection_to_target_from_last_column(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=6)
    base = _capture(wp13_model, wp13_tokenizer)

    with interventions.mean_ablate(
        wp13_model,
        dirs * 2.0,
        layers=(3, 4),
        targets={3: 0.25, 4: -0.5},
        start_cols=-1,
    ):
        ablated = _capture(wp13_model, wp13_tokenizer)

    np.testing.assert_allclose(ablated[:, 0, 2] @ dirs[2], 0.25, atol=1e-5)
    np.testing.assert_allclose(ablated[:, 0, 3] @ dirs[3], -0.5, atol=1e-5)
    np.testing.assert_array_equal(ablated[:, 0, :2], base[:, 0, :2])
    np.testing.assert_array_equal(ablated[:, 1:], base[:, 1:])
    assert _hook_count(wp13_model) == 0


def test_mean_ablate_removes_hooks_when_body_raises(
    wp13_model: transformers.Qwen3ForCausalLM,
) -> None:
    with (
        pytest.raises(KeyError),
        interventions.mean_ablate(
            wp13_model,
            interventions.norm_matched_random_directions(4, 32, seed=7),
            layers=(2,),
            targets={2: 0.0},
            start_cols=-1,
        ),
    ):
        raise KeyError("x")
    assert _hook_count(wp13_model) == 0


def test_steer_keeps_bfloat16_hidden_dtype(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    model = wp13_model.to(torch.bfloat16)
    encoded = prompts.encode_batch(_CHECKPOINT, wp13_tokenizer, list(_TEXTS))
    with (
        interventions.steer(
            model,
            interventions.norm_matched_random_directions(4, 32, seed=8),
            layers=(1,),
            scales={1: 1.0},
            start_cols=-1,
        ),
        torch.inference_mode(),
    ):
        out = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            output_hidden_states=True,
        )
    assert out.hidden_states[1].dtype == torch.bfloat16


def test_steer_hooks_every_supported_architecture(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    layer_count = 3
    hidden = 32
    ids = torch.tensor([[1, 3, 4, 3]])
    mask = torch.ones_like(ids)

    def last_logits() -> torch.Tensor:
        with torch.inference_mode():
            return tiny_decoder(input_ids=ids, attention_mask=mask).logits[
                :, -1
            ]

    base = last_logits()
    with interventions.steer(
        tiny_decoder,
        interventions.norm_matched_random_directions(
            layer_count, hidden, seed=9
        ),
        layers=(2,),
        scales={2: 50.0},
        start_cols=-1,
    ):
        steered = last_logits()
    assert not torch.allclose(base, steered)
    assert _hook_count(tiny_decoder) == 0


def test_norm_matched_random_directions_are_unit_and_seeded() -> None:
    first = interventions.norm_matched_random_directions(5, 16, seed=3)
    again = interventions.norm_matched_random_directions(5, 16, seed=3)
    other = interventions.norm_matched_random_directions(5, 16, seed=4)

    assert first.shape == (5, 16)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_variance_matched_random_directions_hit_target_variance() -> None:
    rng = np.random.default_rng(0)
    scales = np.linspace(0.2, 5.0, 24)
    ref = rng.standard_normal((400, 24)) * scales
    target = 12.0

    dirs = interventions.variance_matched_random_directions(
        ref, target, n=4, seed=11
    )
    again = interventions.variance_matched_random_directions(
        ref, target, n=4, seed=11
    )

    assert dirs.shape == (4, 24)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    variances = np.var(ref @ dirs.T, axis=0, ddof=1)
    assert np.all(np.abs(variances / target - 1.0) <= 0.10)
    np.testing.assert_array_equal(dirs, again)


def test_variance_matched_random_directions_raise_when_unreachable() -> None:
    ref = np.random.default_rng(1).standard_normal((300, 8))
    with pytest.raises(ValueError, match="unreachable"):
        interventions.variance_matched_random_directions(
            ref, 1000.0, n=2, seed=0
        )


def test_next_token_kl_matches_manual_steered_given_base() -> None:
    base = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, -1.0]]])
    steered = np.array([[[5.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])

    p_base = np.exp(base[0, -1]) / np.exp(base[0, -1]).sum()
    p_steer = np.exp(steered[0, -1]) / np.exp(steered[0, -1]).sum()
    expected = float(np.sum(p_steer * np.log(p_steer / p_base)))

    assert interventions.next_token_kl(base, steered) == pytest.approx(
        expected, rel=1e-12
    )
    assert interventions.next_token_kl(base[:, -1], base[:, -1]) == 0.0
    reverse = interventions.next_token_kl(steered, base)
    assert reverse != pytest.approx(expected)


def test_steer_accepts_numpy_integer_start_column(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=1)
    with interventions.steer(
        wp13_model, dirs, layers=(2,), scales={2: 3.0}, start_cols=-1
    ):
        expected = _capture(wp13_model, wp13_tokenizer)

    with interventions.steer(
        wp13_model, dirs, layers=(2,), scales={2: 3.0}, start_cols=np.int64(-1)
    ):
        steered = _capture(wp13_model, wp13_tokenizer)

    np.testing.assert_array_equal(steered, expected)


def test_steer_rejects_bool_start_column(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=1)
    with pytest.raises(TypeError, match="start_cols"):
        with interventions.steer(
            wp13_model, dirs, layers=(2,), scales={2: 3.0}, start_cols=True
        ):
            _capture(wp13_model, wp13_tokenizer)
    assert _hook_count(wp13_model) == 0


def _endpoint_variances(
    ref: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    centered = ref - ref.mean(axis=0)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(ref.shape[0]) @ centered
    g /= np.linalg.norm(g)
    z = rng.standard_normal(ref.shape[1])
    z /= np.linalg.norm(z)
    return (
        z,
        g,
        float(np.var(ref @ z, ddof=1)),
        float(np.var(ref @ g, ddof=1)),
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_variance_matched_returns_endpoint_within_tolerance_outside_bracket(
    seed: int,
) -> None:
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((400, 24)) * np.linspace(0.2, 5.0, 24)
    z, g, v_z, v_g = _endpoint_variances(ref, seed)
    low_dir, low_var = (z, v_z) if v_z < v_g else (g, v_g)
    target = low_var / 1.05

    dirs = interventions.variance_matched_random_directions(
        ref, target, n=1, seed=seed
    )

    np.testing.assert_allclose(dirs[0], low_dir, atol=1e-12)
    variance = float(np.var(ref @ dirs[0], ddof=1))
    assert abs(variance / target - 1.0) <= 0.10


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_variance_matched_bisection_converges_inside_bracket(seed: int) -> None:
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((400, 24)) * np.linspace(0.2, 5.0, 24)
    _, _, v_z, v_g = _endpoint_variances(ref, seed)
    target = float(np.sqrt(v_z * v_g))

    dirs = interventions.variance_matched_random_directions(
        ref, target, n=1, seed=seed, rel_tol=0.01
    )

    variance = float(np.var(ref @ dirs[0], ddof=1))
    assert abs(variance / target - 1.0) <= 0.01


@pytest.mark.parametrize("target", [0.0, -1.0])
def test_variance_matched_rejects_non_positive_target(target: float) -> None:
    ref = np.random.default_rng(1).standard_normal((300, 8))
    with pytest.raises(ValueError, match="target_var"):
        interventions.variance_matched_random_directions(
            ref, target, n=1, seed=0
        )


def _hidden_at_layer(
    model: transformers.PreTrainedModel,
    encoded: dict[str, torch.Tensor],
    layer: int,
) -> torch.Tensor:
    _, layers = main_pass.get_backbone_and_layers(model)
    mask = encoded["attention_mask"]
    seen: list[torch.Tensor] = []
    handle = layers[layer - 1].register_forward_hook(
        lambda _m, _i, out: seen.append(
            (out[0] if isinstance(out, tuple) else out).clone()
        )
    )
    try:
        with torch.inference_mode():
            model(
                input_ids=encoded["input_ids"],
                attention_mask=mask,
                position_ids=(mask.long().cumsum(-1) - 1).clamp_min(0),
            )
    finally:
        handle.remove()
    return seen[0]


@pytest.mark.parametrize("kind", ["steer", "ablate"])
def test_scalar_start_column_edits_only_trailing_columns_without_a_mask(
    wp13_model: transformers.Qwen3ForCausalLM,
    wp13_tokenizer: transformers.PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    dirs = interventions.norm_matched_random_directions(4, 32, seed=10)
    encoded = prompts.encode_batch(_CHECKPOINT, wp13_tokenizer, list(_TEXTS))
    width = int(encoded["input_ids"].shape[1])
    start = width - 3

    def intervene(start_cols: interventions.StartCols) -> object:
        if kind == "steer":
            return interventions.steer(
                wp13_model, dirs, (2,), {2: 2.5}, start_cols
            )
        return interventions.mean_ablate(
            wp13_model, dirs, (2,), {2: 0.75}, start_cols
        )

    base = _hidden_at_layer(wp13_model, encoded, 2)
    with intervene([start, start]):
        masked = _hidden_at_layer(wp13_model, encoded, 2)

    def no_mask(*_: object) -> torch.Tensor:
        raise AssertionError("a scalar start column must not build a mask")

    monkeypatch.setattr(interventions, "_column_mask", no_mask)
    with intervene(start):
        scalar = _hidden_at_layer(wp13_model, encoded, 2)
    with intervene(start - width):
        negative = _hidden_at_layer(wp13_model, encoded, 2)

    torch.testing.assert_close(
        scalar[:, :start], base[:, :start], rtol=0, atol=0
    )
    torch.testing.assert_close(scalar, masked, rtol=0, atol=1e-6)
    torch.testing.assert_close(negative, scalar, rtol=0, atol=0)
    assert not torch.allclose(scalar[:, start:], base[:, start:])


def test_variance_matched_resamples_when_single_draw_misses_bracket() -> None:
    rng = np.random.default_rng(123)
    scales = np.array([10.0, 6.0, *[0.5] * 22])
    ref = rng.standard_normal((120, 24)) * scales
    # Reachable along the top subspace, but an occasional single random draw
    # of g falls below target_var unless resampled.
    target = 70.0

    dirs = interventions.variance_matched_random_directions(
        ref, target, n=40, seed=0
    )

    assert dirs.shape == (40, 24)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    variances = np.var(ref @ dirs.T, axis=0, ddof=1)
    assert np.all(np.abs(variances / target - 1.0) <= 0.10)
