"""Captures the final prompt position before the decoder's final norm."""

import contextlib

import torch
import transformers

_DECODER_PATHS = {
    "gpt2": "transformer.h",
    "qwen3": "model.layers",
    "gemma3_text": "model.layers",
    "gemma3": "model.language_model.layers",
}

type LayerOutput = torch.Tensor | tuple[torch.Tensor, *tuple[object, ...]]


def _last_token(output: LayerOutput) -> torch.Tensor:
    hidden = output[0] if isinstance(output, tuple) else output
    return (
        hidden[:, -1, :]
        .detach()
        .to(device="cpu", dtype=torch.float32, copy=True)
    )


@torch.inference_mode()
def capture_last_token(
    model: transformers.PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Collects decoder outputs at the final active position of each row.

    Args:
        model: Supported model in evaluation mode.
        input_ids: Non-empty rank-two tensor of token IDs.
        attention_mask: Binary mask matching the left-padded input IDs.

    Returns:
        A float32 CPU tensor with shape (batch, layers, hidden).

    Raises:
        ValueError: If the model architecture or attention mask is invalid.
    """
    if (
        input_ids.ndim != 2
        or attention_mask.shape != input_ids.shape
        or not input_ids.numel()
    ):
        raise ValueError(
            "Input IDs and mask must have the same non-empty 2D shape."
        )
    if (
        not ((attention_mask == 0) | (attention_mask == 1)).all()
        or not attention_mask[:, -1].all()
        or (attention_mask[:, :-1] > attention_mask[:, 1:]).any()
    ):
        raise ValueError(
            "Expected a left-padded attention mask with active tokens."
        )

    path = _DECODER_PATHS.get(model.config.model_type)
    if path is None:
        raise ValueError(f"Unsupported decoder: {model.config.model_type}")
    layers = model.get_submodule(path)
    captured: list[torch.Tensor] = []
    # GPT-2's learned position embeddings must not count padding tokens.
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

    def save(
        _module: torch.nn.Module,
        _inputs: tuple[object, ...],
        output: LayerOutput,
    ) -> None:
        captured.append(_last_token(output))

    with contextlib.ExitStack() as hooks:
        for layer in layers:
            hooks.callback(layer.register_forward_hook(save).remove)
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=1,
        )
    return torch.stack(captured, dim=1)
