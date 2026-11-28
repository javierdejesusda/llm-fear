"""Captures the final prompt position before the decoder's final norm."""

import contextlib

import torch
import transformers

_DECODER_MODULES = {
    "gpt2": ("transformer", "h"),
    "qwen3": ("model", "layers"),
    "gemma3_text": ("model", "layers"),
    # Keep multimodal Gemma's remapping of out-of-vocabulary image tokens.
    "gemma3": ("model", "language_model.layers"),
}

type LayerOutput = torch.Tensor | tuple[torch.Tensor, *tuple[object, ...]]


def _last_token(output: LayerOutput) -> torch.Tensor:
    hidden = output[0] if isinstance(output, tuple) else output
    return hidden[:, -1, :].clone()


@torch.inference_mode()
def capture_last_token(
    model: transformers.PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Collects decoder outputs at the final active position of each row.

    Args:
        model: Supported model in evaluation mode.
        input_ids: Non-empty rank-two tensor of token IDs.
        attention_mask: Binary mask matching the left-padded input IDs.
        device: Forward input device; defaults to the input IDs' device.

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
    attention_mask = attention_mask.cpu()
    if (
        not ((attention_mask == 0) | (attention_mask == 1)).all()
        or not attention_mask[:, -1].all()
        or (attention_mask[:, :-1] > attention_mask[:, 1:]).any()
    ):
        raise ValueError(
            "Expected a left-padded attention mask with active tokens."
        )

    paths = _DECODER_MODULES.get(model.config.model_type)
    if paths is None:
        raise ValueError(f"Unsupported decoder: {model.config.model_type}")
    backbone_path, layer_path = paths
    backbone = model.get_submodule(backbone_path)
    layers = backbone.get_submodule(layer_path)
    captured: list[torch.Tensor] = []
    # GPT-2's learned position embeddings must not count padding tokens.
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    device = input_ids.device if device is None else device

    def save(
        _module: torch.nn.Module,
        _inputs: tuple[object, ...],
        output: LayerOutput,
    ) -> None:
        captured.append(_last_token(output))

    with contextlib.ExitStack() as hooks:
        for layer in layers:
            hooks.callback(layer.register_forward_hook(save).remove)
        backbone(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            position_ids=position_ids.to(device),
            use_cache=False,
        )
    if len({state.device for state in captured}) > 1:
        captured = [state.cpu() for state in captured]
    return torch.stack(captured, dim=1).to(device="cpu", dtype=torch.float32)
