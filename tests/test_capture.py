"""Tests for prepared-response captures on randomly initialized models."""

import pytest
import torch
import transformers


@torch.inference_mode()
def test_each_pre_norm_hook_matches_hidden_states(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    from llm_fear import capture

    ids = torch.tensor([[4, 5, 6], [7, 8, 9], [10, 11, 12]])
    mask = torch.ones_like(ids)
    expected = tiny_decoder(
        input_ids=ids,
        attention_mask=mask,
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states
    actual = capture.capture_last_token(tiny_decoder, ids, mask)
    assert actual.shape == (3, 3, 32)
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    for index in range(2):
        torch.testing.assert_close(actual[:, index], expected[index + 1][:, -1])


def test_left_padding_matches_unpadded_prompts(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    from llm_fear import capture

    ids = torch.tensor([[0, 0, 6], [0, 8, 9], [10, 11, 12]])
    mask = torch.tensor([[0, 0, 1], [0, 1, 1], [1, 1, 1]])
    batched = capture.capture_last_token(tiny_decoder, ids, mask)
    for index in range(3):
        row = ids[index : index + 1, mask[index].bool()]
        alone = capture.capture_last_token(
            tiny_decoder, row, torch.ones_like(row)
        )
        # Batched and single-row Gemma kernels can differ by a few float32 ulps.
        torch.testing.assert_close(
            batched[index : index + 1], alone, atol=2e-6, rtol=1e-5
        )


def test_rejects_right_padding(tiny_gpt2: transformers.GPT2LMHeadModel) -> None:
    from llm_fear import capture

    ids = torch.tensor([[4, 0], [7, 8]])
    mask = torch.tensor([[1, 0], [1, 1]])
    with pytest.raises(ValueError, match="left-padded"):
        capture.capture_last_token(tiny_gpt2, ids, mask, device="meta")


def test_capture_bypasses_lm_head(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    from llm_fear import capture

    def unexpected_head(
        _module: torch.nn.Module, _inputs: tuple[object, ...]
    ) -> None:
        pytest.fail("Capture ran the language modeling head")

    hook = tiny_decoder.get_output_embeddings().register_forward_pre_hook(
        unexpected_head
    )
    try:
        ids = torch.tensor([[4, 5], [7, 8]])
        actual = capture.capture_last_token(
            tiny_decoder, ids, torch.ones_like(ids)
        )
    finally:
        hook.remove()
    assert actual.shape == (2, 3, 32)


@pytest.mark.parametrize("tiny_decoder", ["gemma3-multimodal"], indirect=True)
def test_multimodal_gemma_capture_keeps_image_placeholder_mapping(
    tiny_decoder: transformers.PreTrainedModel,
) -> None:
    from llm_fear import capture

    ids = torch.tensor([[4, tiny_decoder.config.image_token_id, 6]])
    mask = torch.ones_like(ids)
    actual = capture.capture_last_token(tiny_decoder, ids, mask)
    ids[0, 1] = 0
    expected = capture.capture_last_token(tiny_decoder, ids, mask)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("as_tuple", (False, True))
def test_hook_extracts_final_state_without_dropping_batch_rows(
    as_tuple: bool,
) -> None:
    from llm_fear import capture

    layer_output = torch.arange(24).reshape(3, 4, 2).to(torch.bfloat16)
    output = (layer_output, None) if as_tuple else layer_output
    actual = capture._last_token(output)
    layer_output.zero_()
    expected = torch.tensor([[6, 7], [14, 15], [22, 23]], dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected)
