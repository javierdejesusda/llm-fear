"""Tests for prepared-response captures on randomly initialized models."""

import pytest
import torch
import transformers


@pytest.fixture(params=("gpt2", "qwen3", "gemma3-text", "gemma3-multimodal"))
def tiny_decoder(
    request: pytest.FixtureRequest, tiny_gpt2: transformers.GPT2LMHeadModel
) -> transformers.PreTrainedModel:
    if request.param == "gpt2":
        return tiny_gpt2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        text_args = {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 32,
        }
        if request.param == "qwen3":
            return transformers.Qwen3ForCausalLM(
                transformers.Qwen3Config(**text_args)
            ).eval()
        text = transformers.Gemma3TextConfig(**text_args)
        if request.param == "gemma3-text":
            return transformers.Gemma3ForCausalLM(text).eval()
        vision = transformers.SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=8,
            patch_size=4,
        )
        config = transformers.Gemma3Config(
            text_config=text, vision_config=vision, mm_tokens_per_image=4
        )
        model = transformers.AutoModelForCausalLM.from_config(config)
        assert isinstance(model, transformers.Gemma3ForConditionalGeneration)
        return model.eval()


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
        capture.capture_last_token(tiny_gpt2, ids, mask)


@pytest.mark.parametrize("as_tuple", (False, True))
def test_hook_extracts_final_state_without_dropping_batch_rows(
    as_tuple: bool,
) -> None:
    from llm_fear import capture

    layer_output = torch.arange(24).reshape(3, 4, 2).to(torch.bfloat16)
    output = (layer_output, None) if as_tuple else layer_output
    actual = capture._last_token(output)
    expected = torch.tensor([[6.0, 7.0], [14.0, 15.0], [22.0, 23.0]])
    torch.testing.assert_close(actual, expected)
