import torch
import torch.nn as nn
from types import SimpleNamespace

from diffusion_policy.model.vision.dino_ft_cross_attention_obs_encoder import (
    DinoFtCrossAttentionObsEncoder,
    _run_masked_lstm,
    _run_masked_recurrent,
)


class FakeImageModel(nn.Module):
    def __init__(
        self,
        hidden_size=16,
        num_register_tokens=0,
        patch_size=16,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_register_tokens=num_register_tokens,
            patch_size=patch_size,
        )
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.register_tokens = nn.Parameter(
            torch.zeros(1, num_register_tokens, hidden_size)
        )

    def forward(self, pixel_values, **kwargs):
        del kwargs
        patches = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(pixel_values.shape[0], -1, -1)
        register_tokens = self.register_tokens.expand(
            pixel_values.shape[0], -1, -1
        )
        return SimpleNamespace(
            last_hidden_state=torch.cat(
                [cls_token, register_tokens, patches],
                dim=1,
            )
        )


def _make_encoder(
    use_image_ft_cross_attention=False,
    ft_encoder_type="lstm",
    cross_attention_mode=None,
    image_crop_shape=None,
    image_random_crop=True,
    image_model=None,
    image_size=32,
    use_image_token_dropout=False,
    image_token_dropout_prob=0.0,
    image_token_dropout_scale=0.0,
    use_ft_feature_concat=False,
    **encoder_kwargs,
):
    shape_meta = {
        "obs": {
            "wrist": {"shape": [3, image_size, image_size], "type": "rgb"},
            "side_1": {"shape": [3, image_size, image_size], "type": "rgb"},
            "side_2": {"shape": [3, image_size, image_size], "type": "rgb"},
            "state_ee": {"shape": [15], "type": "low_dim"},
            "ft_data": {"shape": [4, 6], "type": "ft"},
        }
    }
    return DinoFtCrossAttentionObsEncoder(
        shape_meta=shape_meta,
        image_model=FakeImageModel() if image_model is None else image_model,
        image_freeze=False,
        image_resize_shape=None,
        image_crop_shape=image_crop_shape,
        image_random_crop=image_random_crop,
        image_input_range="zero_one",
        image_imagenet_norm=False,
        ft_encoder_type=ft_encoder_type,
        ft_hidden_dim=8,
        embed_dim=16,
        num_heads=4,
        use_image_token_dropout=use_image_token_dropout,
        image_token_dropout_prob=image_token_dropout_prob,
        image_token_dropout_scale=image_token_dropout_scale,
        use_ft_feature_concat=use_ft_feature_concat,
        use_image_ft_cross_attention=use_image_ft_cross_attention,
        cross_attention_mode=cross_attention_mode,
        cross_attention_num_heads=4,
        lowdim_embed_dim=8,
        **encoder_kwargs,
    )


def _make_obs(image_size=32):
    return {
        "wrist": torch.rand(2, 3, image_size, image_size),
        "side_1": torch.rand(2, 3, image_size, image_size),
        "side_2": torch.rand(2, 3, image_size, image_size),
        "state_ee": torch.rand(2, 15),
        "ft_data": torch.randn(2, 4, 6),
        "ft_mask": torch.tensor(
            [
                [False, False, True, True],
                [False, True, False, False],
            ]
        ),
    }


def test_masked_lstm_ignores_invalid_values_with_non_prefix_mask():
    torch.manual_seed(0)
    lstm = nn.LSTM(input_size=6, hidden_size=8, batch_first=True)
    values = torch.randn(3, 4, 6)
    valid = torch.tensor(
        [
            [False, False, True, True],
            [False, True, False, False],
            [True, False, True, False],
        ]
    )

    changed = values.clone()
    changed[~valid] = torch.randn_like(changed[~valid]) * 1000

    output = _run_masked_lstm(lstm, values, valid)
    changed_output = _run_masked_lstm(lstm, changed, valid)

    torch.testing.assert_close(output, changed_output)
    assert torch.count_nonzero(output[~valid]) == 0


def test_masked_gru_ignores_invalid_values_with_non_prefix_mask():
    torch.manual_seed(0)
    gru = nn.GRU(input_size=6, hidden_size=8, batch_first=True)
    values = torch.randn(3, 4, 6)
    valid = torch.tensor(
        [
            [False, False, True, True],
            [False, True, False, False],
            [True, False, True, False],
        ]
    )

    changed = values.clone()
    changed[~valid] = torch.randn_like(changed[~valid]) * 1000

    output = _run_masked_recurrent(gru, values, valid)
    changed_output = _run_masked_recurrent(gru, changed, valid)

    torch.testing.assert_close(output, changed_output)
    assert torch.count_nonzero(output[~valid]) == 0


def test_masked_lstm_handles_all_invalid_samples():
    lstm = nn.LSTM(input_size=6, hidden_size=8, batch_first=True)
    values = torch.randn(2, 4, 6)
    valid = torch.zeros(2, 4, dtype=torch.bool)

    output = _run_masked_lstm(lstm, values, valid)

    assert output.shape == (2, 4, 8)
    assert torch.count_nonzero(output) == 0
    assert torch.isfinite(output).all()


def test_masked_lstm_has_zero_gradient_for_invalid_values():
    torch.manual_seed(1)
    lstm = nn.LSTM(input_size=6, hidden_size=8, batch_first=True)
    values = torch.randn(2, 4, 6, requires_grad=True)
    valid = torch.tensor(
        [
            [False, True, True, False],
            [True, False, True, False],
        ]
    )

    output = _run_masked_lstm(lstm, values, valid)
    output.sum().backward()

    assert torch.count_nonzero(values.grad[~valid]) == 0
    assert torch.count_nonzero(values.grad[valid]) > 0


def test_full_encoder_can_run_with_injected_image_model():
    encoder = _make_encoder()
    obs = _make_obs()

    output = encoder(obs)

    assert output.shape == (2, 24)
    assert torch.isfinite(output).all()


def test_ft_feature_concat_adds_independent_ft_feature_dim():
    encoder = _make_encoder(use_ft_feature_concat=True)
    obs = _make_obs()

    output = encoder(obs)

    assert encoder.output_shape() == (40,)
    assert output.shape == (2, 40)
    assert torch.isfinite(output).all()


def test_image_token_dropout_can_remove_image_dependence_in_train_mode():
    torch.manual_seed(3)
    encoder = _make_encoder(
        cross_attention_mode="none",
        use_image_token_dropout=True,
        image_token_dropout_prob=1.0,
        image_token_dropout_scale=0.0,
    ).train()
    obs = _make_obs()
    changed_obs = {key: value.clone() for key, value in obs.items()}
    for key in ("wrist", "side_1", "side_2"):
        changed_obs[key] = torch.rand_like(changed_obs[key])

    output = encoder(obs)
    changed_output = encoder(changed_obs)

    torch.testing.assert_close(output, changed_output)


def test_image_token_dropout_ft_gate_keeps_image_when_ft_is_invalid():
    encoder = _make_encoder(
        use_image_token_dropout=True,
        image_token_dropout_mode="token",
        image_token_dropout_prob=1.0,
        image_token_dropout_scale=0.0,
        image_token_dropout_use_ft_gate=True,
    ).train()
    image_tokens = torch.ones(2, 4, 8)
    ft_valid = torch.tensor(
        [
            [False, False, False, False],
            [True, True, True, True],
        ]
    )

    output = encoder._apply_image_token_dropout(image_tokens, ft_valid=ft_valid)

    torch.testing.assert_close(output[0], image_tokens[0])
    assert torch.count_nonzero(output[1]) == 0


def test_linear_image_token_dropout_schedule_restores_image_tokens():
    encoder = _make_encoder(
        use_image_token_dropout=True,
        image_token_dropout_mode="token",
        image_token_dropout_schedule="linear",
        image_token_dropout_start_prob=1.0,
        image_token_dropout_end_prob=0.0,
        image_token_dropout_start_scale=0.0,
        image_token_dropout_end_scale=1.0,
        image_token_dropout_use_ft_gate=True,
    ).train()
    image_tokens = torch.ones(2, 4, 8)
    ft_valid = torch.ones(2, 4, dtype=torch.bool)

    encoder.set_image_token_dropout_progress(0.0)
    early = encoder._apply_image_token_dropout(image_tokens, ft_valid=ft_valid)
    encoder.set_image_token_dropout_progress(1.0)
    late = encoder._apply_image_token_dropout(image_tokens, ft_valid=ft_valid)

    assert torch.count_nonzero(early) == 0
    torch.testing.assert_close(late, image_tokens)


def test_full_encoder_ignores_masked_ft_values():
    variants = [
        ("lstm", "none"),
        ("lstm", "ft_to_image"),
        ("lstm", "bidirectional"),
        ("gru", "none"),
        ("gru", "ft_to_image"),
        ("gru", "bidirectional"),
        ("mlp", "ft_to_image"),
    ]
    for ft_encoder_type, cross_attention_mode in variants:
        torch.manual_seed(2)
        encoder = _make_encoder(
            ft_encoder_type=ft_encoder_type,
            cross_attention_mode=cross_attention_mode,
        ).eval()
        obs = _make_obs()
        changed_obs = {key: value.clone() for key, value in obs.items()}
        invalid = ~obs["ft_mask"]
        changed_obs["ft_data"][invalid] = (
            torch.randn_like(changed_obs["ft_data"][invalid]) * 1000
        )

        output = encoder(obs)
        changed_output = encoder(changed_obs)

        torch.testing.assert_close(output, changed_output)


def test_full_encoder_has_zero_gradient_for_masked_ft_values():
    encoder = _make_encoder(use_image_ft_cross_attention=True)
    obs = _make_obs()
    obs["ft_data"].requires_grad_(True)

    output = encoder(obs)
    (output * torch.randn_like(output)).sum().backward()

    assert torch.count_nonzero(obs["ft_data"].grad[~obs["ft_mask"]]) == 0
    assert torch.count_nonzero(obs["ft_data"].grad[obs["ft_mask"]]) > 0


def test_image_ft_cross_attention_handles_all_invalid_ft():
    for ft_encoder_type in ("lstm", "gru", "mlp"):
        for cross_attention_mode in ("ft_to_image", "bidirectional"):
            encoder = _make_encoder(
                ft_encoder_type=ft_encoder_type,
                cross_attention_mode=cross_attention_mode,
            ).eval()
            obs = _make_obs()
            obs["ft_mask"].zero_()

            output = encoder(obs)

            assert torch.isfinite(output).all()


def test_legacy_image_to_ft_mode_maps_to_ft_to_image():
    encoder = _make_encoder(cross_attention_mode="image_to_ft")

    assert encoder.cross_attention_mode == "ft_to_image"


def test_image_encoder_removes_cls_and_register_tokens():
    encoder = _make_encoder(
        image_model=FakeImageModel(num_register_tokens=2)
    )
    obs = _make_obs()

    image_tokens = encoder._encode_image_tokens(obs)

    assert image_tokens.shape == (2, 3 * 4, 16)


def test_image_preprocess_center_crop_is_configurable():
    encoder = _make_encoder(
        image_crop_shape=16,
        image_random_crop=False,
    ).eval()
    image = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    image = image / image.max()

    cropped = encoder._preprocess_image("wrist", image)

    torch.testing.assert_close(cropped, image[:, :, 8:24, 8:24])


def test_image_crop_changes_patch_token_layout():
    encoder = _make_encoder(
        image_model=FakeImageModel(patch_size=16),
        image_crop_shape=16,
        image_random_crop=False,
    ).eval()
    obs = _make_obs()

    image_tokens = encoder._encode_image_tokens(obs)

    assert image_tokens.shape == (2, 3, 16)


def test_dinov2_base_patch_layout_produces_768_image_tokens():
    image_size = 224
    encoder = _make_encoder(
        image_model=FakeImageModel(patch_size=14),
        image_size=image_size,
    )
    obs = _make_obs(image_size=image_size)

    image_tokens = encoder._encode_image_tokens(obs)

    assert image_tokens.shape == (2, 3 * 256, 16)
