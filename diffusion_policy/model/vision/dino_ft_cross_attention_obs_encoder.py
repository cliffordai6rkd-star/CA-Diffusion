from collections.abc import Mapping
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin


def _to_2tuple(value: Optional[Union[int, Sequence[int]]]) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, int):
        return (value, value)
    value = tuple(value)
    if len(value) != 2:
        raise ValueError(f"Expected a 2D size, got {value}.")
    return int(value[0]), int(value[1])


def _to_key_2tuple_map(value, keys, name: str):
    if value is None:
        return {key: None for key in keys}
    if isinstance(value, Mapping):
        result = {key: None for key in keys}
        for key, item in value.items():
            if key not in result:
                raise ValueError(f"{name} has unknown RGB key {key!r}. Expected one of {keys}.")
            result[key] = _to_2tuple(item)
        return result
    item = _to_2tuple(value)
    return {key: item for key in keys}


def _batched_random_crop(image: torch.Tensor, crop_shape: Tuple[int, int]) -> torch.Tensor:
    crop_h, crop_w = crop_shape
    _, _, height, width = image.shape
    if crop_h > height or crop_w > width:
        raise ValueError(
            f"Crop shape {(crop_h, crop_w)} is larger than image shape {(height, width)}."
        )
    if crop_h == height and crop_w == width:
        return image

    max_top = height - crop_h
    max_left = width - crop_w
    top = torch.randint(0, max_top + 1, (image.shape[0],), device=image.device)
    left = torch.randint(0, max_left + 1, (image.shape[0],), device=image.device)
    crops = [
        image[index : index + 1, :, top[index] : top[index] + crop_h, left[index] : left[index] + crop_w]
        for index in range(image.shape[0])
    ]
    return torch.cat(crops, dim=0)


def _batched_center_crop(image: torch.Tensor, crop_shape: Tuple[int, int]) -> torch.Tensor:
    crop_h, crop_w = crop_shape
    _, _, height, width = image.shape
    if crop_h > height or crop_w > width:
        raise ValueError(
            f"Crop shape {(crop_h, crop_w)} is larger than image shape {(height, width)}."
        )
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return image[:, :, top : top + crop_h, left : left + crop_w]


def _run_masked_recurrent(
    recurrent: Union[nn.LSTM, nn.GRU],
    values: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Run a recurrent encoder over valid positions, preserving original slots."""
    if values.ndim != 3:
        raise ValueError(f"Expected values with shape (B, K, D), got {tuple(values.shape)}.")
    if valid_mask.shape != values.shape[:2]:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} does not match "
            f"values shape {tuple(values.shape[:2])}."
        )
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must be bool, got {valid_mask.dtype}.")

    batch_size, seq_len, _ = values.shape
    output_dim = recurrent.hidden_size * (2 if recurrent.bidirectional else 1)
    outputs = values.new_zeros(batch_size, seq_len, output_dim)

    lengths = valid_mask.sum(dim=1)
    active_mask = lengths > 0
    if not torch.any(active_mask):
        return outputs

    active_values = values[active_mask]
    active_valid = valid_mask[active_mask]
    active_lengths = lengths[active_mask]
    active_batch_size = active_values.shape[0]

    compact_positions = active_valid.long().cumsum(dim=1) - 1
    row_indices = torch.arange(
        active_batch_size,
        device=values.device,
    ).unsqueeze(1).expand(-1, seq_len)

    compact_values = values.new_zeros(active_batch_size, seq_len, values.shape[-1])
    compact_values[
        row_indices[active_valid],
        compact_positions[active_valid],
    ] = active_values[active_valid]

    packed_values = pack_padded_sequence(
        compact_values,
        active_lengths.to(device="cpu"),
        batch_first=True,
        enforce_sorted=False,
    )
    packed_outputs, _ = recurrent(packed_values)
    compact_outputs, _ = pad_packed_sequence(
        packed_outputs,
        batch_first=True,
        total_length=seq_len,
    )

    active_outputs = outputs.new_zeros(active_batch_size, seq_len, output_dim)
    active_outputs[active_valid] = compact_outputs[
        row_indices[active_valid],
        compact_positions[active_valid],
    ]
    outputs[active_mask] = active_outputs
    return outputs


def _run_masked_lstm(
    lstm: nn.LSTM,
    values: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    return _run_masked_recurrent(lstm, values, valid_mask)


class CrossAttentionBlock(nn.Module):
    """Update query tokens from context tokens with residual attention and FFN."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if context_valid is None:
            context_valid = torch.ones(
                context.shape[:2],
                dtype=torch.bool,
                device=context.device,
            )
        if context_valid.shape != context.shape[:2]:
            raise ValueError(
                f"context_valid shape {tuple(context_valid.shape)} does not match "
                f"context shape {tuple(context.shape[:2])}."
            )

        active = context_valid.any(dim=1)
        if not torch.any(active):
            return query

        active_query = query[active]
        attn_output, _ = self.attn(
            query=active_query,
            key=context[active],
            value=context[active],
            key_padding_mask=~context_valid[active],
            need_weights=False,
        )
        active_output = self.attn_norm(
            active_query + self.attn_dropout(attn_output)
        )
        active_output = self.ffn_norm(
            active_output + self.ffn_dropout(self.ffn(active_output))
        )

        if torch.all(active):
            return active_output
        output = query.clone()
        output[active] = active_output
        return output


class DinoFtCrossAttentionObsEncoder(ModuleAttrMixin):
    """Encode RGB and masked FT windows, then apply learned-query pooling.

    Input tensors follow the policy convention after time flattening:
      - RGB keys: (B, C, H, W)
      - ft_data: (B, K, D_ft)
      - ft_mask: (B, K), where True/1 means valid
      - low_dim keys: (B, D), projected after cross attention and not used as KV tokens

    By default, learned queries pool concatenated image and FT tokens. Optional
    image-to-FT cross attention can first update image tokens from valid FT tokens.
    """

    def __init__(
        self,
        shape_meta: dict,
        image_model_name: str = "facebook/dinov2-base",
        image_model: Optional[nn.Module] = None,
        image_hidden_dim: Optional[int] = None,
        image_num_prefix_tokens: Optional[int] = None,
        image_local_files_only: bool = False,
        image_freeze: bool = True,
        image_resize_shape: Optional[Union[int, Sequence[int]]] = (224, 224),
        image_crop_shape: Optional[Union[int, Sequence[int], Mapping]] = None,
        image_random_crop: bool = True,
        image_crop_keys: Optional[Sequence[str]] = None,
        image_input_range: str = "minus_one_one",
        image_imagenet_norm: bool = True,
        trust_remote_code: bool = False,
        interpolate_pos_encoding: bool = True,
        ft_key: str = "ft_data",
        ft_mask_key: str = "ft_mask",
        ft_input_dim: Optional[int] = None,
        ft_encoder_type: str = "lstm",
        ft_hidden_dim: int = 128,
        ft_num_layers: int = 1,
        ft_bidirectional: bool = False,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_queries: int = 1,
        dropout: float = 0.0,
        use_image_token_dropout: bool = False,
        image_token_dropout_prob: float = 0.0,
        image_token_dropout_scale: float = 0.0,
        image_token_dropout_mode: str = "modality",
        image_token_dropout_schedule: str = "constant",
        image_token_dropout_start_prob: Optional[float] = None,
        image_token_dropout_end_prob: Optional[float] = None,
        image_token_dropout_start_scale: Optional[float] = None,
        image_token_dropout_end_scale: Optional[float] = None,
        image_token_noise_start_std: float = 0.0,
        image_token_noise_end_std: Optional[float] = None,
        image_token_dropout_use_ft_gate: bool = False,
        image_token_dropout_ft_gate_min_ratio: float = 0.0,
        image_token_dropout_ft_gate_max_ratio: float = 1.0,
        image_token_dropout_min_gate: float = 0.0,
        use_ft_feature_concat: bool = False,
        ft_feature_pooling: str = "masked_mean",
        use_image_ft_cross_attention: bool = False,
        cross_attention_mode: Optional[str] = None,
        cross_attention_num_heads: Optional[int] = None,
        cross_attention_mlp_ratio: int = 4,
        lowdim_embed_dim: int = 128,
    ):
        super().__init__()

        self.shape_meta = shape_meta
        self.ft_key = ft_key
        self.ft_mask_key = ft_mask_key
        self.image_resize_shape = _to_2tuple(image_resize_shape)
        self.image_random_crop = bool(image_random_crop)
        if image_input_range not in {"zero_one", "minus_one_one"}:
            raise ValueError(
                f"Unsupported image_input_range={image_input_range!r}. "
                "Expected 'zero_one' or 'minus_one_one'."
            )
        self.image_input_range = image_input_range
        self.image_imagenet_norm = bool(image_imagenet_norm)
        self.interpolate_pos_encoding = bool(interpolate_pos_encoding)
        self.embed_dim = int(embed_dim)
        self.num_queries = int(num_queries)
        self.lowdim_embed_dim = int(lowdim_embed_dim)
        self.use_image_token_dropout = bool(use_image_token_dropout)
        self.image_token_dropout_prob = float(image_token_dropout_prob)
        self.image_token_dropout_scale = float(image_token_dropout_scale)
        self.image_token_dropout_mode = str(image_token_dropout_mode).lower()
        if self.image_token_dropout_mode not in {"modality", "token"}:
            raise ValueError(
                f"Unsupported image_token_dropout_mode={image_token_dropout_mode!r}. "
                "Expected 'modality' or 'token'."
            )
        if not 0.0 <= self.image_token_dropout_prob <= 1.0:
            raise ValueError(
                "image_token_dropout_prob must be in [0, 1], got "
                f"{self.image_token_dropout_prob}."
            )
        if not 0.0 <= self.image_token_dropout_scale <= 1.0:
            raise ValueError(
                "image_token_dropout_scale must be in [0, 1], got "
                f"{self.image_token_dropout_scale}."
            )
        self.image_token_dropout_schedule = str(image_token_dropout_schedule).lower()
        if self.image_token_dropout_schedule not in {"constant", "linear"}:
            raise ValueError(
                f"Unsupported image_token_dropout_schedule={image_token_dropout_schedule!r}. "
                "Expected 'constant' or 'linear'."
            )
        self.image_token_dropout_start_prob = (
            self.image_token_dropout_prob
            if image_token_dropout_start_prob is None
            else float(image_token_dropout_start_prob)
        )
        self.image_token_dropout_end_prob = (
            self.image_token_dropout_prob
            if image_token_dropout_end_prob is None
            else float(image_token_dropout_end_prob)
        )
        self.image_token_dropout_start_scale = (
            self.image_token_dropout_scale
            if image_token_dropout_start_scale is None
            else float(image_token_dropout_start_scale)
        )
        self.image_token_dropout_end_scale = (
            self.image_token_dropout_scale
            if image_token_dropout_end_scale is None
            else float(image_token_dropout_end_scale)
        )
        self.image_token_noise_start_std = float(image_token_noise_start_std)
        self.image_token_noise_end_std = (
            0.0 if image_token_noise_end_std is None else float(image_token_noise_end_std)
        )
        for name, value in (
            ("image_token_dropout_start_prob", self.image_token_dropout_start_prob),
            ("image_token_dropout_end_prob", self.image_token_dropout_end_prob),
            ("image_token_dropout_start_scale", self.image_token_dropout_start_scale),
            ("image_token_dropout_end_scale", self.image_token_dropout_end_scale),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        for name, value in (
            ("image_token_noise_start_std", self.image_token_noise_start_std),
            ("image_token_noise_end_std", self.image_token_noise_end_std),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        self.image_token_dropout_use_ft_gate = bool(image_token_dropout_use_ft_gate)
        self.image_token_dropout_ft_gate_min_ratio = float(
            image_token_dropout_ft_gate_min_ratio
        )
        self.image_token_dropout_ft_gate_max_ratio = float(
            image_token_dropout_ft_gate_max_ratio
        )
        self.image_token_dropout_min_gate = float(image_token_dropout_min_gate)
        if not 0.0 <= self.image_token_dropout_min_gate <= 1.0:
            raise ValueError(
                "image_token_dropout_min_gate must be in [0, 1], got "
                f"{self.image_token_dropout_min_gate}."
            )
        if self.image_token_dropout_ft_gate_max_ratio <= self.image_token_dropout_ft_gate_min_ratio:
            raise ValueError(
                "image_token_dropout_ft_gate_max_ratio must be greater than "
                "image_token_dropout_ft_gate_min_ratio."
            )
        self._image_token_dropout_progress = (
            1.0 if self.image_token_dropout_schedule == "constant" else 0.0
        )
        self._last_image_token_dropout_log = {}
        self.use_ft_feature_concat = bool(use_ft_feature_concat)
        self.ft_feature_pooling = str(ft_feature_pooling).lower()
        if self.ft_feature_pooling not in {"masked_mean"}:
            raise ValueError(
                f"Unsupported ft_feature_pooling={ft_feature_pooling!r}. "
                "Expected 'masked_mean'."
            )
        self.ft_encoder_type = str(ft_encoder_type).lower()
        if self.ft_encoder_type not in {"lstm", "gru", "mlp"}:
            raise ValueError(
                f"Unsupported ft_encoder_type={ft_encoder_type!r}. "
                "Expected 'lstm', 'gru', or 'mlp'."
            )
        if cross_attention_mode is None:
            cross_attention_mode = (
                "ft_to_image" if use_image_ft_cross_attention else "none"
            )
        self.cross_attention_mode = str(cross_attention_mode).lower()
        if self.cross_attention_mode == "image_to_ft":
            self.cross_attention_mode = "ft_to_image"
        valid_cross_attention_modes = {"none", "ft_to_image", "bidirectional"}
        if self.cross_attention_mode not in valid_cross_attention_modes:
            raise ValueError(
                f"Unsupported cross_attention_mode={cross_attention_mode!r}. "
                f"Expected one of {sorted(valid_cross_attention_modes)}."
            )
        self.use_image_ft_cross_attention = self.cross_attention_mode != "none"

        obs_shape_meta = shape_meta["obs"]
        self.rgb_keys = sorted(
            key for key, attr in obs_shape_meta.items() if attr.get("type") == "rgb"
        )
        self.low_dim_keys = sorted(
            key for key, attr in obs_shape_meta.items() if attr.get("type") == "low_dim"
        )
        ft_keys = [key for key, attr in obs_shape_meta.items() if attr.get("type") == "ft"]
        if len(ft_keys) != 1:
            raise ValueError(f"Expected exactly one type='ft' obs key, got {ft_keys}.")
        if self.ft_key not in ft_keys:
            raise ValueError(f"ft_key={self.ft_key!r} is not declared as type='ft'.")
        if len(self.rgb_keys) == 0:
            raise ValueError("At least one RGB obs key is required for DINO image encoding.")
        if self.num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {self.num_queries}.")

        self.key_shape_map = {
            key: tuple(attr["shape"])
            for key, attr in obs_shape_meta.items()
        }
        self.image_crop_shape_map = _to_key_2tuple_map(
            image_crop_shape,
            self.rgb_keys,
            "image_crop_shape",
        )
        if image_crop_keys is not None:
            image_crop_keys = set(image_crop_keys)
            unknown_keys = image_crop_keys.difference(self.rgb_keys)
            if len(unknown_keys) > 0:
                raise ValueError(
                    f"image_crop_keys has unknown RGB keys {sorted(unknown_keys)}. "
                    f"Expected a subset of {self.rgb_keys}."
                )
            self.image_crop_shape_map = {
                key: crop_shape if key in image_crop_keys else None
                for key, crop_shape in self.image_crop_shape_map.items()
            }
        for key, crop_shape in self.image_crop_shape_map.items():
            if crop_shape is None:
                continue
            _, input_h, input_w = self.key_shape_map[key]
            image_h, image_w = (
                self.image_resize_shape
                if self.image_resize_shape is not None
                else (input_h, input_w)
            )
            if crop_shape[0] > image_h or crop_shape[1] > image_w:
                raise ValueError(
                    f"image_crop_shape for {key!r}={crop_shape} is larger than "
                    f"the pre-crop image shape {(image_h, image_w)}."
                )
        ft_shape = self.key_shape_map[self.ft_key]
        if len(ft_shape) != 2:
            raise ValueError(f"FT obs {self.ft_key!r} must have shape [K, D], got {ft_shape}.")
        inferred_ft_dim = int(ft_shape[-1])
        if ft_input_dim is None:
            ft_input_dim = inferred_ft_dim
        if int(ft_input_dim) != inferred_ft_dim:
            raise ValueError(
                f"ft_input_dim={ft_input_dim} does not match shape_meta dim {inferred_ft_dim}."
            )

        if image_model is None:
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise ImportError(
                    "DinoFtCrossAttentionObsEncoder requires transformers when "
                    "image_model is not provided. Install the version pinned in "
                    "requirements/uv-common-py310-lerobot.txt."
                ) from exc
            image_model = AutoModel.from_pretrained(
                image_model_name,
                trust_remote_code=trust_remote_code,
                local_files_only=bool(image_local_files_only),
            )
        self.image_model = image_model

        model_config = getattr(self.image_model, "config", None)
        if image_hidden_dim is None:
            image_hidden_dim = getattr(model_config, "hidden_size", None)
        if image_hidden_dim is None:
            raise AttributeError(
                "Cannot infer image hidden size. Provide image_hidden_dim or an "
                "image_model with config.hidden_size."
            )
        if image_num_prefix_tokens is None:
            num_register_tokens = int(
                getattr(model_config, "num_register_tokens", 0)
            )
            image_num_prefix_tokens = 1 + num_register_tokens
        if int(image_num_prefix_tokens) < 0:
            raise ValueError(
                f"image_num_prefix_tokens must be non-negative, got {image_num_prefix_tokens}."
            )
        self.image_num_prefix_tokens = int(image_num_prefix_tokens)

        if image_freeze:
            self.image_model.eval()
            self.image_model.requires_grad_(False)

        if int(ft_num_layers) <= 0:
            raise ValueError(f"ft_num_layers must be positive, got {ft_num_layers}.")
        ft_num_directions = 2 if ft_bidirectional else 1
        if self.ft_encoder_type in {"lstm", "gru"}:
            recurrent_cls = nn.LSTM if self.ft_encoder_type == "lstm" else nn.GRU
            ft_recurrent = recurrent_cls(
                input_size=int(ft_input_dim),
                hidden_size=int(ft_hidden_dim),
                num_layers=int(ft_num_layers),
                batch_first=True,
                bidirectional=bool(ft_bidirectional),
                dropout=float(dropout) if int(ft_num_layers) > 1 else 0.0,
            )
            self.ft_lstm = ft_recurrent if self.ft_encoder_type == "lstm" else None
            self.ft_gru = ft_recurrent if self.ft_encoder_type == "gru" else None
            self.ft_mlp = None
            ft_output_dim = int(ft_hidden_dim) * ft_num_directions
        else:
            if bool(ft_bidirectional):
                raise ValueError(
                    "ft_bidirectional is only supported for recurrent FT encoders."
                )
            ft_layers = []
            in_dim = int(ft_input_dim)
            for _ in range(int(ft_num_layers)):
                ft_layers.extend(
                    [
                        nn.Linear(in_dim, int(ft_hidden_dim)),
                        nn.LayerNorm(int(ft_hidden_dim)),
                        nn.SiLU(),
                    ]
                )
                if float(dropout) > 0:
                    ft_layers.append(nn.Dropout(float(dropout)))
                in_dim = int(ft_hidden_dim)
            self.ft_mlp = nn.Sequential(*ft_layers)
            self.ft_lstm = None
            self.ft_gru = None
            ft_output_dim = int(ft_hidden_dim)

        self.image_proj = nn.Linear(int(image_hidden_dim), self.embed_dim)
        self.camera_embedding = nn.Embedding(len(self.rgb_keys), self.embed_dim)
        self.ft_proj = nn.Linear(ft_output_dim, self.embed_dim)
        self.ft_modality_embedding = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        self.ft_temporal_embedding = nn.Parameter(
            torch.empty(1, int(ft_shape[0]), self.embed_dim)
        )
        self.ft_norm = nn.LayerNorm(self.embed_dim)
        nn.init.normal_(self.ft_modality_embedding, std=0.02)
        nn.init.normal_(self.ft_temporal_embedding, std=0.02)
        self.query = nn.Parameter(torch.empty(self.num_queries, self.embed_dim))
        nn.init.normal_(self.query, std=0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.pool_attn_dropout = nn.Dropout(float(dropout))
        self.attn_norm = nn.LayerNorm(self.embed_dim)
        self.pool_ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 4),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.embed_dim * 4, self.embed_dim),
        )
        self.pool_ffn_dropout = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(self.embed_dim)
        if self.cross_attention_mode != "none":
            if cross_attention_num_heads is None:
                cross_attention_num_heads = int(num_heads)
            self.image_ft_cross_attention = CrossAttentionBlock(
                embed_dim=self.embed_dim,
                num_heads=int(cross_attention_num_heads),
                dropout=float(dropout),
                mlp_ratio=int(cross_attention_mlp_ratio),
            )
        else:
            self.image_ft_cross_attention = None
        if self.cross_attention_mode == "bidirectional":
            self.ft_image_cross_attention = CrossAttentionBlock(
                embed_dim=self.embed_dim,
                num_heads=int(cross_attention_num_heads),
                dropout=float(dropout),
                mlp_ratio=int(cross_attention_mlp_ratio),
            )
        else:
            self.ft_image_cross_attention = None
        if self.use_ft_feature_concat:
            self.ft_feature_norm = nn.LayerNorm(self.embed_dim)
        else:
            self.ft_feature_norm = None

        lowdim_dim = 0
        for key in self.low_dim_keys:
            key_dim = 1
            for size in self.key_shape_map[key]:
                key_dim *= int(size)
            lowdim_dim += key_dim
        self.lowdim_dim = lowdim_dim
        output_dim = self.embed_dim * self.num_queries
        if self.use_ft_feature_concat:
            output_dim += self.embed_dim
        if lowdim_dim > 0 and self.lowdim_embed_dim > 0:
            self.lowdim_proj = nn.Sequential(
                nn.Linear(lowdim_dim, self.lowdim_embed_dim),
                nn.LayerNorm(self.lowdim_embed_dim),
                nn.SiLU(),
            )
            self._output_dim = output_dim + self.lowdim_embed_dim
        else:
            self.lowdim_proj = None
            self._output_dim = output_dim

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.image_model.parameters()):
            self.image_model.eval()
        return self

    def _preprocess_image(self, key: str, image: torch.Tensor) -> torch.Tensor:
        if self.image_input_range == "minus_one_one":
            image = (image + 1.0) * 0.5
        image = image.clamp(0.0, 1.0)
        if self.image_resize_shape is not None:
            image = F.interpolate(
                image,
                size=self.image_resize_shape,
                mode="bilinear",
                align_corners=False,
            )
        crop_shape = self.image_crop_shape_map[key]
        if crop_shape is not None:
            if self.training and self.image_random_crop:
                image = _batched_random_crop(image, crop_shape)
            else:
                image = _batched_center_crop(image, crop_shape)
        if self.image_imagenet_norm:
            image = (image - self.image_mean.to(dtype=image.dtype)) / self.image_std.to(dtype=image.dtype)
        return image

    def _encode_image_tokens(self, obs_dict) -> torch.Tensor:
        image_tokens = []
        for cam_idx, key in enumerate(self.rgb_keys):
            image = obs_dict[key]
            expected_shape = self.key_shape_map[key]
            if tuple(image.shape[1:]) != expected_shape:
                raise AssertionError(
                    f"RGB obs {key!r} shape mismatch, expected {expected_shape}, got {tuple(image.shape[1:])}."
                )
            image = self._preprocess_image(key, image)
            kwargs = {"pixel_values": image}
            if self.interpolate_pos_encoding:
                kwargs["interpolate_pos_encoding"] = True
            try:
                outputs = self.image_model(**kwargs)
            except TypeError:
                kwargs.pop("interpolate_pos_encoding", None)
                outputs = self.image_model(**kwargs)

            tokens = outputs.last_hidden_state
            if tokens.shape[1] <= self.image_num_prefix_tokens:
                raise ValueError(
                    f"Image model returned {tokens.shape[1]} tokens, which is not "
                    f"greater than image_num_prefix_tokens={self.image_num_prefix_tokens}."
                )
            tokens = tokens[:, self.image_num_prefix_tokens :, :]
            tokens = self.image_proj(tokens)
            cam_embed = self.camera_embedding.weight[cam_idx].view(1, 1, -1)
            image_tokens.append(tokens + cam_embed)

        return torch.cat(image_tokens, dim=1)

    def set_image_token_dropout_progress(self, progress: float):
        self._image_token_dropout_progress = float(max(0.0, min(1.0, progress)))

    def get_image_token_dropout_log(self) -> dict:
        return dict(self._last_image_token_dropout_log)

    def _current_image_token_corruption_values(self) -> tuple[float, float, float]:
        if self.image_token_dropout_schedule == "constant":
            return (
                self.image_token_dropout_prob,
                self.image_token_dropout_scale,
                self.image_token_noise_start_std,
            )

        progress = self._image_token_dropout_progress
        prob = (
            self.image_token_dropout_start_prob
            + (self.image_token_dropout_end_prob - self.image_token_dropout_start_prob)
            * progress
        )
        scale = (
            self.image_token_dropout_start_scale
            + (self.image_token_dropout_end_scale - self.image_token_dropout_start_scale)
            * progress
        )
        noise_std = (
            self.image_token_noise_start_std
            + (self.image_token_noise_end_std - self.image_token_noise_start_std)
            * progress
        )
        return prob, scale, noise_std

    def _image_token_ft_gate(
        self,
        image_tokens: torch.Tensor,
        ft_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.image_token_dropout_use_ft_gate or ft_valid is None:
            return torch.ones(
                image_tokens.shape[0],
                dtype=image_tokens.dtype,
                device=image_tokens.device,
            )
        ft_ratio = ft_valid.to(dtype=image_tokens.dtype).mean(dim=1)
        gate = (
            ft_ratio - self.image_token_dropout_ft_gate_min_ratio
        ) / (
            self.image_token_dropout_ft_gate_max_ratio
            - self.image_token_dropout_ft_gate_min_ratio
        )
        gate = gate.clamp(0.0, 1.0)
        if self.image_token_dropout_min_gate > 0.0:
            gate = self.image_token_dropout_min_gate + (
                1.0 - self.image_token_dropout_min_gate
            ) * gate
        return gate

    def _apply_image_token_dropout(
        self,
        image_tokens: torch.Tensor,
        ft_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._last_image_token_dropout_log = {}
        if (
            not self.training
            or not self.use_image_token_dropout
        ):
            return image_tokens
        prob, scale, noise_std = self._current_image_token_corruption_values()
        if prob <= 0.0 and noise_std <= 0.0:
            return image_tokens

        ft_gate = self._image_token_ft_gate(image_tokens, ft_valid)
        gate_shape = (image_tokens.shape[0], 1, 1)
        gate = ft_gate.view(*gate_shape)
        output = image_tokens
        drop_mask_mean = 0.0

        if prob > 0.0:
            if self.image_token_dropout_mode == "token":
                random_shape = (
                    image_tokens.shape[0],
                    image_tokens.shape[1],
                    1,
                )
            else:
                random_shape = gate_shape
            actual_prob = (float(prob) * gate).clamp(0.0, 1.0)
            random_values = torch.rand(
                random_shape,
                device=image_tokens.device,
                dtype=image_tokens.dtype,
            )
            drop_mask = random_values < actual_prob
            gated_scale = 1.0 - gate * (1.0 - float(scale))
            token_scale = torch.where(
                drop_mask,
                gated_scale.expand_as(drop_mask).to(dtype=image_tokens.dtype),
                torch.ones_like(drop_mask, dtype=image_tokens.dtype),
            )
            output = output * token_scale
            drop_mask_mean = float(drop_mask.to(dtype=torch.float32).mean().item())

        if noise_std > 0.0:
            output = output + torch.randn_like(output) * float(noise_std) * gate

        self._last_image_token_dropout_log = {
            "progress": float(self._image_token_dropout_progress),
            "prob": float(prob),
            "scale": float(scale),
            "noise_std": float(noise_std),
            "ft_gate_mean": float(ft_gate.mean().item()),
            "drop_mask_mean": drop_mask_mean,
        }
        return output

    def _encode_ft_tokens(self, obs_dict) -> tuple[torch.Tensor, torch.Tensor]:
        ft = obs_dict[self.ft_key]
        if tuple(ft.shape[1:]) != self.key_shape_map[self.ft_key]:
            raise AssertionError(
                f"FT obs {self.ft_key!r} shape mismatch, expected {self.key_shape_map[self.ft_key]}, "
                f"got {tuple(ft.shape[1:])}."
            )
        ft = ft.to(dtype=self.dtype)

        if self.ft_mask_key in obs_dict:
            ft_valid = obs_dict[self.ft_mask_key].to(device=ft.device)
            ft_valid = ft_valid > 0.5 if ft_valid.dtype != torch.bool else ft_valid
        else:
            ft_valid = torch.ones(ft.shape[:2], dtype=torch.bool, device=ft.device)
        if tuple(ft_valid.shape) != tuple(ft.shape[:2]):
            raise AssertionError(
                f"FT mask {self.ft_mask_key!r} shape mismatch, expected {tuple(ft.shape[:2])}, "
                f"got {tuple(ft_valid.shape)}."
            )

        if self.ft_encoder_type in {"lstm", "gru"}:
            ft_recurrent = (
                self.ft_lstm if self.ft_encoder_type == "lstm" else self.ft_gru
            )
            ft_tokens = _run_masked_recurrent(ft_recurrent, ft, ft_valid)
        else:
            masked_ft = ft.masked_fill(~ft_valid.unsqueeze(-1), 0)
            ft_tokens = self.ft_mlp(masked_ft)
        ft_tokens = self.ft_proj(ft_tokens)
        ft_tokens = (
            ft_tokens
            + self.ft_modality_embedding
            + self.ft_temporal_embedding[:, : ft.shape[1]]
        )
        ft_tokens = self.ft_norm(ft_tokens)
        ft_tokens = ft_tokens.masked_fill(~ft_valid.unsqueeze(-1), 0)
        return ft_tokens, ft_valid

    def _pool_ft_feature(
        self,
        ft_tokens: torch.Tensor,
        ft_valid: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.use_ft_feature_concat:
            return None
        weights = ft_valid.to(dtype=ft_tokens.dtype).unsqueeze(-1)
        summed = (ft_tokens * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        ft_feature = summed / denom
        return self.ft_feature_norm(ft_feature)

    def _encode_lowdim_feature(self, obs_dict) -> Optional[torch.Tensor]:
        if self.lowdim_proj is None:
            return None
        lowdim_values = []
        for key in self.low_dim_keys:
            value = obs_dict[key]
            if tuple(value.shape[1:]) != self.key_shape_map[key]:
                raise AssertionError(
                    f"Lowdim obs {key!r} shape mismatch, expected {self.key_shape_map[key]}, "
                    f"got {tuple(value.shape[1:])}."
                )
            lowdim_values.append(value.reshape(value.shape[0], -1))
        lowdim = torch.cat(lowdim_values, dim=-1).to(dtype=self.dtype)
        return self.lowdim_proj(lowdim)

    def forward(self, obs_dict):
        image_tokens = self._encode_image_tokens(obs_dict)
        ft_tokens, ft_valid = self._encode_ft_tokens(obs_dict)
        image_tokens = self._apply_image_token_dropout(image_tokens, ft_valid=ft_valid)
        image_valid = torch.ones(
            image_tokens.shape[:2],
            dtype=torch.bool,
            device=image_tokens.device,
        )
        ft_feature = self._pool_ft_feature(ft_tokens, ft_valid)

        if self.cross_attention_mode == "ft_to_image":
            image_tokens = self.image_ft_cross_attention(
                query=image_tokens,
                context=ft_tokens,
                context_valid=ft_valid,
            )
        elif self.cross_attention_mode == "bidirectional":
            original_image_tokens = image_tokens
            original_ft_tokens = ft_tokens
            image_tokens = self.image_ft_cross_attention(
                query=original_image_tokens,
                context=original_ft_tokens,
                context_valid=ft_valid,
            )
            ft_tokens = self.ft_image_cross_attention(
                query=original_ft_tokens,
                context=original_image_tokens,
                context_valid=image_valid,
            )
            ft_tokens = ft_tokens.masked_fill(~ft_valid.unsqueeze(-1), 0)

        tokens = torch.cat([image_tokens, ft_tokens], dim=1)
        key_valid = torch.cat([image_valid, ft_valid], dim=1)
        key_padding_mask = ~key_valid
        all_masked = key_padding_mask.all(dim=1)
        if torch.any(all_masked):
            key_padding_mask[all_masked, 0] = False

        batch_size = tokens.shape[0]
        query = self.query.unsqueeze(0).expand(batch_size, -1, -1)
        attn_out, _ = self.cross_attn(
            query=query,
            key=tokens,
            value=tokens,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        fused = self.attn_norm(query + self.pool_attn_dropout(attn_out))
        fused = self.out_norm(
            fused + self.pool_ffn_dropout(self.pool_ffn(fused))
        )
        fused = fused.reshape(batch_size, -1)

        lowdim_feature = self._encode_lowdim_feature(obs_dict)
        if ft_feature is not None:
            fused = torch.cat([fused, ft_feature], dim=-1)
        if lowdim_feature is not None:
            fused = torch.cat([fused, lowdim_feature], dim=-1)
        return fused

    @torch.no_grad()
    def output_shape(self):
        return (self._output_dim,)
