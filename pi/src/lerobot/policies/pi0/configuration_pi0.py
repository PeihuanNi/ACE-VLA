#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi0")
@dataclass
class PI0Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"
    attn_implementation: str = "eager"

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Token selection / pruning (optional, inference-time)
    token_selection_enabled: bool = False

    # ACE scoring (open-source build keeps only the main method).
    grad_score_method: str = "ace"
    score_attn_source: str = "action_vision"
    ace_denoise_step: int = 5
    ace_use_residual: bool = True
    ace_action_start: int = 5
    ace_action_end: int = 9
    ace_variant: str = "abs_heads"
    ace_objective: str = "action_sample_L1"
    ace_plot_actions_l1: bool = False
    ace_parallel_vit_streams: bool = True

    # Pruning budget (fixed: accel dynamic pruning)
    dynamic_prune_mode: str = "accel"
    min_kept_tokens: int = 64
    max_kept_tokens: int = 64
    l1_ema_alpha: float = 0.7  # EMA smoothing factor for acceleration tracking

    # Global Active Token Pool
    discard_prev_kept_ratio: float = 0.5
    discard_mode: str = "middle"
    reset_discard_pool_on_gripper_close: bool = True
    gripper_close_threshold: float = 0.0

    region_patch_size: int = 1
    token_prune_enabled: bool = False

    # Eval Interval
    region_eval_interval: int = 3

    # Overlay / Visualization
    overlay_enabled: bool = True
    overlay_mode: str = "heatmap"
    overlay_topk: int = 16
    overlay_score_threshold: float = 0.0
    overlay_show_scores: bool = False
    overlay_show_ids: bool = False
    score_debug_heatmap: bool = False
    token_selection_trace: bool = False

    # Logging / Debug
    rollout_dir: str | None = None
    local_log_dir: str | None = None
    run_id_note: str = ""
    use_wandb: bool = False
    wandb_entity: str | None = None
    wandb_project: str | None = None
    seed: int | None = None

    # Action decoding options
    use_l1_regression: bool = False
    use_diffusion: bool = True

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )

    empty_cameras: int = 0

    # Normalization
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Training settings
    gradient_checkpointing: bool = False
    compile_model: bool = False
    compile_mode: str = "max-autotune"
    device: str | None = None

    # Optimizer settings
    optimizer_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    tokenizer_max_length: int = 48

    @classmethod
    def _migrate_pretrained_config_dict(cls, config: dict[str, Any]) -> dict[str, Any]:
        migrated = dict(config)
        # Migrate old field names
        aliases = {
            "interp_denoise_step": "ace_denoise_step",
            "interp_use_residual": "ace_use_residual",
            "interp_action_start": "ace_action_start",
            "interp_action_end": "ace_action_end",
            "interp_variant": "ace_variant",
            "interp_objective": "ace_objective",
            "interp_plot_actions_l1": "ace_plot_actions_l1",
        }
        for old_key, new_key in aliases.items():
            if old_key in migrated and new_key not in migrated:
                migrated[new_key] = migrated[old_key]
            migrated.pop(old_key, None)
        # Migrate old grad_score_method
        if migrated.get("grad_score_method") == "transformer_interpretability":
            migrated["grad_score_method"] = "ace"
        # Drop non-main-method legacy knobs while preserving the main ACE fields.
        for key in [
            "prune_ratio", "attn_num_layers", "attn_num_denoise_steps", "attn_score_beta",
            "grad_action_agg", "grad_region_ema", "grad_keep_prev",
            "l1_dynamic_prune_threshold", "ema_direction",
        ]:
            migrated.pop(key, None)
        return migrated

    def __post_init__(self):
        super().__post_init__()

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        valid_attn_implementations = {"eager", "sdpa", "flash_attention_2"}
        if self.attn_implementation not in valid_attn_implementations:
            raise ValueError(f"Invalid attn_implementation: {self.attn_implementation}")

        if self.token_selection_enabled:
            aliases = {
                "transformer_interpretability": "ace",
                "transformer-interpretability": "ace",
                "abs": "abs_heads",
            }
            self.grad_score_method = aliases.get(self.grad_score_method, self.grad_score_method)
            self.ace_variant = aliases.get(self.ace_variant, self.ace_variant)
            if self.grad_score_method != "ace":
                raise ValueError("This ACE-VLA release only supports grad_score_method='ace'")
            if self.score_attn_source != "action_vision":
                raise ValueError("This ACE-VLA release only supports score_attn_source='action_vision'")
            if self.ace_variant != "abs_heads":
                raise ValueError("This ACE-VLA release only supports ace_variant='abs_heads'")
            if self.ace_objective != "action_sample_L1":
                raise ValueError("This ACE-VLA release only supports ace_objective='action_sample_L1'")
            if self.dynamic_prune_mode != "accel":
                raise ValueError("This ACE-VLA release only supports dynamic_prune_mode='accel'")
            if self.discard_mode != "middle":
                raise ValueError("This ACE-VLA release only supports discard_mode='middle'")
            valid_overlay_modes = {"heatmap", "heatmap_topk", "label"}
            if self.overlay_mode not in valid_overlay_modes:
                raise ValueError(f"Invalid overlay_mode: {self.overlay_mode}")
            if self.overlay_topk < 0:
                raise ValueError("overlay_topk must be >= 0")
            if not 0.0 <= self.overlay_score_threshold <= 1.0:
                raise ValueError("overlay_score_threshold must be in [0, 1]")
            if self.region_patch_size <= 0:
                raise ValueError("region_patch_size must be > 0")

    def validate_features(self) -> None:
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),
            )
            self.input_features[key] = empty_camera

        if "observation.state" not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),
            )
            self.input_features["observation.state"] = state_feature

        if "action" not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),
            )
            self.output_features["action"] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
