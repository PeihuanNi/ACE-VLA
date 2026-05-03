"""ACE config helpers shared by eval and standalone runtime code."""

from __future__ import annotations

from typing import Any


ACE_SCORE_METHOD = "ace"

# Field name mapping: new name -> legacy name (for backward compatibility)
ACE_CONFIG_FIELD_ALIASES = {
    "ace_enabled": "token_selection_enabled",
    "ace_prune_enabled": "token_prune_enabled",
    "ace_eval_interval": "region_eval_interval",
    "ace_min_kept_tokens": "min_kept_tokens",
    "ace_max_kept_tokens": "max_kept_tokens",
    "ace_discard_prev_kept_ratio": "discard_prev_kept_ratio",
    "ace_debug_heatmap": "score_debug_heatmap",
}

ACE_CONFIG_DEFAULTS = {
    "ace_enabled": False,
    "ace_variant": "abs_heads",
    "ace_action_mode": "second_half",
    "ace_action_start": 0,
    "ace_action_end": -1,
    "ace_prune_enabled": True,
    "ace_prune_upper_vision_model": True,
    "ace_eval_interval": 3,
    "ace_min_kept_tokens": 64,
    "ace_max_kept_tokens": 64,
    "ace_dynamic_prune_mode": "accel",
    "ace_l1_ema_alpha": 0.7,
    "ace_discard_prev_kept_ratio": 0.5,
    "ace_reset_discard_pool_on_gripper_close": True,
    "ace_gripper_close_threshold": 0.0,
    "ace_debug_heatmap": False,
}

ACE_RUNTIME_FIELDS = (
    *ACE_CONFIG_FIELD_ALIASES.keys(),
    "ace_variant",
    "ace_action_mode",
    "ace_action_start",
    "ace_action_end",
    "ace_dynamic_prune_mode",
    "ace_l1_ema_alpha",
    "ace_reset_discard_pool_on_gripper_close",
    "ace_gripper_close_threshold",
    "ace_prune_upper_vision_model",
    "region_patch_size",
    "overlay_mode",
    "overlay_show_scores",
    "overlay_show_ids",
)


def get_ace_config_value(cfg: Any, field_name: str) -> Any:
    legacy_field_name = ACE_CONFIG_FIELD_ALIASES.get(field_name)
    if hasattr(cfg, field_name):
        value = getattr(cfg, field_name)
    elif legacy_field_name is not None and hasattr(cfg, legacy_field_name):
        value = getattr(cfg, legacy_field_name)
    else:
        value = ACE_CONFIG_DEFAULTS.get(field_name)
    return value


def sync_ace_config(cfg: Any) -> Any:
    for field_name, legacy_field_name in ACE_CONFIG_FIELD_ALIASES.items():
        value = get_ace_config_value(cfg, field_name)
        setattr(cfg, field_name, value)
        setattr(cfg, legacy_field_name, value)
    return cfg


def ace_is_enabled(cfg: Any) -> bool:
    sync_ace_config(cfg)
    return bool(getattr(cfg, "ace_enabled", False))


def validate_ace_settings(cfg: Any) -> None:
    sync_ace_config(cfg)

    assert cfg.ace_variant == "abs_heads", (
        f"Only ace_variant='abs_heads' is supported, got: {cfg.ace_variant}"
    )
    assert cfg.ace_action_mode in {"all", "second_half", "custom"}, (
        f"Invalid ace_action_mode: {cfg.ace_action_mode}"
    )
    assert cfg.ace_action_start >= 0, "ace_action_start must be >= 0"
    assert cfg.ace_action_end >= -1, "ace_action_end must be >= -1"
    assert cfg.overlay_mode in {"heatmap", "heatmap_plain", "label"}, f"Invalid overlay_mode: {cfg.overlay_mode}"
    assert cfg.ace_dynamic_prune_mode == "accel", (
        f"Only ace_dynamic_prune_mode='accel' is supported, got: {cfg.ace_dynamic_prune_mode}"
    )
    assert cfg.region_patch_size >= 1, "region_patch_size must be >= 1"
    assert cfg.ace_eval_interval >= 1, "ace_eval_interval must be >= 1"
    assert isinstance(cfg.ace_prune_upper_vision_model, bool), "ace_prune_upper_vision_model must be bool"
    assert 0.0 <= cfg.ace_discard_prev_kept_ratio <= 1.0, "ace_discard_prev_kept_ratio must be in [0, 1]"
    assert cfg.ace_min_kept_tokens >= 0, "ace_min_kept_tokens must be >= 0"
    assert cfg.ace_max_kept_tokens >= cfg.ace_min_kept_tokens, (
        "ace_max_kept_tokens must be >= ace_min_kept_tokens"
    )
    if getattr(cfg, "use_vla_cache", False):
        assert not ace_is_enabled(cfg), (
            "use_vla_cache and ace_enabled are mutually exclusive; both reuse the same overlay state."
        )


def apply_ace_runtime_fields(target_cfg: Any, source_cfg: Any) -> None:
    sync_ace_config(source_cfg)
    for field_name in ACE_RUNTIME_FIELDS:
        if hasattr(source_cfg, field_name):
            setattr(target_cfg, field_name, getattr(source_cfg, field_name))
    sync_ace_config(target_cfg)
