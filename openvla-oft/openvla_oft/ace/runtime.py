"""Standalone ACE runtime for loading a policy and querying actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import time

from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model, set_seed_everywhere

from .config import sync_ace_config, validate_ace_settings


def _normalize_pruning_algorithm(value: str) -> str:
    normalized = str(value).lower()
    if normalized not in {"none", "ace", "vla_cache"}:
        raise ValueError(f"Unsupported pruning_algorithm: {value}")
    return normalized


def _resolve_unnorm_key(cfg: Any, model: Any) -> None:
    unnorm_key = cfg.unnorm_key
    if not unnorm_key:
        unnorm_key = "bridge_orig" if "bridge_orig" in model.norm_stats else next(iter(model.norm_stats.keys()))
    if unnorm_key not in model.norm_stats and f"{unnorm_key}_no_noops" in model.norm_stats:
        unnorm_key = f"{unnorm_key}_no_noops"
    if unnorm_key not in model.norm_stats:
        raise ValueError(
            f"Action un-norm key {unnorm_key} not found in model norm stats: {list(model.norm_stats.keys())}"
        )
    cfg.unnorm_key = unnorm_key


@dataclass
class ACEPolicyConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: Union[str, Path] = ""

    use_l1_regression: bool = True
    use_diffusion: bool = False
    num_diffusion_steps_train: int = 50
    num_diffusion_steps_inference: int = 50
    use_film: bool = False
    num_images_in_input: int = 1
    use_proprio: bool = True
    proprio_dim: int = 8

    center_crop: bool = True
    lora_rank: int = 32
    unnorm_key: Union[str, Path] = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False

    pruning_algorithm: str = "none"
    use_vla_cache: bool = False
    vla_cache_all_layers: bool = False
    vla_cache_runtime_log: bool = False
    vla_cache_similarity_threshold: float = 0.996
    vla_cache_static_top_k: int = 200
    vla_cache_task_relevant_top_k: int = 100
    vla_cache_attention_layer: int = 15
    vla_cache_patch_size: int = 14

    ace_enabled: bool = True
    ace_score_method: str = "ace"
    ace_backprop_mode: str = "last_layer"
    ace_variant: str = "abs_heads"
    ace_action_mode: str = "second_half"
    ace_action_start: int = 0
    ace_action_end: int = -1
    ace_region_mass: float = 0.7
    ace_region_ema: float = 0.0
    ace_keep_prev: bool = False
    region_patch_size: int = 1
    ace_prune_enabled: bool = True
    ace_prune_upper_vision_model: bool = True
    ace_eval_interval: int = 3
    ace_min_kept_tokens: int = 64
    ace_max_kept_tokens: int = 64
    ace_dynamic_prune_mode: str = "accel"
    ace_prune_ratio: int = 64
    ace_l1_dynamic_prune_threshold: float = 8.0
    ace_l1_ema_alpha: float = 0.7
    ace_ema_direction: str = "normal"
    ace_discard_prev_kept_ratio: float = 0.5
    ace_discard_mode: str = "middle"
    ace_reset_discard_pool_on_gripper_close: bool = True
    ace_gripper_close_threshold: float = 0.0
    overlay_mode: str = "heatmap"
    overlay_show_scores: bool = False
    overlay_show_ids: bool = False
    ace_debug_heatmap: bool = False

    compile_model: bool = False
    compile_mode: str = "max-autotune"

    seed: int = 7


class ACEPolicyRunner:
    """Persistent runtime for ACE inference across consecutive frames."""

    def __init__(self, cfg: ACEPolicyConfig) -> None:
        cfg.pruning_algorithm = _normalize_pruning_algorithm(cfg.pruning_algorithm)
        if cfg.pruning_algorithm == "ace":
            cfg.ace_enabled = True
            cfg.use_vla_cache = False
        elif cfg.pruning_algorithm == "vla_cache":
            cfg.ace_enabled = False
            cfg.use_vla_cache = True
        else:
            cfg.ace_enabled = False
            cfg.use_vla_cache = False

        sync_ace_config(cfg)
        validate_ace_settings(cfg)
        set_seed_everywhere(cfg.seed)

        self.cfg = cfg
        self.model = get_model(cfg)
        self.resize_size = get_image_resize_size(cfg)

        self.proprio_projector = None
        if cfg.use_proprio:
            self.proprio_projector = get_proprio_projector(cfg, self.model.llm_dim, proprio_dim=cfg.proprio_dim)

        self.action_head = None
        if cfg.use_l1_regression or cfg.use_diffusion:
            self.action_head = get_action_head(cfg, self.model.llm_dim)

        self.noisy_action_projector = None
        if cfg.use_diffusion:
            self.noisy_action_projector = get_noisy_action_projector(cfg, self.model.llm_dim)

        self.processor = get_processor(cfg) if cfg.model_family == "openvla" else None
        _resolve_unnorm_key(cfg, self.model)
        self.reset()

    def reset(self) -> None:
        """Reset cross-frame ACE/VLA-Cache state at episode boundaries."""
        if hasattr(self.model, "reset_token_selection_state"):
            self.model.reset_token_selection_state()
        if hasattr(self.model, "_vla_cache_runtime_state"):
            self.model._vla_cache_runtime_state = None

    def _infer_frame_mode(self, token_state: Any | None = None) -> str:
        if self.cfg.use_vla_cache:
            return "vla_cache"
        if not self.cfg.ace_enabled:
            return "baseline"

        if token_state is None:
            token_state = getattr(self.model, "_token_selection_state", None)
        frame_idx = int(getattr(token_state, "frame_idx", 0)) if token_state is not None else 0
        eval_interval = max(int(getattr(self.cfg, "ace_eval_interval", 1)), 1)
        eval_frame = bool(getattr(self.cfg, "ace_debug_heatmap", False)) or (frame_idx % eval_interval == 0)

        if eval_frame:
            return "scoring_frame"
        if bool(getattr(self.cfg, "ace_prune_enabled", False)):
            return "pruned_frame"
        return "token_selection_unpruned"

    def get_frame_selection_status(self) -> dict[str, Any]:
        """Return ACE frame-selection status for the next inference call."""
        token_state = getattr(self.model, "_token_selection_state", None)
        frame_idx = int(getattr(token_state, "frame_idx", 0)) if token_state is not None else 0
        eval_interval = max(int(getattr(self.cfg, "ace_eval_interval", 1)), 1)

        return {
            "pruning_algorithm": self.cfg.pruning_algorithm,
            "ace_enabled": bool(self.cfg.ace_enabled),
            "ace_prune_enabled": bool(self.cfg.ace_prune_enabled),
            "ace_eval_interval": eval_interval,
            "frame_idx": frame_idx,
            "next_frame_mode": self._infer_frame_mode(token_state),
            "prune_switch_implemented": bool(self.cfg.ace_enabled and eval_interval >= 1),
        }

    def build_observation(
        self,
        image: np.ndarray,
        *,
        wrist_images: Optional[Sequence[np.ndarray]] = None,
        state: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> dict[str, Any]:
        observation: dict[str, Any] = {
            "full_image": resize_image_for_policy(image, self.resize_size),
        }
        if wrist_images:
            for idx, wrist_image in enumerate(wrist_images):
                key = "wrist_image" if idx == 0 else f"wrist_image_{idx}"
                observation[key] = resize_image_for_policy(wrist_image, self.resize_size)
        if state is not None:
            observation["state"] = np.asarray(state, dtype=np.float32)
        return observation

    def predict_action_chunk(
        self,
        *,
        image: np.ndarray,
        instruction: str,
        wrist_images: Optional[Sequence[np.ndarray]] = None,
        state: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> np.ndarray:
        observation = self.build_observation(image, wrist_images=wrist_images, state=state)
        return self.predict_from_observation(observation=observation, instruction=instruction)

    def predict_actions(
        self,
        *,
        image: np.ndarray,
        instruction: str,
        wrist_images: Optional[Sequence[np.ndarray]] = None,
        state: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> np.ndarray:
        return self.predict_action_chunk(
            image=image,
            instruction=instruction,
            wrist_images=wrist_images,
            state=state,
        )

    def predict_actions_timed(
        self,
        *,
        image: np.ndarray,
        instruction: str,
        wrist_images: Optional[Sequence[np.ndarray]] = None,
        state: Optional[Union[np.ndarray, Sequence[float]]] = None,
        synchronize_cuda: bool = True,
    ) -> dict[str, Any]:
        """Predict action chunk with wall-clock timing and frame-mode metadata."""
        status_before = self.get_frame_selection_status()

        use_cuda_sync = bool(synchronize_cuda and torch.cuda.is_available())
        if use_cuda_sync:
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        actions = self.predict_action_chunk(
            image=image,
            instruction=instruction,
            wrist_images=wrist_images,
            state=state,
        )

        if use_cuda_sync:
            torch.cuda.synchronize()
        elapsed_sec = time.perf_counter() - t0

        status_after = self.get_frame_selection_status()
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        return {
            "actions": actions,
            "timing": {
                "action_generation_seconds": float(elapsed_sec),
                "action_generation_ms": float(elapsed_sec * 1000.0),
                "cuda_synchronized": use_cuda_sync,
                "peak_memory_mb": peak_mem_mb,
            },
            "frame": {
                "mode_before_call": status_before["next_frame_mode"],
                "frame_idx_before_call": status_before["frame_idx"],
                "mode_after_call": status_after["next_frame_mode"],
                "frame_idx_after_call": status_after["frame_idx"],
                "ace_eval_interval": status_before["ace_eval_interval"],
                "prune_switch_implemented": status_before["prune_switch_implemented"],
            },
        }

    def predict_from_observation(self, *, observation: dict[str, Any], instruction: str) -> np.ndarray:
        # ACE relies on persistent model state across calls:
        # eval-frame scores are reused by pruning frames, then fed into the next eval frame's eviction step.

        wrist_image_count = sum(1 for key in observation if "wrist" in key)
        expected_wrist_images = max(int(self.cfg.num_images_in_input) - 1, 0)
        if wrist_image_count < expected_wrist_images:
            raise ValueError(
                f"cfg.num_images_in_input={self.cfg.num_images_in_input} requires "
                f"{expected_wrist_images} wrist image(s), but only {wrist_image_count} were provided."
            )
        if self.cfg.use_proprio and "state" not in observation:
            raise ValueError("cfg.use_proprio=True requires observation['state'] to be provided.")
        if self.cfg.use_proprio:
            proprio = np.asarray(observation["state"])
            if proprio.size != int(self.cfg.proprio_dim):
                raise ValueError(
                    f"Expected proprio_dim={self.cfg.proprio_dim}, but received {proprio.size} values."
                )
        actions = get_action(
            self.cfg,
            self.model,
            observation,
            instruction,
            processor=self.processor,
            action_head=self.action_head,
            proprio_projector=self.proprio_projector,
            noisy_action_projector=self.noisy_action_projector,
            use_film=self.cfg.use_film,
        )
        return np.stack(actions, axis=0)

    def get_debug_state(self) -> dict[str, Any] | None:
        if hasattr(self.model, "get_token_selection_state"):
            return self.model.get_token_selection_state()
        return None


def _run_cli(cfg: ACEPolicyConfig) -> None:
    runner = ACEPolicyRunner(cfg)
    print(
        "ACEPolicyRunner initialized. "
        "Import `openvla_oft.ace.ACEPolicyRunner` in your robot loop and call `predict_actions(...)`."
    )
    print(f"Resolved unnorm_key={cfg.unnorm_key}")
    print(f"pruning_algorithm={cfg.pruning_algorithm}")


def main() -> None:
    import draccus

    @draccus.wrap()
    def _entry(cfg: ACEPolicyConfig) -> None:
        _run_cli(cfg)

    _entry()


if __name__ == "__main__":
    main()
