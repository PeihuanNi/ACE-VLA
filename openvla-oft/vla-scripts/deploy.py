"""
deploy.py

Starts VLA server which the client can query to get robot actions.
"""

import os.path
import time

# ruff: noqa: E402
import json_numpy

json_numpy.patch()
import json
import logging
import numpy as np
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from experiments.robot.openvla_utils import (
    get_vla,
    get_vla_action,
    get_action_head,
    get_processor,
    get_proprio_projector,
)
from experiments.robot.robot_utils import (
    get_image_resize_size,
)
from openvla_oft.ace.config import sync_ace_config, validate_ace_settings
from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX


def get_openvla_prompt(instruction: str, openvla_path: Union[str, Path]) -> str:
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def _normalize_pruning_algorithm(value: str) -> str:
    normalized = str(value).lower()
    if normalized not in {"none", "ace", "vla_cache"}:
        raise ValueError(f"Unsupported pruning_algorithm: {value}")
    return normalized


# === Server Interface ===
class OpenVLAServer:
    def __init__(self, cfg) -> Path:
        """
        A simple server for OpenVLA models; exposes `/act` to predict an action for a given observation + instruction.
        """
        self.cfg = cfg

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

        # Load model
        self.vla = get_vla(cfg)

        # Load proprio projector
        self.proprio_projector = None
        if cfg.use_proprio:
            self.proprio_projector = get_proprio_projector(cfg, self.vla.llm_dim, PROPRIO_DIM)

        # Load continuous action head
        self.action_head = None
        if cfg.use_l1_regression or cfg.use_diffusion:
            self.action_head = get_action_head(cfg, self.vla.llm_dim)

        # Check that the model contains the action un-normalization key
        assert cfg.unnorm_key in self.vla.norm_stats, f"Action un-norm key {cfg.unnorm_key} not found in VLA `norm_stats`!"

        # Get Hugging Face processor
        self.processor = None
        self.processor = get_processor(cfg)

        # Get expected image dimensions
        self.resize_size = get_image_resize_size(cfg)

    def _infer_frame_mode(self) -> str:
        if bool(getattr(self.cfg, "use_vla_cache", False)):
            return "vla_cache"
        if not bool(getattr(self.cfg, "ace_enabled", False)):
            return "baseline"

        token_state = getattr(self.vla, "_token_selection_state", None)
        frame_idx = int(getattr(token_state, "frame_idx", 0)) if token_state is not None else 0
        eval_interval = max(int(getattr(self.cfg, "ace_eval_interval", 1)), 1)
        eval_frame = bool(getattr(self.cfg, "ace_debug_heatmap", False)) or (frame_idx % eval_interval == 0)
        if eval_frame:
            return "scoring_frame"
        if bool(getattr(self.cfg, "ace_prune_enabled", False)):
            return "pruned_frame"
        return "token_selection_unpruned"


    def get_server_action(self, payload: Dict[str, Any]) -> str:
        try:
            if double_encode := "encoded" in payload:
                # Support cases where `json_numpy` is hard to install, and numpy arrays are "double-encoded" as strings
                assert len(payload.keys()) == 1, "Only uses encoded payload!"
                payload = json.loads(payload["encoded"])

            observation = payload
            instruction = observation["instruction"]

            mode_before = self._infer_frame_mode()
            frame_idx_before = int(getattr(getattr(self.vla, "_token_selection_state", None), "frame_idx", 0))
            use_cuda_sync = bool(getattr(self.cfg, "action_latency_cuda_sync", True) and torch.cuda.is_available())
            if use_cuda_sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            action = get_vla_action(
                self.cfg, self.vla, self.processor, observation, instruction, action_head=self.action_head, proprio_projector=self.proprio_projector, use_film=self.cfg.use_film,
            )

            if use_cuda_sync:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mode_after = self._infer_frame_mode()
            frame_idx_after = int(getattr(getattr(self.vla, "_token_selection_state", None), "frame_idx", 0))

            if bool(getattr(self.cfg, "action_latency_log", True)):
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                logging.info(
                    "ACTION_LATENCY "
                    f"ms={elapsed_ms:.2f} "
                    f"cuda_sync={use_cuda_sync} "
                    f"frame_mode_before={mode_before} "
                    f"frame_idx_before={frame_idx_before} "
                    f"frame_mode_after={mode_after} "
                    f"frame_idx_after={frame_idx_after} "
                    f"ace_eval_interval={max(int(getattr(self.cfg, 'ace_eval_interval', 1)), 1)} "
                    f"peak_mem_mb={peak_mb:.1f}"
                )

            if double_encode:
                return JSONResponse(json_numpy.dumps(action))
            else:
                return JSONResponse(action)
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            logging.warning(
                "Your request threw an error; make sure your request complies with the expected format:\n"
                "{'observation': dict, 'instruction': str}\n"
            )
            return "error"

    def run(self, host: str = "0.0.0.0", port: int = 8777) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.get_server_action)
        uvicorn.run(self.app, host=host, port=port)


@dataclass
class DeployConfig:
    # fmt: off

    # Server Configuration
    host: str = "0.0.0.0"                                               # Host IP Address
    port: int = 8777                                                    # Host Port

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 3                     # Number of images in the VLA input (default: 3)
    use_proprio: bool = True                         # Whether to include proprio state in input

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key
    use_relative_actions: bool = False               # Whether to use relative actions (delta joint angles)

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    pruning_algorithm: str = "none"                 # "none" | "ace" | "vla_cache"
    use_vla_cache: bool = False
    vla_cache_all_layers: bool = False
    vla_cache_runtime_log: bool = False
    vla_cache_similarity_threshold: float = 0.996
    vla_cache_static_top_k: int = 200
    vla_cache_task_relevant_top_k: int = 100
    vla_cache_attention_layer: int = 15
    vla_cache_patch_size: int = 14

    ace_enabled: bool = False
    ace_score_method: str = "ace"
    ace_backprop_mode: str = "last_layer"           # "last_layer" | "all_layers"
    ace_variant: str = "abs_heads"                  # "original" | "abs_heads" | "dimension_independent" | "no_relu" | "grad_only_relu"
    ace_action_mode: str = "second_half"            # "all" | "second_half" | "custom"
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
    ace_dynamic_prune_mode: str = "accel"           # "none" | "l1_threshold" | "ema" | "accel"
    ace_prune_ratio: int = 64
    ace_l1_dynamic_prune_threshold: float = 8.0
    ace_l1_ema_alpha: float = 0.7
    ace_ema_direction: str = "normal"               # "normal" | "reverse"
    ace_discard_prev_kept_ratio: float = 0.5
    ace_discard_mode: str = "middle"                # "top" | "bottom" | "middle"
    ace_reset_discard_pool_on_gripper_close: bool = True
    ace_gripper_close_threshold: float = 0.0
    overlay_mode: str = "heatmap"                   # "heatmap" | "heatmap_plain" | "label"
    overlay_show_scores: bool = False
    overlay_show_ids: bool = False
    ace_debug_heatmap: bool = False

    compile_model: bool = False                      # Use torch.compile on the language model
    compile_mode: str = "max-autotune"              # torch.compile mode ("default", "reduce-overhead", "max-autotune")

    action_latency_log: bool = True                 # Log server-side action generation latency
    action_latency_cuda_sync: bool = True           # Synchronize CUDA before/after timing for accurate latency

    #################################################################################################################
    # Utils
    #################################################################################################################
    seed: int = 7                                    # Random Seed (for reproducibility)
    # fmt: on


@draccus.wrap()
def deploy(cfg: DeployConfig) -> None:
    server = OpenVLAServer(cfg)
    server.run(cfg.host, port=cfg.port)


if __name__ == "__main__":
    deploy()
