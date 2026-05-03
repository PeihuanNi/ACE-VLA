"""Utils for evaluating OpenVLA or fine-tuned OpenVLA policies."""

import filecmp
import inspect
import json
import logging
import os
import shutil
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import json_numpy
import numpy as np
import requests
import tensorflow as tf
import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download
from openvla_oft.ace.config import ace_is_enabled, apply_ace_runtime_fields, sync_ace_config
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor, DynamicCache

# Apply JSON numpy patch for serialization
json_numpy.patch()

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import DiffusionActionHead, L1RegressionActionHead
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
from prismatic.models.projectors import NoisyActionProjector, ProprioProjector
from prismatic.util.interpretability_utils import update_heatmap_mask_state
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
)
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

from .vla_cache_utils import compute_attention_score_tokens, select_reusable_visual_tokens

# Initialize important constants
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
OPENVLA_IMAGE_SIZE = 224  # Standard image size expected by OpenVLA

# Configure NumPy print settings
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})
logger = logging.getLogger(__name__)


def model_is_on_hf_hub(model_path: str) -> bool:
    """Checks whether a model path points to a model on Hugging Face Hub."""
    # If the API call below runs without error, the model is on the hub
    try:
        HfApi().model_info(model_path)
        return True
    except Exception:
        return False


def update_auto_map(pretrained_checkpoint: str) -> None:
    """
    Update the AutoMap configuration in the checkpoint config.json file.

    This loads the config.json file inside the checkpoint directory and overwrites
    the AutoConfig and AutoModelForVision2Seq fields to use OpenVLA-specific classes.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    config_path = os.path.join(pretrained_checkpoint, "config.json")
    if not os.path.exists(config_path):
        print(f"Warning: No config.json found at {config_path}")
        return

    # Create timestamped backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(pretrained_checkpoint, f"config.json.back.{timestamp}")
    shutil.copy2(config_path, backup_path)
    print(f"Created backup of original config at: {os.path.abspath(backup_path)}")

    # Read and update the config
    with open(config_path, "r") as f:
        config = json.load(f)

    config["auto_map"] = {
        "AutoConfig": "configuration_prismatic.OpenVLAConfig",
        "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
    }

    # Write back the updated config
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Updated config.json at: {os.path.abspath(config_path)}")
    print("Changes made:")
    print('  - Set AutoConfig to "configuration_prismatic.OpenVLAConfig"')
    print('  - Set AutoModelForVision2Seq to "modeling_prismatic.OpenVLAForActionPrediction"')


def check_identical_files(path1: Union[str, Path], path2: Union[str, Path]) -> bool:
    """
    Check if two files are identical in content.

    Args:
        path1: Path to the first file
        path2: Path to the second file

    Returns:
        bool: True if files are identical, False otherwise
    """
    path1, path2 = Path(path1), Path(path2)

    # First check if file sizes match
    if path1.stat().st_size != path2.stat().st_size:
        return False

    # Check if contents match
    return filecmp.cmp(path1, path2, shallow=False)


def _handle_file_sync(curr_filepath: str, checkpoint_filepath: str, file_type: str) -> None:
    """
    Handle syncing of files between current directory and checkpoint.

    Creates backups if files exist but differ, and copies current versions to checkpoint.

    Args:
        curr_filepath: Path to the current file version
        checkpoint_filepath: Path where the file should be in the checkpoint
        file_type: Description of the file type for logging
    """
    if os.path.exists(checkpoint_filepath):
        # Check if existing files are identical
        match = check_identical_files(curr_filepath, checkpoint_filepath)

        if not match:
            print(
                "\n------------------------------------------------------------------------------------------------\n"
                f"Found mismatch between:\n"
                f"Current:   {curr_filepath}\n"
                f"Checkpoint: {checkpoint_filepath}\n"
            )

            # Create timestamped backup
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"{checkpoint_filepath}.back.{timestamp}"
            shutil.copy2(checkpoint_filepath, backup_path)
            print(f"Created backup of original checkpoint file at: {os.path.abspath(backup_path)}")

            # Copy current version to checkpoint directory
            shutil.copy2(curr_filepath, checkpoint_filepath)
            print(f"Copied current version to checkpoint at: {os.path.abspath(checkpoint_filepath)}")
            print(
                f"Changes complete. The checkpoint will now use the current version of {file_type}"
                "\n------------------------------------------------------------------------------------------------\n"
            )
    else:
        # If file doesn't exist in checkpoint directory, copy it
        shutil.copy2(curr_filepath, checkpoint_filepath)
        print(
            "\n------------------------------------------------------------------------------------------------\n"
            f"No {file_type} found in checkpoint directory.\n"
            f"Copied current version from: {curr_filepath}\n"
            f"To checkpoint location: {os.path.abspath(checkpoint_filepath)}"
            "\n------------------------------------------------------------------------------------------------\n"
        )


def check_model_logic_mismatch(pretrained_checkpoint: str) -> None:
    """
    Check and sync model logic files between current code and checkpoint.

    Handles the relationship between current and checkpoint versions of both
    modeling_prismatic.py and configuration_prismatic.py:
    - If checkpoint file exists and differs: creates backup and copies current version
    - If checkpoint file doesn't exist: copies current version

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    # Find current files
    curr_files = {"modeling_prismatic.py": None, "configuration_prismatic.py": None}

    for root, _, files in os.walk("./prismatic/"):
        for filename in curr_files.keys():
            if filename in files and curr_files[filename] is None:
                curr_files[filename] = os.path.join(root, filename)

    # Check and handle each file
    for filename, curr_filepath in curr_files.items():
        if curr_filepath is None:
            print(f"WARNING: `{filename}` is not found anywhere in the current directory.")
            continue

        checkpoint_filepath = os.path.join(pretrained_checkpoint, filename)
        _handle_file_sync(curr_filepath, checkpoint_filepath, filename)


def find_checkpoint_file(pretrained_checkpoint: str, file_pattern: str) -> str:
    """
    Find a specific checkpoint file matching a pattern.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
        file_pattern: String pattern to match in filenames

    Returns:
        str: Path to the matching checkpoint file

    Raises:
        AssertionError: If no files or multiple files match the pattern
    """
    assert os.path.isdir(pretrained_checkpoint), f"Checkpoint path must be a directory: {pretrained_checkpoint}"

    checkpoint_files = []
    for filename in os.listdir(pretrained_checkpoint):
        if file_pattern in filename and "checkpoint" in filename:
            full_path = os.path.join(pretrained_checkpoint, filename)
            checkpoint_files.append(full_path)

    assert len(checkpoint_files) == 1, (
        f"Expected exactly 1 {file_pattern} checkpoint but found {len(checkpoint_files)} in directory: {pretrained_checkpoint}"
    )

    return checkpoint_files[0]


def load_component_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    Load a component's state dict from checkpoint and handle DDP prefix if present.

    Args:
        checkpoint_path: Path to the checkpoint file

    Returns:
        Dict: The processed state dictionary for loading
    """
    state_dict = torch.load(checkpoint_path, weights_only=True)

    # If the component was trained with DDP, elements in the state dict have prefix "module." which we must remove
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    return new_state_dict


def _apply_runtime_ace_config(vla: torch.nn.Module, cfg: Any) -> None:
    """Copy CLI-time ACE options onto the loaded HF config."""
    sync_ace_config(cfg)
    apply_ace_runtime_fields(vla.config, cfg)
    if hasattr(cfg, "parallel_fused_vision_backbone"):
        setattr(vla.config, "parallel_fused_vision_backbone", bool(getattr(cfg, "parallel_fused_vision_backbone")))


class _NoGradLayer(torch.nn.Module):
    """Wraps a layer so its forward runs under torch.no_grad()."""

    def __init__(self, layer: torch.nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            return self.layer(*args, **kwargs)


class _GradLayer(torch.nn.Module):
    """Wraps a layer so its forward runs under torch.enable_grad()."""

    def __init__(self, layer: torch.nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, *args, **kwargs):
        with torch.enable_grad():
            return self.layer(*args, **kwargs)


def _build_ace_wrapped_layers(vla: torch.nn.Module, cfg: Any) -> None:
    """Pre-build permanent wrapped layers for ACE scoring (ace_backprop_mode=last_layer).

    Creates _NoGradLayer wrappers for all but the last LLM transformer layer
    and a _GradLayer wrapper for the last layer.  Stores the result as
    ``vla.language_model.model._ace_wrapped_layers`` so the model's
    ``_regression_or_discrete_prediction`` can swap them in without dynamic
    class creation — keeping the module structure stable for torch.compile.
    """
    ace_backprop_mode = getattr(cfg, "ace_backprop_mode", "last_layer")
    if ace_backprop_mode != "last_layer":
        return
    try:
        lm_layers = vla.language_model.model.layers
    except AttributeError:
        return
    if lm_layers is None or len(lm_layers) <= 1:
        return

    wrapped = torch.nn.ModuleList(
        [_NoGradLayer(l) for l in lm_layers[:-1]]
        + [_GradLayer(lm_layers[-1])]
    )
    vla.language_model.model._ace_wrapped_layers = wrapped
    logger.info(
        f"Built permanent ACE wrapped layers: {len(lm_layers)-1} no_grad + 1 grad"
    )


def _ensure_vla_cache_backend_support(vla: torch.nn.Module) -> None:
    """Fail fast unless the installed transformers backend includes VLA-Cache selective update support."""
    if getattr(vla, "_vla_cache_backend_checked", False):
        return

    missing_support = []
    cache = DynamicCache()
    if not hasattr(cache, "cache_position"):
        missing_support.append("DynamicCache.cache_position")

    decoder = getattr(vla.language_model, "model", None)
    if decoder is None:
        missing_support.append("language_model.model")
    else:
        try:
            decoder_params = inspect.signature(decoder.forward).parameters
        except (TypeError, ValueError):
            decoder_params = {}
        if "cache_position" not in decoder_params:
            missing_support.append("decoder.forward(cache_position=...)")

        try:
            decoder_source = inspect.getsource(decoder.forward)
        except (OSError, TypeError):
            decoder_source = None
        if decoder_source is not None and (
            "reusable_patches" not in decoder_source and "proportion_attn_var" not in decoder_source
        ):
            missing_support.append("decoder selective reuse logic")

    if missing_support:
        backend_path = getattr(transformers, "__file__", "unknown")
        missing_str = ", ".join(missing_support)
        raise RuntimeError(
            "VLA-Cache requires the OpenVLA-OFT transformers fork with selective per-layer KV reuse. "
            f"Detected transformers=={transformers.__version__} at {backend_path}, but missing: {missing_str}. "
            "Reinstall with: "
            "`pip install --no-deps --force-reinstall "
            "git+https://github.com/siyuhsu/transformers.git@vla-cache-openvla-oft`."
        )

    vla._vla_cache_backend_checked = True


def _emit_vla_cache_runtime_log(log_fn: Optional[Callable[[str], None]], message: str) -> None:
    if log_fn is not None:
        log_fn(message)
    else:
        logger.info(message)


def _get_vla_cache_final_cache_position_length(attentions: Any) -> Optional[int]:
    if not isinstance(attentions, (tuple, list)) or not attentions:
        return None
    cache_position = attentions[-1]
    if not torch.is_tensor(cache_position):
        return None
    return int(cache_position.numel())


def _summarize_vla_cache_layer_lengths(
    vla: torch.nn.Module,
    reuse_schedule: Optional[torch.Tensor],
    reusable_token_count: int,
    final_cache_position_len: Optional[int],
) -> str:
    if reuse_schedule is None or reusable_token_count <= 0 or final_cache_position_len is None:
        return "NA"

    pruning_loc = getattr(getattr(vla.language_model, "model", None), "pruning_loc", None)
    if not pruning_loc:
        return "NA"

    valid_pruning_layers = [int(layer_idx) for layer_idx in pruning_loc if 0 <= int(layer_idx) < int(reuse_schedule.numel())]
    if not valid_pruning_layers:
        return "NA"

    last_layer_idx = valid_pruning_layers[-1]
    last_ratio = float(reuse_schedule[last_layer_idx].item())
    last_top_k = max(1, int(last_ratio * reusable_token_count))
    full_seq_len = final_cache_position_len + last_top_k

    layer_summaries = []
    for layer_idx in valid_pruning_layers:
        ratio = float(reuse_schedule[layer_idx].item())
        top_k = max(1, int(ratio * reusable_token_count))
        layer_summaries.append(f"L{layer_idx}:{full_seq_len - top_k}")

    return ",".join(layer_summaries)


def _configure_vla_cache_pruning_layers(vla: torch.nn.Module, cfg: Any) -> list[int]:
    decoder = getattr(vla.language_model, "model", None)
    if decoder is None or not hasattr(decoder, "layers"):
        return []

    num_hidden_layers = getattr(vla.language_model.config, "num_hidden_layers", None)
    if num_hidden_layers is None:
        num_hidden_layers = len(decoder.layers)

    reuse_all_layers = bool(getattr(cfg, "vla_cache_all_layers", True))
    if reuse_all_layers:
        pruning_loc = list(range(int(num_hidden_layers)))
    else:
        pruning_loc = list(getattr(decoder, "pruning_loc", []))

    decoder.pruning_loc = pruning_loc
    return pruning_loc


def get_vla(cfg: Any) -> torch.nn.Module:
    """
    Load and initialize the VLA model from checkpoint.

    Args:
        cfg: Configuration object

    Returns:
        torch.nn.Module: The initialized VLA model
    """
    print("Instantiating pretrained VLA policy...")

    # If loading a locally stored pretrained checkpoint, check whether config or model files
    # need to be synced so that any changes the user makes to the VLA modeling code will
    # actually go into effect
    # If loading a pretrained checkpoint from Hugging Face Hub, we just assume that the policy
    # will be used as is, with its original modeling logic
    if not model_is_on_hf_hub(cfg.pretrained_checkpoint):
        # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

        # Update config.json and sync model files
        update_auto_map(cfg.pretrained_checkpoint)
        check_model_logic_mismatch(cfg.pretrained_checkpoint)

    # Load the model
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        # attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # If using FiLM, wrap the vision backbone to allow for infusion of language inputs
    if cfg.use_film:
        vla = _apply_film_to_vla(vla, cfg)

    # Set number of images in model input
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)
    _apply_runtime_ace_config(vla, cfg)
    if getattr(cfg, "use_vla_cache", False):
        _ensure_vla_cache_backend_support(vla)

    vla.eval()

    # Move model to device if not using quantization
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        vla = vla.to(DEVICE)

    # Pre-build permanent wrapped layers for ACE scoring (ace_backprop_mode=last_layer).
    # This avoids dynamic layer wrapping on every forward pass, which would cause
    # torch.compile to recompile each time.
    _build_ace_wrapped_layers(vla, cfg)

    # Compile language model forward for reduced kernel launch overhead
    if getattr(cfg, "compile_model", False):
        compile_mode = getattr(cfg, "compile_mode", "max-autotune")
        torch.set_float32_matmul_precision("high")
        vla.language_model.forward = torch.compile(
            vla.language_model.forward, mode=compile_mode
        )
        logger.info(f"Compiled language model forward with torch.compile(mode={compile_mode!r})")

    # Load dataset stats for action normalization
    _load_dataset_stats(vla, cfg.pretrained_checkpoint)

    return vla


def _apply_film_to_vla(vla: torch.nn.Module, cfg: Any) -> torch.nn.Module:
    """
    Apply FiLM (Feature-wise Linear Modulation) to the VLA vision backbone.

    Args:
        vla: The VLA model
        cfg: Configuration object with model parameters

    Returns:
        torch.nn.Module: VLA model with FiLM applied
    """
    from peft import LoraConfig, get_peft_model

    # Apply LoRA configuration
    lora_config = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=min(cfg.lora_rank, 16),
        lora_dropout=0.0,
        target_modules="all-linear",
        init_lora_weights="gaussian",
    )
    vla = get_peft_model(vla, lora_config)

    # Create and apply FiLMed vision backbone
    new_vision_backbone = FiLMedPrismaticVisionBackbone(
        vision_backbone=vla.vision_backbone, llm_dim=vla.llm_dim,
    )
    vla.model.vision_backbone = new_vision_backbone

    # Load vision backbone checkpoint
    checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "vision_backbone")
    state_dict = torch.load(checkpoint_path, weights_only=True)
    vla.model.vision_backbone.load_state_dict(state_dict)

    # Use the model component instead of wrapper and convert to bfloat16
    vla = vla.model
    vla.vision_backbone = vla.vision_backbone.to(torch.bfloat16)

    return vla


def _load_dataset_stats(vla: torch.nn.Module, checkpoint_path: str) -> None:
    """
    Load dataset statistics used during training for action normalization.

    Args:
        vla: The VLA model
        checkpoint_path: Path to the checkpoint directory
    """
    if model_is_on_hf_hub(checkpoint_path):
        # Download dataset stats directly from HF Hub
        dataset_statistics_path = hf_hub_download(
            repo_id=checkpoint_path,
            filename="dataset_statistics.json",
        )
    else:
        dataset_statistics_path = os.path.join(checkpoint_path, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            norm_stats = json.load(f)
        vla.norm_stats = norm_stats
    else:
        print(
            "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
            "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
            "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
        )


def get_processor(cfg: Any) -> AutoProcessor:
    """
    Get the VLA model's Hugging Face processor.

    Args:
        cfg: Configuration object with model parameters

    Returns:
        AutoProcessor: The model's processor
    """
    return AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)


def get_proprio_projector(cfg: Any, llm_dim: int, proprio_dim: int) -> ProprioProjector:
    """
    Get proprioception projector for the VLA model.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model
        proprio_dim: Dimension of proprioception data

    Returns:
        ProprioProjector: The initialized proprio projector
    """
    # Initialize projector and move to device
    proprio_projector = ProprioProjector(
        llm_dim=llm_dim,
        proprio_dim=proprio_dim,
    ).to(DEVICE)
    proprio_projector = proprio_projector.to(torch.bfloat16).to(DEVICE)
    proprio_projector.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_proprio_projector_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "proprio_projector--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "proprio_projector--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_proprio_projector_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        proprio_projector_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_proprio_projector_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(proprio_projector_path)
        proprio_projector.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "proprio_projector")
        state_dict = load_component_state_dict(checkpoint_path)
        proprio_projector.load_state_dict(state_dict)

    return proprio_projector


def get_noisy_action_projector(cfg: Any, llm_dim: int) -> NoisyActionProjector:
    """
    Get noisy action projector for diffusion-based action prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        NoisyActionProjector: The initialized noisy action projector
    """
    # Initialize projector and move to device
    noisy_action_projector = NoisyActionProjector(
        llm_dim=llm_dim,
    ).to(DEVICE)
    noisy_action_projector = noisy_action_projector.to(torch.bfloat16).to(DEVICE)
    noisy_action_projector.eval()

    # Find and load checkpoint
    checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "noisy_action_projector")
    state_dict = load_component_state_dict(checkpoint_path)
    noisy_action_projector.load_state_dict(state_dict)

    return noisy_action_projector


def get_action_head(cfg: Any, llm_dim: int) -> Union[L1RegressionActionHead, DiffusionActionHead]:
    """
    Get action head for continuous value prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        Union[L1RegressionActionHead, DiffusionActionHead]: The initialized action head

    Raises:
        AssertionError: If both L1 regression and diffusion are specified
    """
    assert not (cfg.use_l1_regression and cfg.use_diffusion), "Cannot use both L1 regression and diffusion action head!"

    # Initialize appropriate action head based on configuration
    if cfg.use_l1_regression:
        action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM)
    elif cfg.use_diffusion:
        action_head = DiffusionActionHead(
            input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM, num_diffusion_steps_train=cfg.num_diffusion_steps_train
        )
        # Set number of diffusion steps for inference
        action_head.noise_scheduler.set_timesteps(cfg.num_diffusion_steps_inference)
    else:
        raise ValueError("Either use_l1_regression or use_diffusion must be True")

    action_head = action_head.to(torch.bfloat16).to(DEVICE)
    action_head.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_action_head_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "action_head--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "action_head--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_action_head_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        action_head_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_action_head_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(action_head_path)
        action_head.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg.pretrained_checkpoint, "action_head")
        state_dict = load_component_state_dict(checkpoint_path)
        action_head.load_state_dict(state_dict)

    return action_head


def resize_image_for_policy(img: np.ndarray, resize_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    """
    Resize an image to match the policy's expected input size.

    Uses the same resizing scheme as in the training data pipeline for distribution matching.

    Args:
        img: Numpy array containing the image
        resize_size: Target size as int (square) or (height, width) tuple

    Returns:
        np.ndarray: The resized image
    """
    assert isinstance(resize_size, int) or isinstance(resize_size, tuple)
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)

    # Resize using the same pipeline as in RLDS dataset builder
    img = tf.image.encode_jpeg(img)  # Encode as JPEG
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)  # Decode back
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)

    return img.numpy()


def crop_and_resize(image: tf.Tensor, crop_scale: float, batch_size: int) -> tf.Tensor:
    """
    Center-crop an image and resize it back to original dimensions.

    Uses the same logic as in the training data pipeline for distribution matching.

    Args:
        image: TF Tensor of shape (batch_size, H, W, C) or (H, W, C) with values in [0,1]
        crop_scale: Area of center crop relative to original image
        batch_size: Batch size

    Returns:
        tf.Tensor: The cropped and resized image
    """
    # Handle 3D inputs by adding batch dimension if needed
    assert image.shape.ndims in (3, 4), "Image must be 3D or 4D tensor"
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    # Calculate crop dimensions (note: we use sqrt(crop_scale) for h/w)
    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))

    # Create bounding box for the crop
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )

    # Apply crop and resize
    image = tf.image.crop_and_resize(
        image, bounding_boxes, tf.range(batch_size), (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE)
    )

    # Remove batch dimension if it was added
    if expanded_dims:
        image = image[0]

    return image


def center_crop_image(image: Union[np.ndarray, Image.Image]) -> Image.Image:
    """
    Center crop an image to match training data distribution.

    Args:
        image: Input image (PIL or numpy array)

    Returns:
        Image.Image: Cropped PIL Image
    """
    batch_size = 1
    crop_scale = 0.9

    # Convert to TF Tensor if needed
    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(np.array(image))

    orig_dtype = image.dtype

    # Convert to float32 in range [0,1]
    image = tf.image.convert_image_dtype(image, tf.float32)

    # Apply center crop and resize
    image = crop_and_resize(image, crop_scale, batch_size)

    # Convert back to original data type
    image = tf.clip_by_value(image, 0, 1)
    image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)

    # Convert to PIL Image
    return Image.fromarray(image.numpy()).convert("RGB")


def check_image_format(image: Any) -> None:
    """
    Validate input image format.

    Args:
        image: Image to check

    Raises:
        AssertionError: If image format is invalid
    """
    is_numpy_array = isinstance(image, np.ndarray)
    has_correct_shape = len(image.shape) == 3 and image.shape[-1] == 3
    has_correct_dtype = image.dtype == np.uint8

    assert is_numpy_array and has_correct_shape and has_correct_dtype, (
        "Incorrect image format detected! Make sure that the input image is a "
        "numpy array with shape (H, W, 3) and dtype np.uint8!"
    )


def normalize_proprio(proprio: np.ndarray, norm_stats: Dict[str, Any]) -> np.ndarray:
    """
    Normalize proprioception data to match training distribution.

    Args:
        proprio: Raw proprioception data
        norm_stats: Normalization statistics

    Returns:
        np.ndarray: Normalized proprioception data
    """
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["min"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["max"]), np.array(norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["q99"]), np.array(norm_stats["q01"])
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    normalized_proprio = np.clip(
        np.where(
            mask,
            2 * (proprio - proprio_low) / (proprio_high - proprio_low + 1e-8) - 1,
            proprio,
        ),
        a_min=-1.0,
        a_max=1.0,
    )

    return normalized_proprio


def prepare_images_for_vla(images: List[np.ndarray], cfg: Any) -> List[Image.Image]:
    """
    Prepare images for VLA input by resizing and cropping as needed.

    Args:
        images: List of input images as numpy arrays
        cfg: Configuration object with parameters

    Returns:
        List[Image.Image]: Processed images ready for the model
    """
    processed_images = []

    for image in images:
        # Validate format
        check_image_format(image)

        # Resize if needed
        if image.shape != (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE, 3):
            image = resize_image_for_policy(image, OPENVLA_IMAGE_SIZE)

        # Convert to PIL image
        pil_image = Image.fromarray(image).convert("RGB")

        # Apply center crop if configured
        if cfg.center_crop:
            pil_image = center_crop_image(pil_image)

        processed_images.append(pil_image)

    return processed_images


def _update_vla_cache_overlay_state(
    vla: torch.nn.Module,
    cfg: Any,
    score_tokens: List[torch.Tensor],
    metas,
    reuse_masks: Optional[List[torch.Tensor]] = None,
) -> None:
    token_state = getattr(vla, "_token_selection_state", None)
    if token_state is None:
        return

    update_heatmap_mask_state(
        score_tokens,
        metas,
        token_state,
        region_patch_size=max(int(getattr(cfg, "region_patch_size", 1)), 1),
        mask_tokens=reuse_masks,
        mask_mode="reused" if reuse_masks is not None else None,
    )


def _resolve_cuda_latency_bucket(cfg: Any, vla: torch.nn.Module) -> str:
    if getattr(cfg, "use_vla_cache", False):
        return "vla_cache"

    use_interpretability = (
        ace_is_enabled(cfg)
    )
    if not use_interpretability:
        return "baseline"

    token_state = getattr(vla, "_token_selection_state", None)
    frame_idx = int(getattr(token_state, "frame_idx", 0)) if token_state is not None else 0
    eval_interval = max(int(getattr(cfg, "ace_eval_interval", 1)), 1)
    eval_frame = bool(getattr(cfg, "ace_debug_heatmap", False)) or (frame_idx % eval_interval == 0)
    if eval_frame:
        return "scoring_frame"
    if bool(getattr(cfg, "ace_prune_enabled", False)):
        return "pruned_frame"
    return "token_selection_unpruned"


def _record_cuda_stage_latency(vla: torch.nn.Module, timer, *buckets: str) -> None:
    if timer is None or not hasattr(vla, "_record_cuda_latency"):
        return
    try:
        vla._record_cuda_latency(timer, *buckets, include_overall=False)
    except TypeError:
        # Backward compatibility with checkpoints using older model code.
        vla._record_cuda_latency(timer, *buckets)


@contextmanager
def _profile_vla_section(vla: torch.nn.Module, name: str, *latency_buckets: str):
    use_cuda = torch.cuda.is_available()
    use_nvtx = bool(getattr(vla, "_cuda_profile_nvtx_enabled", False)) and use_cuda
    use_stage_timing = bool(getattr(vla, "_cuda_profile_stage_timing_enabled", False))
    timer = vla._start_cuda_latency_timer() if (use_stage_timing and hasattr(vla, "_start_cuda_latency_timer")) else None

    if use_nvtx:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        _record_cuda_stage_latency(vla, timer, *latency_buckets)
        if use_nvtx:
            torch.cuda.nvtx.range_pop()


def _estimate_kv_cache_bytes(past_key_values: Any) -> int:
    if past_key_values is None:
        return 0

    total_bytes = 0

    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for key_tensor, value_tensor in zip(
            getattr(past_key_values, "key_cache", []),
            getattr(past_key_values, "value_cache", []),
            strict=False,
        ):
            if torch.is_tensor(key_tensor):
                total_bytes += int(key_tensor.numel()) * int(key_tensor.element_size())
            if torch.is_tensor(value_tensor):
                total_bytes += int(value_tensor.numel()) * int(value_tensor.element_size())
        return int(total_bytes)

    if isinstance(past_key_values, (tuple, list)):
        for layer in past_key_values:
            if isinstance(layer, (tuple, list)):
                for tensor in layer:
                    if torch.is_tensor(tensor):
                        total_bytes += int(tensor.numel()) * int(tensor.element_size())
    return int(total_bytes)


def get_vla_action(
    cfg: Any,
    vla: torch.nn.Module,
    processor: Any,
    obs: Dict[str, Any],
    task_label: str,
    action_head: Optional[torch.nn.Module] = None,
    proprio_projector: Optional[torch.nn.Module] = None,
    noisy_action_projector: Optional[torch.nn.Module] = None,
    use_film: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[np.ndarray]:
    """
    Generate action predictions with the VLA policy.

    Args:
        cfg: Configuration object with parameters
        vla: The VLA model
        processor: Model processor for inputs
        obs: Observation dictionary
        task_label: Text description of the task
        action_head: Optional action head for continuous actions
        proprio_projector: Optional proprioception projector
        noisy_action_projector: Optional noisy action projector for diffusion
        use_film: Whether to use FiLM

    Returns:
        List[np.ndarray]: Predicted actions
    """
    vla._cuda_profile_nvtx_enabled = bool(getattr(cfg, "cuda_profile_nvtx", False))
    vla._cuda_profile_stage_timing_enabled = bool(getattr(cfg, "cuda_profile_stage_timing", False))

    # Collect all input images
    input_images = [obs["full_image"]]
    if cfg.num_images_in_input > 1:
        input_images.extend([obs[k] for k in obs.keys() if "wrist" in k])

    # Process images
    with _profile_vla_section(vla, "get_vla_action.prepare_images", "stage_prepare_images"):
        prepared_images = prepare_images_for_vla(input_images, cfg)
    cached_images = [image.copy() for image in prepared_images]

    runtime_state = getattr(vla, "_vla_cache_runtime_state", None)
    frame_idx = int(runtime_state.get("frame_idx", 0)) if runtime_state else 0
    latency_bucket = _resolve_cuda_latency_bucket(cfg, vla)
    latency_timer = vla._start_cuda_latency_timer() if hasattr(vla, "_start_cuda_latency_timer") else None
    prompt_cache = None
    prev_cache_seq_len = 0
    previous_frame_ready = False
    reusable_token_indices: list[int] = []
    reuse_schedule: Optional[torch.Tensor] = None
    active_pruning_loc: list[int] = []
    if hasattr(vla.language_model, "config"):
        vla.language_model.config.reusable_patches = None
        vla.language_model.config.proportion_attn_var = None

    if cfg.use_vla_cache:
        _ensure_vla_cache_backend_support(vla)
        active_pruning_loc = _configure_vla_cache_pruning_layers(vla, cfg)
        if action_head is None:
            raise NotImplementedError("VLA-Cache for OpenVLA-OFT requires the continuous regression action head.")

        previous_images = runtime_state.get("processed_images") if runtime_state else None
        previous_attentions = runtime_state.get("attentions") if runtime_state else None
        previous_metadata = runtime_state.get("metadata") if runtime_state else None
        prompt_cache = runtime_state.get("past_key_values") if runtime_state else None
        if prompt_cache is not None and hasattr(prompt_cache, "get_seq_length"):
            prev_cache_seq_len = int(prompt_cache.get_seq_length())

        previous_frame_ready = (
            previous_images is not None and previous_attentions is not None and previous_metadata is not None
        )
        if previous_frame_ready:
            required_schedule_len = getattr(vla.language_model.config, "num_hidden_layers", None)
            pruning_loc = active_pruning_loc
            if pruning_loc:
                max_pruning_idx = max(int(layer_idx) for layer_idx in pruning_loc)
                if required_schedule_len is None:
                    required_schedule_len = max_pruning_idx + 1
                else:
                    required_schedule_len = max(int(required_schedule_len), max_pruning_idx + 1)

            with _profile_vla_section(
                vla,
                "get_vla_action.vla_cache_select_tokens",
                "stage_vla_cache_select_tokens",
            ):
                score_tokens, metas, reuse_masks, reusable_token_indices, reuse_schedule = select_reusable_visual_tokens(
                    cached_images,
                    previous_images,
                    previous_attentions,
                    previous_metadata,
                    patch_size=cfg.vla_cache_patch_size,
                    similarity_threshold=cfg.vla_cache_similarity_threshold,
                    static_top_k=cfg.vla_cache_static_top_k,
                    attention_top_k=cfg.vla_cache_task_relevant_top_k,
                    attention_layer=cfg.vla_cache_attention_layer,
                    required_num_layers=required_schedule_len,
                )
            if score_tokens:
                _update_vla_cache_overlay_state(vla, cfg, score_tokens, metas, reuse_masks)
            with _profile_vla_section(
                vla,
                "get_vla_action.vla_cache_token_index_tensor",
                "stage_vla_cache_token_index_tensor",
            ):
                vla.language_model.config.reusable_patches = torch.tensor(
                    reusable_token_indices,
                    device=DEVICE,
                    dtype=torch.long,
                )
            if reuse_schedule is not None:
                vla.language_model.config.proportion_attn_var = reuse_schedule

        if prompt_cache is None:
            prompt_cache = DynamicCache()

    # Extract primary image and additional images
    primary_image = prepared_images.pop(0)

    # Build VLA prompt
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

    # Process primary image
    with _profile_vla_section(vla, "get_vla_action.processor_primary", "stage_processor_primary"):
        inputs = processor(prompt, primary_image).to(DEVICE, dtype=torch.bfloat16)

    # Process additional wrist images if any
    if prepared_images:
        with _profile_vla_section(vla, "get_vla_action.processor_wrist", "stage_processor_wrist"):
            all_wrist_inputs = [
                processor(prompt, image_wrist).to(DEVICE, dtype=torch.bfloat16) for image_wrist in prepared_images
            ]
        # Concatenate all images
        with _profile_vla_section(vla, "get_vla_action.concat_pixel_values", "stage_concat_pixel_values"):
            primary_pixel_values = inputs["pixel_values"]
            all_wrist_pixel_values = [wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs]
            inputs["pixel_values"] = torch.cat([primary_pixel_values] + all_wrist_pixel_values, dim=1)

    # Process proprioception data if used
    proprio = None
    if cfg.use_proprio:
        proprio = obs["state"]
        proprio_norm_stats = vla.norm_stats[cfg.unnorm_key]["proprio"]
        obs["state"] = normalize_proprio(proprio, proprio_norm_stats)
        proprio = obs["state"]

    # Generate action
    last_caches = None
    request_attentions = bool(cfg.use_vla_cache)
    if action_head is None:
        # Standard VLA output (single-image inputs, discrete actions)
        with _profile_vla_section(vla, "get_vla_action.predict_action", "stage_predict_action"):
            action, _, last_caches = vla.predict_action(
                **inputs,
                unnorm_key=cfg.unnorm_key,
                do_sample=False,
                output_attentions=request_attentions,
                past_key_values=prompt_cache,
            )
    else:
        # Custom action head for continuous actions
        with _profile_vla_section(vla, "get_vla_action.predict_action", "stage_predict_action"):
            action, _, last_caches = vla.predict_action(
                **inputs,
                unnorm_key=cfg.unnorm_key,
                do_sample=False,
                proprio=proprio,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                action_head=action_head,
                use_film=use_film,
                output_attentions=request_attentions,
                past_key_values=prompt_cache,
            )

    if cfg.use_vla_cache and last_caches is not None:
        metadata = last_caches.get("metadata")
        attentions = last_caches.get("attentions")
        final_cache_position_len = _get_vla_cache_final_cache_position_length(attentions)
        if runtime_state is None and metadata is not None and attentions is not None:
            with _profile_vla_section(
                vla,
                "get_vla_action.cache_token_scoring",
                "stage_cache_token_scoring",
            ):
                score_tokens, metas = compute_attention_score_tokens(
                    attentions,
                    metadata,
                    attention_layer=cfg.vla_cache_attention_layer,
                )
            if score_tokens:
                _update_vla_cache_overlay_state(vla, cfg, score_tokens, metas)

        if getattr(cfg, "vla_cache_runtime_log", True):
            layer_cache_lengths = _summarize_vla_cache_layer_lengths(
                vla,
                reuse_schedule,
                len(reusable_token_indices),
                final_cache_position_len,
            )
            num_visual_tokens = int(metadata["num_visual_tokens"]) if metadata is not None else 0
            if previous_frame_ready:
                kv_cache_bytes = _estimate_kv_cache_bytes(last_caches.get("past_key_values"))
                _emit_vla_cache_runtime_log(
                    log_fn,
                    "VLA-Cache "
                    f"frame={frame_idx} "
                    f"prev_cache_seq_len={prev_cache_seq_len} "
                    f"reused_visual_tokens={len(reusable_token_indices)}/{num_visual_tokens} "
                    f"final_cache_position_len={final_cache_position_len if final_cache_position_len is not None else 'NA'} "
                    f"layer_cache_position_len=[{layer_cache_lengths}] "
                    f"kv_cache_mb={kv_cache_bytes / (1024 ** 2):.2f}",
                )
            else:
                kv_cache_bytes = _estimate_kv_cache_bytes(last_caches.get("past_key_values"))
                _emit_vla_cache_runtime_log(
                    log_fn,
                    "VLA-Cache "
                    f"frame={frame_idx} "
                    f"warm_start=True "
                    f"prev_cache_seq_len={prev_cache_seq_len} "
                    f"reused_visual_tokens=0/{num_visual_tokens} "
                    f"final_cache_position_len={final_cache_position_len if final_cache_position_len is not None else 'NA'} "
                    f"kv_cache_mb={kv_cache_bytes / (1024 ** 2):.2f}",
                )

        with _profile_vla_section(vla, "get_vla_action.update_runtime_state", "stage_update_runtime_state"):
            vla._vla_cache_runtime_state = {
                "processed_images": cached_images,
                "past_key_values": last_caches.get("past_key_values"),
                "attentions": attentions,
                "metadata": {
                    **(metadata or {}),
                    "vla_cache_reusable_tokens": list(reusable_token_indices),
                    "vla_cache_reuse_schedule": reuse_schedule.detach().float().cpu().tolist()
                    if reuse_schedule is not None
                    else None,
                    "vla_cache_pruning_loc": list(active_pruning_loc),
                },
                "frame_idx": frame_idx + 1,
            }
    elif hasattr(vla, "_vla_cache_runtime_state"):
        vla._vla_cache_runtime_state = None

    if hasattr(vla, "_record_cuda_latency"):
        vla._record_cuda_latency(latency_timer, latency_bucket)

    # Return action chunk as list of actions
    return [action[i] for i in range(len(action))]


def get_action_from_server(
    observation: Dict[str, Any], server_endpoint: str = "http://0.0.0.0:8777/act"
) -> Dict[str, Any]:
    """
    Get VLA action from remote inference server.

    Args:
        observation: Observation data to send to server
        server_endpoint: URL of the inference server

    Returns:
        Dict[str, Any]: Action response from server
    """
    response = requests.post(
        server_endpoint,
        json=observation,
    )
    return response.json()
