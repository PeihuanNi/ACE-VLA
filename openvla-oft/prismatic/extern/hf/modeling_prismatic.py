"""
modeling_prismatic.py

Core HuggingFace-style PrismaticPreTrainedModel and PrismaticForConditionalGeneration class definitions.
Inherits from the default `transformers.PretrainedModel`. Meant to be standalone and self-contained,
but exactly replicate the logic in `prismatic.models.vlms.prismatic.py`.
"""

import logging
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union

import numpy as np
import timm
import tokenizers
import torch
import torch.nn as nn
import transformers
from timm.models.vision_transformer import LayerScale
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import ModelOutput

from prismatic.training.train_utils import (
    get_current_action_mask,
    get_next_actions_mask,
)
from prismatic.util.interpretability_utils import (
    TokenSelectionState,
    apply_min_max_constraints,
    build_overlay_labels,
    compute_region_scores,
    compute_relative_deviation,
    discard_top_scoring_regions,
    get_stacked_token_selection_state,
    infer_patch_grid,
    prune_image_embeddings,
    ratio_to_keep_tokens,
    sigmoid_ratio,
    update_ema_mean_and_var,
    expand_region_mask,
)
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    ACTION_TOKEN_BEGIN_IDX,
    IGNORE_INDEX,
    NUM_ACTIONS_CHUNK,
    STOP_INDEX,
    NormalizationType,
)

from .configuration_prismatic import OpenVLAConfig, PrismaticConfig

# Set up logger
logger = logging.getLogger(__name__)


# === Utility Functions for Monkey-Patching ===
def unpack_tuple(fn: Callable[[Any], Tuple[Any]]) -> Callable[[Any], Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        return result[0] if isinstance(result, tuple) else result

    return wrapper


# HF Transformers overwrites parameters with names containing `gamma`; we're going to patch VisionBackbone.LayerScale.
#   =>> TIMM :: https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py#L109
#   =>> Transformers :: https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_utils.py#L3960
def _ls_new_forward(self, x: torch.Tensor) -> torch.Tensor:
    return x.mul_(self.scale_factor) if self.inplace else x * self.scale_factor


def ls_apply_patch(ls_module: LayerScale):
    ls_module.scale_factor = nn.Parameter(ls_module.gamma.clone())
    ls_module.forward = _ls_new_forward.__get__(ls_module, LayerScale)
    del ls_module.gamma


# === Prismatic Vision Backbone (nn.Module) Definitions (w/ Fused Backbone Support) ===
class PrismaticVisionBackbone(nn.Module):
    """
    Vision backbone for Prismatic models that handles image feature extraction.

    Supports both single backbone (e.g., SigLIP) and fused backbone (e.g., SigLIP + DINOv2) configurations.
    For fused backbones, features from both models are concatenated along the feature dimension.
    """

    def __init__(
        self,
        use_fused_vision_backbone: bool,
        image_sizes: List[int],
        timm_model_ids: List[str],
        timm_override_act_layers: List[Optional[str]],
        parallel_fused_vision_backbone: bool = True,
    ) -> None:
        """
        Initialize the vision backbone.

        Args:
            use_fused_vision_backbone: Whether to use two backbones and fuse their features
            image_sizes: List of image sizes for each backbone
            timm_model_ids: List of TIMM model IDs to use for each backbone
            timm_override_act_layers: List of activation layer overrides for each backbone
        """
        super().__init__()
        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.num_images_in_input = 1  # Default value, can be overridden later
        self.parallel_fused_vision_backbone = bool(parallel_fused_vision_backbone)
        self._nvtx_enabled = False

        # Validate number of (fused) vision backbones
        if len(timm_model_ids) > 2:
            raise ValueError("Prismatic models only support up to 2 (fused) vision backbones!")

        # Create primary featurizer
        self.featurizer = self._create_featurizer(
            model_id=timm_model_ids[0], img_size=image_sizes[0], act_layer=timm_override_act_layers[0]
        )
        self.embed_dim = self.featurizer.embed_dim

        # Create secondary featurizer if using fused backbone
        if self.use_fused_vision_backbone:
            self.fused_featurizer = self._create_featurizer(
                model_id=timm_model_ids[1], img_size=image_sizes[1], act_layer=timm_override_act_layers[1]
            )
            self.embed_dim += self.fused_featurizer.embed_dim

        # Patch LayerScale modules for HF compatibility
        self._patch_layer_scales()

    def _create_featurizer(self, model_id: str, img_size: int, act_layer: Optional[str]) -> nn.Module:
        """
        Create a TIMM-based featurizer model with appropriate configurations.

        Args:
            model_id: The TIMM model ID to load
            img_size: Input image size for the model
            act_layer: Override for the activation layer type

        Returns:
            A configured featurizer model
        """
        featurizer = timm.create_model(
            model_id,
            pretrained=False,
            num_classes=0,
            img_size=img_size,
            act_layer=act_layer,
        )

        # Monkey-patch the forward function to extract the second-to-last layer features
        num_blocks = len(featurizer.blocks)
        featurizer.forward = unpack_tuple(partial(featurizer.get_intermediate_layers, n={num_blocks - 2}))

        return featurizer

    def _patch_layer_scales(self) -> None:
        """
        Patch all LayerScale modules to be compatible with HF's parameter naming.

        HF Transformers overwrites parameters with names containing 'gamma',
        so we need to rename and modify the forward method.
        """
        # Patch primary featurizer
        for module in self.featurizer.modules():
            if isinstance(module, LayerScale):
                ls_apply_patch(module)

        # Patch secondary featurizer if it exists
        if self.use_fused_vision_backbone:
            for module in self.fused_featurizer.modules():
                if isinstance(module, LayerScale):
                    ls_apply_patch(module)

    def get_num_patches(self) -> int:
        """
        Returns the number of vision patches output by the vision backbone.

        Returns:
            Number of patches per image
        """
        return self.featurizer.patch_embed.num_patches

    def get_num_images_in_input(self) -> int:
        """
        Returns the number of input images for the vision backbone.

        Returns:
            Number of images expected in the input
        """
        return self.num_images_in_input

    def set_num_images_in_input(self, num_images_in_input: int) -> None:
        """
        Sets the number of input images for the vision backbone.

        Args:
            num_images_in_input: Number of images to expect in the input
        """
        self.num_images_in_input = num_images_in_input

    def set_runtime_profile_options(
        self,
        *,
        nvtx_enabled: Optional[bool] = None,
        parallel_fused_vision_backbone: Optional[bool] = None,
    ) -> None:
        if nvtx_enabled is not None:
            self._nvtx_enabled = bool(nvtx_enabled)
        if parallel_fused_vision_backbone is not None:
            self.parallel_fused_vision_backbone = bool(parallel_fused_vision_backbone)

    @contextmanager
    def _nvtx_range(self, name: str):
        use_nvtx = bool(self._nvtx_enabled and torch.cuda.is_available())
        if use_nvtx:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if use_nvtx:
                torch.cuda.nvtx.range_pop()

    def _run_fused_backbones(self, img: torch.Tensor, img_fused: torch.Tensor, image_idx: Optional[int] = None):
        image_suffix = f".image_{image_idx}" if image_idx is not None else ""
        primary_name = f"vision_encoder.primary{image_suffix}"
        secondary_name = f"vision_encoder.secondary{image_suffix}"

        use_parallel = bool(
            self.parallel_fused_vision_backbone
            and img.is_cuda
            and torch.cuda.is_available()
        )
        if not use_parallel:
            with self._nvtx_range(primary_name):
                patches = self.featurizer(img)
            with self._nvtx_range(secondary_name):
                patches_fused = self.fused_featurizer(img_fused)
            return patches, patches_fused

        device = img.device
        current_stream = torch.cuda.current_stream(device=device)
        fused_stream = torch.cuda.Stream(device=device)

        with self._nvtx_range(primary_name):
            patches = self.featurizer(img)

        with torch.cuda.stream(fused_stream):
            fused_stream.wait_stream(current_stream)
            with self._nvtx_range(secondary_name):
                patches_fused = self.fused_featurizer(img_fused)

        current_stream.wait_stream(fused_stream)
        return patches, patches_fused

    def _prepare_patch_tokens(self, featurizer: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
        """Build token sequence right before transformer blocks."""
        patch_embeds = featurizer.patch_embed(pixel_values)

        if hasattr(featurizer, "_pos_embed"):
            patch_embeds = featurizer._pos_embed(patch_embeds)
        elif hasattr(featurizer, "pos_embed") and featurizer.pos_embed is not None:
            pos_embed = featurizer.pos_embed
            if (
                hasattr(featurizer, "cls_token")
                and featurizer.cls_token is not None
                and pos_embed.shape[1] == patch_embeds.shape[1] + 1
            ):
                cls_token = featurizer.cls_token.expand(patch_embeds.shape[0], -1, -1)
                patch_embeds = torch.cat((cls_token, patch_embeds), dim=1)
            patch_embeds = patch_embeds + pos_embed[:, : patch_embeds.shape[1], :].to(dtype=patch_embeds.dtype)

        if hasattr(featurizer, "patch_drop") and featurizer.patch_drop is not None:
            patch_embeds = featurizer.patch_drop(patch_embeds)
        if hasattr(featurizer, "norm_pre") and featurizer.norm_pre is not None:
            patch_embeds = featurizer.norm_pre(patch_embeds)

        return patch_embeds

    def _forward_pruned_single_featurizer(
        self,
        featurizer: nn.Module,
        pixel_values: torch.Tensor,
        keep_mask: torch.Tensor,
        img_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a ViT featurizer on kept patch tokens only (per-sample variable length)."""
        if keep_mask.dim() != 2:
            raise ValueError(f"keep_mask must have shape [B, N], got {tuple(keep_mask.shape)}")

        tokens = self._prepare_patch_tokens(featurizer, pixel_values)
        batch_size, total_tokens, hidden_dim = tokens.shape
        num_patches = int(featurizer.patch_embed.num_patches)
        if keep_mask.shape != (batch_size, num_patches):
            raise ValueError(
                f"keep_mask shape {tuple(keep_mask.shape)} does not match patch tokens {(batch_size, num_patches)}"
            )

        prefix_count = max(total_tokens - num_patches, 0)
        target_block_idx = max(len(featurizer.blocks) - 2, 0)

        per_sample_outputs: list[torch.Tensor] = []
        lengths: list[int] = []
        for batch_idx in range(batch_size):
            if not bool(img_mask[batch_idx].item()):
                per_sample_outputs.append(tokens.new_zeros((0, hidden_dim)))
                lengths.append(0)
                continue

            keep_idx = torch.nonzero(keep_mask[batch_idx], as_tuple=False).squeeze(-1)
            if keep_idx.numel() == 0:
                per_sample_outputs.append(tokens.new_zeros((0, hidden_dim)))
                lengths.append(0)
                continue

            sample = tokens[batch_idx : batch_idx + 1]
            patch_tokens = sample[:, prefix_count:, :].index_select(1, keep_idx)
            if prefix_count > 0:
                sample_tokens = torch.cat((sample[:, :prefix_count, :], patch_tokens), dim=1)
            else:
                sample_tokens = patch_tokens

            for block_idx, block in enumerate(featurizer.blocks):
                sample_tokens = block(sample_tokens)
                if block_idx == target_block_idx:
                    break

            if prefix_count > 0:
                sample_tokens = sample_tokens[:, prefix_count:, :]

            sample_tokens = sample_tokens.squeeze(0)
            per_sample_outputs.append(sample_tokens)
            lengths.append(sample_tokens.shape[0])

        max_len = max(lengths) if lengths else 0
        padded = tokens.new_zeros((batch_size, max_len, hidden_dim))
        pad_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=tokens.device)
        for batch_idx, length in enumerate(lengths):
            if length > 0:
                padded[batch_idx, :length] = per_sample_outputs[batch_idx]
                pad_mask[batch_idx, :length] = True

        return padded, pad_mask

    def forward_pruned(
        self,
        pixel_values: torch.Tensor,
        keep_token_masks: list[torch.Tensor],
        img_masks: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run vision backbone with patch-token pruning applied before transformer blocks."""
        expected_images = max(1, int(self.num_images_in_input))
        if len(keep_token_masks) != expected_images:
            raise ValueError(
                f"Expected {expected_images} keep masks, got {len(keep_token_masks)}."
            )
        if len(img_masks) != expected_images:
            raise ValueError(
                f"Expected {expected_images} image masks, got {len(img_masks)}."
            )

        pruned_embs: list[torch.Tensor] = []
        pruned_pad_masks: list[torch.Tensor] = []

        if self.num_images_in_input == 1:
            if not self.use_fused_vision_backbone:
                with self._nvtx_range("vision_encoder.primary.pruned"):
                    emb, pad_mask = self._forward_pruned_single_featurizer(
                        self.featurizer,
                        pixel_values,
                        keep_token_masks[0],
                        img_masks[0],
                    )
                pruned_embs.append(emb)
                pruned_pad_masks.append(pad_mask)
                return pruned_embs, pruned_pad_masks

            img, img_fused = torch.split(pixel_values, [3, 3], dim=1)
            with self._nvtx_range("vision_encoder.primary.pruned"):
                emb_primary, mask_primary = self._forward_pruned_single_featurizer(
                    self.featurizer,
                    img,
                    keep_token_masks[0],
                    img_masks[0],
                )
            with self._nvtx_range("vision_encoder.secondary.pruned"):
                emb_secondary, mask_secondary = self._forward_pruned_single_featurizer(
                    self.fused_featurizer,
                    img_fused,
                    keep_token_masks[0],
                    img_masks[0],
                )
            if emb_primary.shape[:2] != emb_secondary.shape[:2]:
                raise RuntimeError("Fused vision encoders returned mismatched pruned sequence lengths.")
            pruned_embs.append(torch.cat((emb_primary, emb_secondary), dim=2))
            pruned_pad_masks.append(mask_primary & mask_secondary)
            return pruned_embs, pruned_pad_masks

        assert self.use_fused_vision_backbone, "Multi-image inputs require using fused backbone!"
        images = torch.split(pixel_values, [6] * self.num_images_in_input, dim=1)
        for image_idx, image in enumerate(images):
            img_regular, img_fused = torch.split(image, [3, 3], dim=1)
            with self._nvtx_range(f"vision_encoder.primary.image_{image_idx}.pruned"):
                emb_primary, mask_primary = self._forward_pruned_single_featurizer(
                    self.featurizer,
                    img_regular,
                    keep_token_masks[image_idx],
                    img_masks[image_idx],
                )
            with self._nvtx_range(f"vision_encoder.secondary.image_{image_idx}.pruned"):
                emb_secondary, mask_secondary = self._forward_pruned_single_featurizer(
                    self.fused_featurizer,
                    img_fused,
                    keep_token_masks[image_idx],
                    img_masks[image_idx],
                )
            if emb_primary.shape[:2] != emb_secondary.shape[:2]:
                raise RuntimeError("Fused vision encoders returned mismatched pruned sequence lengths.")
            pruned_embs.append(torch.cat((emb_primary, emb_secondary), dim=2))
            pruned_pad_masks.append(mask_primary & mask_secondary)

        return pruned_embs, pruned_pad_masks

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Implements the forward pass for the vision backbone.

        If `self.use_fused_vision_backbone == True`, uses both SigLIP and DINOv2 transformers to extract visual features
        (otherwise uses SigLIP only). Allows multi-image inputs (but only for fused vision backbone).

        Args:
            pixel_values (torch.Tensor): Pixels for input image(s), (B, C, H, W).
        """
        if self.num_images_in_input == 1:
            if not self.use_fused_vision_backbone:
                with self._nvtx_range("vision_encoder.primary"):
                    return self.featurizer(pixel_values)

            # Split `pixel_values :: [bsz, 2 * 3, resolution, resolution]` =>> featurize =>> channel stack
            img, img_fused = torch.split(pixel_values, [3, 3], dim=1)
            patches, patches_fused = self._run_fused_backbones(img, img_fused)

            return torch.cat([patches, patches_fused], dim=2)

        else:
            assert self.use_fused_vision_backbone, "Multi-image inputs require using fused backbone!"

            # Split `pixel_values` into individual images (each with 6 channels: 3 for SigLIP + 3 for DINOv2)
            images = torch.split(pixel_values, [6] * self.num_images_in_input, dim=1)

            # Process each image and collect patches
            all_patches = []
            for img in images:
                # Split each image further into two stacks of channels (each with 3 channels)
                img_regular, img_fused = torch.split(img, [3, 3], dim=1)

                # Get patches from both SigLIP and DINOv2 vision transformers
                patches, patches_fused = self._run_fused_backbones(
                    img_regular,
                    img_fused,
                    image_idx=len(all_patches),
                )

                # Concatenate SigLIP and DINOv2 patches along the hidden dimension
                combined_patches = torch.cat([patches, patches_fused], dim=2)
                all_patches.append(combined_patches)

            # Concatenate all patches along the patch dimension
            return torch.cat(all_patches, dim=1)


# === Prismatic Projector (nn.Module) Definitions ===
class PrismaticProjector(nn.Module):
    def __init__(self, use_fused_vision_backbone: bool, vision_dim: int, llm_dim: int) -> None:
        super().__init__()
        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.vision_dim, self.llm_dim = vision_dim, llm_dim

        # Switch on `use_fused_vision_backbone` =>> use slightly different MLPs and projection factors!
        if not self.use_fused_vision_backbone:
            self.fc1 = nn.Linear(self.vision_dim, self.llm_dim, bias=True)
            self.fc2 = nn.Linear(self.llm_dim, self.llm_dim, bias=True)
            self.act_fn1 = nn.GELU()
        else:
            initial_projection_dim = 4 * vision_dim
            self.fc1 = nn.Linear(self.vision_dim, initial_projection_dim, bias=True)
            self.fc2 = nn.Linear(initial_projection_dim, self.llm_dim, bias=True)
            self.fc3 = nn.Linear(self.llm_dim, self.llm_dim, bias=True)
            self.act_fn1 = nn.GELU()
            self.act_fn2 = nn.GELU()

    def forward(self, img_patches: torch.Tensor) -> torch.Tensor:
        if not self.use_fused_vision_backbone:
            projected_features = self.fc1(img_patches)
            projected_features = self.act_fn1(projected_features)
            projected_features = self.fc2(projected_features)
        else:
            projected_features = self.fc1(img_patches)
            projected_features = self.act_fn1(projected_features)
            projected_features = self.fc2(projected_features)
            projected_features = self.act_fn2(projected_features)
            projected_features = self.fc3(projected_features)

        return projected_features


# === Main HF Class Definitions ===
@dataclass
class PrismaticCausalLMOutputWithPast(ModelOutput):
    """Base class for Prismatic casual (visually-conditioned) language model outputs; also exposes visual features."""

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None

    # Additions for VLMs
    projector_features: Optional[torch.FloatTensor] = None


class PrismaticPreTrainedModel(PreTrainedModel):
    config_class: PretrainedConfig = PrismaticConfig
    base_model_prefix: str = "model"
    supports_gradient_checkpointing: bool = True

    _no_split_modules: ClassVar[List[str]] = ["PrismaticProjector"]
    _skip_keys_device_placement: str = "past_key_values"
    _supports_flash_attn_2: bool = True

    def _init_weights(self, module: nn.Module) -> None:
        # Important :: this HF ported version is *not* meant for training from scratch; only inference and fine-tuning!
        #   => As such, this init_weights code is not correct; if training VLMs from scratch, use the main codebase at
        #      https://github.com/TRI-ML/prismatic-vlms
        std = (
            self.config.initializer_range
            if hasattr(self.config, "initializer_range")
            else self.config.text_config.initializer_range
        )

        if hasattr(module, "class_embedding"):
            module.class_embedding.data.normal_(mean=0.0, std=std)

        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @property
    def _supports_sdpa(self) -> bool:
        """Check LLM supports SDPA Attention"""
        return self.language_model._supports_sdpa


class PrismaticForConditionalGeneration(PrismaticPreTrainedModel):
    def __init__(self, config: PrismaticConfig) -> None:
        super().__init__(config)

        # [Validation] Lightweight Validate on `config` Fields + Dependency Versions
        if config.use_fused_vision_backbone is None:
            raise ValueError("Missing config field `use_fused_vision_backbone`")

        if timm.__version__ not in {"0.9.10", "0.9.11", "0.9.12", "0.9.16"}:
            raise NotImplementedError(
                "TIMM Version must be >= 0.9.10 and < 1.0.0 (breaking); please raise a GitHub Issue "
                "if you urgently need support for latest TIMM versions."
            )

        if (transformers.__version__ != "4.40.1") or (tokenizers.__version__ != "0.19.1"):
            logger.warning(
                f"Expected `transformers==4.40.1` and `tokenizers==0.19.1` but got "
                f"`transformers=={transformers.__version__}` and `tokenizers=={tokenizers.__version__}`; "
                f"there might be inference-time regressions due to dependency changes. If in doubt, please"
                f"use the above versions."
            )

        # Instantiate PrismaticVisionBackbone (w/ Potential Fused Backbone)
        self.vision_backbone = PrismaticVisionBackbone(
            config.use_fused_vision_backbone,
            config.image_sizes,
            config.timm_model_ids,
            config.timm_override_act_layers,
            parallel_fused_vision_backbone=bool(getattr(config, "parallel_fused_vision_backbone", True)),
        )

        # Create Multimodal Projector
        self.projector = PrismaticProjector(
            config.use_fused_vision_backbone,
            vision_dim=self.vision_backbone.embed_dim,
            llm_dim=config.text_config.hidden_size,
        )

        # Instantiate LLM Backbone
        if not hasattr(config.text_config, "proportion_attn_var"):
            config.text_config.proportion_attn_var = None
        if not hasattr(config.text_config, "reusable_patches"):
            config.text_config.reusable_patches = None
        self.language_model = AutoModelForCausalLM.from_config(
            config.text_config, attn_implementation=config._attn_implementation
        )
        self.vocab_size = config.text_config.vocab_size
        self.pad_token_id = config.pad_token_id
        self.llm_dim = config.text_config.hidden_size

        # HF Boilerplate =>> initializes weights via `_init_weights()` and sets gradient checkpointing
        self.post_init()

    # === `PreTrainedModel` Boilerplate ===
    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.language_model.set_output_embeddings(new_embeddings)

    def get_decoder(self) -> nn.Module:
        return self.language_model.get_decoder()

    def set_decoder(self, decoder: nn.Module) -> None:
        self.language_model.set_decoder(decoder)

    def tie_weights(self) -> None:
        self.language_model.tie_weights()  # Note: `Llama-2` and `Mistral` don't tie weights (no-op)

    def resize_token_embeddings(
        self, new_num_tokens: Optional[int] = None, pad_to_multiple_of: Optional[int] = None
    ) -> nn.Embedding:
        updated_embeddings = self.language_model.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)

        # Update config/instance variables
        self.config.text_config.vocab_size = updated_embeddings.num_embeddings
        self.vocab_size = updated_embeddings.num_embeddings

        return updated_embeddings

    def _replace_input_embeddings(self, input_embeddings, all_actions_mask, noisy_action_features):
        """
        Replace embeddings in input_embeddings at positions where all_actions_mask is True
        with embeddings from noisy_action_features, using vectorized operations.

        Args:
            input_embeddings: Tensor of shape (B, S, D)
            all_actions_mask: Boolean tensor of shape (B, S)
            noisy_action_features: Tensor of shape (B, K, D) where K is the number of True values in mask per sample

        Returns:
            Modified input_embeddings tensor
        """
        # Clone input to avoid modifying the original tensor
        new_input_embeddings = input_embeddings.clone()

        # Create a tensor with the same shape of input_embeddings to hold the noisy action features
        repositioned_noisy_action_features = torch.zeros_like(input_embeddings)

        # Create batch indices for splicing
        batch_indices = torch.arange(input_embeddings.shape[0], device=input_embeddings.device)
        batch_indices = batch_indices.unsqueeze(1).expand(-1, noisy_action_features.shape[1])

        # Get indices where mask is True for each sample
        masked_indices = torch.stack([torch.where(mask)[0] for mask in all_actions_mask])

        # Move the noisy action features into their correct positions
        repositioned_noisy_action_features[batch_indices, masked_indices] = noisy_action_features

        # Combine original input embeddings and noisy action embeddings using the mask
        new_input_embeddings = torch.where(
            all_actions_mask.unsqueeze(-1), repositioned_noisy_action_features, new_input_embeddings
        )

        return new_input_embeddings

    def _process_action_masks(self, labels):
        """Helper to get action masks from labels"""
        current_action_mask = get_current_action_mask(labels)
        next_actions_mask = get_next_actions_mask(labels)
        all_actions_mask = current_action_mask | next_actions_mask  # (B, seq_len)
        return all_actions_mask

    def _process_vision_features(self, pixel_values, language_embeddings=None, use_film=False, project_to_llm=True):
        """Process vision features with optional FiLM conditioning"""
        if use_film:
            # FiLM: Infuse language inputs into visual features
            patch_features = self.vision_backbone(pixel_values, language_embeddings)  # (bsz, 256 * num_images, D)
        else:
            patch_features = self.vision_backbone(pixel_values)  # (bsz, 256 * num_images, D)

        if not project_to_llm:
            return patch_features

        # Project patch embeddings into language embedding space
        return self.projector(patch_features)

    def _process_proprio_features(self, projected_patch_embeddings, proprio, proprio_projector):
        """Process proprioceptive features and append to vision features"""
        if proprio_projector is not None and proprio is not None:
            # projected_patch_embeddings: (bsz, num_patches * num_images, llm_dim)
            # proprio: (bsz, proprio_dim) or (propro_dim,)
            proprio = proprio.reshape(projected_patch_embeddings.shape[0], -1)  # (bsz, proprio_dim)
            proprio_features = proprio_projector(proprio)  # (bsz, llm_dim)
            proprio_features = proprio_features.unsqueeze(dim=1)  # (bsz, 1, llm_dim)
            # For simplicity, just append proprio token to the end of projected vision patch tokens
            return torch.cat((projected_patch_embeddings, proprio_features), dim=1)
        return projected_patch_embeddings

    def _build_multimodal_attention(
        self,
        input_embeddings,
        projected_patch_embeddings,
        attention_mask,
        projected_patch_attention_mask=None,
    ):
        """Build multimodal embeddings and attention mask"""
        # Update attention mask
        if projected_patch_attention_mask is None and attention_mask is not None:
            projected_patch_attention_mask = torch.full(
                (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
                fill_value=True,
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )

        # Build multimodal embeddings & attention mask; insert embeddings after <BOS> token (1:)
        multimodal_embeddings = torch.cat(
            [input_embeddings[:, :1, :], projected_patch_embeddings, input_embeddings[:, 1:, :]], dim=1
        )

        multimodal_attention_mask = None
        if attention_mask is not None:
            multimodal_attention_mask = torch.cat(
                [attention_mask[:, :1], projected_patch_attention_mask, attention_mask[:, 1:]], dim=1
            )

        return multimodal_embeddings, multimodal_attention_mask

    def _build_multimodal_labels(self, labels, projected_patch_embeddings):
        """Build multimodal labels with IGNORE_INDEX for patch embeddings"""
        if labels is not None:
            projected_patch_labels = torch.full(
                (projected_patch_embeddings.shape[0], projected_patch_embeddings.shape[1]),
                fill_value=IGNORE_INDEX,
                dtype=labels.dtype,
                device=labels.device,
            )
            return torch.cat([labels[:, :1], projected_patch_labels, labels[:, 1:]], dim=1)
        return None

    # === Core Prismatic VLM `forward()` Logic ===
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_projector_features: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        proprio=None,
        proprio_projector=None,
        noisy_actions=None,
        noisy_action_projector=None,
        diffusion_timestep_embeddings=None,
        use_film: bool = False,
    ) -> Union[Tuple, PrismaticCausalLMOutputWithPast]:
        """Run a forward pass through the VLM, returning a PrismaticCausalLMOutputWithPast instance."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_projector_features = output_projector_features if output_projector_features is not None else False
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Respect `use_cache` only if not training (even if `gradient_checkpointing` is off)
        use_cache = use_cache and not self.training

        # Instantiate Placeholder for Projector Features
        projected_patch_embeddings = None

        # === Handle Generation with Cache (`input_ids.shape[1] == 1`) =>> requires `past_keys_values` ===
        if input_ids.shape[1] == 1:
            assert input_ids.shape[0] == 1, "Generation is only currently supported for batch size of 1!"
            assert past_key_values is not None, "You must provide `past_key_values` during cached generation!"
            assert labels is None, "Unexpected key `labels` provided during cached generation!"

            language_model_output = self.language_model(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=None,
                past_key_values=past_key_values,
                inputs_embeds=None,
                labels=None,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        # === Handle Unimodal Forward ===
        elif pixel_values is None:
            assert (input_ids is not None) and (inputs_embeds is None), "Missing `input_ids` in language-only forward!"
            assert past_key_values is None, "Unexpected key `past_key_values` provided during language-only forward!"

            language_model_output = self.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=None,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        # === Handle Multimodal Forward ===
        elif (input_ids.shape[0] == pixel_values.shape[0]) or (inputs_embeds.shape[0] == pixel_values.shape[0]):
            assert past_key_values is None, "Unexpected key `past_key_values` provided during multimodal forward!"

            # Get input embeddings (from language model embeddings)
            input_embeddings = self.get_input_embeddings()(input_ids)  # (B, seq_len, D)

            # Extract action masks
            all_actions_mask = self._process_action_masks(labels)

            # Extract the language portion of the input embeddings (i.e. remove the action tokens portion)
            language_embeddings = input_embeddings[~all_actions_mask].reshape(
                input_embeddings.shape[0], -1, input_embeddings.shape[2]
            )  # (B, lang_seq_len, llm_dim)

            # Get visual features
            projected_patch_embeddings = self._process_vision_features(pixel_values, language_embeddings, use_film)

            # Add proprioceptive state if provided
            projected_patch_embeddings = self._process_proprio_features(
                projected_patch_embeddings, proprio, proprio_projector
            )

            # [Diffusion] Add diffusion timestep embedding if provided
            if diffusion_timestep_embeddings is not None:
                # For simplicity, just append diffusion timestep embedding to the end of projected vision patch tokens
                projected_patch_embeddings = torch.cat(
                    (projected_patch_embeddings, diffusion_timestep_embeddings), dim=1
                )

            # Process action embeddings
            if noisy_actions is not None:
                # Get mask corresponding to all action tokens
                all_actions_mask = self._process_action_masks(labels)

                # Reshape noisy actions into individual action tokens
                # noisy_actions: (B, chunk_len, action_dim) -> (B, chunk_len * action_dim, 1)
                B = noisy_actions.shape[0]
                noisy_actions = noisy_actions.reshape(B, -1).unsqueeze(-1)

                # Project noisy action tokens into language model embedding space
                noisy_action_features = noisy_action_projector(noisy_actions)  # (B, chunk_len * action_dim, llm_dim)

                # Replace embeddings of the action tokens with noisy action embeddings
                input_embeddings = self._replace_input_embeddings(
                    input_embeddings, all_actions_mask, noisy_action_features
                )
            else:
                # Replace the embeddings of the action tokens with zeros
                # (Later on, the positional embeddings will be added to them)
                all_actions_mask = all_actions_mask.unsqueeze(-1)  # (B, seq_len, 1)
                input_embeddings = input_embeddings * ~all_actions_mask

            # Build multimodal embeddings & attention mask
            multimodal_embeddings, multimodal_attention_mask = self._build_multimodal_attention(
                input_embeddings, projected_patch_embeddings, attention_mask
            )

            # Build labels for multimodal sequence if needed
            multimodal_labels = self._build_multimodal_labels(labels, projected_patch_embeddings)

            # Dispatch to language model
            language_model_output = self.language_model(
                input_ids=None,
                attention_mask=multimodal_attention_mask,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=multimodal_embeddings,
                labels=multimodal_labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        # === Otherwise =>> Assume Invalid! ===
        elif (input_ids.shape[0] != pixel_values.shape[0]) or (inputs_embeds.shape[0] != pixel_values.shape[0]):
            raise ValueError("Non-homogenous batch of (text, image) input -- forward() does not support mixed batches!")

        else:
            raise ValueError(
                "Invalid PrismaticForConditionalGeneration `forward()` call with provided arguments:\n"
                f"=> `input_ids` = {input_ids is not None}\n"
                f"=> `attention_mask` = {attention_mask is not None}\n"
                f"=> `pixel_values` = {pixel_values is not None}\n"
                f"=> `labels` = {labels is not None}\n"
                f"=> `input_embeds` = {inputs_embeds is not None}\n"
                f"=> `past_key_values` = {past_key_values is not None}\n"
                f"=> `use_cache` = {use_cache}"
            )

        # Unpack `language_model_output` and return PrismaticCausalLMOutputWithPast (or tuple if not `return_dict`)
        if not return_dict:
            if output_projector_features and (projected_patch_embeddings is not None):
                return *language_model_output, projected_patch_embeddings

            return language_model_output

        return PrismaticCausalLMOutputWithPast(
            loss=language_model_output.loss,
            logits=language_model_output.logits,
            past_key_values=language_model_output.past_key_values,
            hidden_states=language_model_output.hidden_states,
            attentions=language_model_output.attentions,
            projector_features=projected_patch_embeddings,
        )

    # === GenerationMixin Methods ===
    def prepare_inputs_for_generation(
        self,
        input_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: str,
    ) -> Dict[str, torch.Tensor]:
        """Borrowed from `LlamaForCausalLM` and simplified for batch size = 1; mirrors original PrismaticVLM logic."""
        if ((input_ids is not None) and (input_ids.shape[0] > 1)) or (
            (inputs_embeds is not None) and (inputs_embeds.shape[0] > 1)
        ):
            raise ValueError("Generation with batch size > 1 is not currently supported!")

        # Handle `past_key_values` (cache) =>> assume `input_ids` just has unprocessed tokens
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]

        # If `input_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"input_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        # Make sure `pixel_values` are preserved in `model_inputs`
        model_inputs.update(
            {
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
            }
        )

        return model_inputs

    # Defer to Language Model (all handle this differently, with different return types)
    def _reorder_cache(self, *args, **kwargs) -> Any:
        return self.language_model._reorder_cache(*args, **kwargs)


class OpenVLAForActionPrediction(PrismaticForConditionalGeneration):
    config_class: PretrainedConfig = OpenVLAConfig

    def __init__(self, config: OpenVLAConfig) -> None:
        super().__init__(config)
        self.norm_stats = config.norm_stats

        # Compute action bins
        self.bins = np.linspace(-1, 1, config.n_action_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

        # Compute vocab size for de-tokenization -- revert added "multiple of"
        self.vocab_size = self.config.text_config.vocab_size - self.config.pad_to_multiple_of
        self._token_selection_state = TokenSelectionState()
        self.reset_cuda_latency_stats()

    def reset_token_selection_state(self) -> None:
        self._token_selection_state.reset()

    def get_token_selection_state(self) -> dict[str, torch.Tensor | str] | None:
        return get_stacked_token_selection_state(self._token_selection_state)

    def reset_cuda_latency_stats(self) -> None:
        self._cuda_latency_ms = {
            "overall": [],
            "baseline": [],
            "scoring_frame": [],
            "pruned_frame": [],
            "token_selection_unpruned": [],
            "vla_cache": [],
        }

    def get_cuda_latency_samples(self) -> dict[str, list[float]]:
        return {
            bucket: list(samples)
            for bucket, samples in self._cuda_latency_ms.items()
            if samples
        }

    def _start_cuda_latency_timer(self):
        device = next(self.parameters()).device
        if device.type != "cuda":
            return None
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        return device, start, end

    def _record_cuda_latency(self, timer, *buckets: str, include_overall: bool = True):
        if timer is None:
            return
        device, start, end = timer
        end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start.elapsed_time(end))
        if include_overall:
            self._cuda_latency_ms["overall"].append(elapsed_ms)
        for bucket in buckets:
            if not bucket:
                continue
            if bucket not in self._cuda_latency_ms:
                self._cuda_latency_ms[bucket] = []
            self._cuda_latency_ms[bucket].append(elapsed_ms)

    @contextmanager
    def _cuda_profile_section(self, name: str, *buckets: str):
        use_cuda = next(self.parameters()).device.type == "cuda"
        use_nvtx = bool(getattr(self, "_cuda_profile_nvtx_enabled", False))
        use_stage_timing = bool(getattr(self, "_cuda_profile_stage_timing_enabled", False))

        timer = self._start_cuda_latency_timer() if (use_cuda and use_stage_timing) else None
        if use_cuda and use_nvtx:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if timer is not None:
                self._record_cuda_latency(timer, *buckets, include_overall=False)
            if use_cuda and use_nvtx:
                torch.cuda.nvtx.range_pop()

    def _compute_ace_scores(
        self,
        *,
        language_model_output,
        normalized_actions_tensor: torch.Tensor,
        num_prompt_tokens: int,
        num_patch_tokens_total: int,
        num_visual_tokens: int,
    ) -> list[torch.Tensor] | None:
        if language_model_output.attentions is None:
            return None
        if num_visual_tokens <= 0:
            return None

        if normalized_actions_tensor.dim() != 3:
            raise ValueError("Expected normalized_actions_tensor to have shape [batch, chunk, action_dim].")

        batch_size, chunk_size, _ = normalized_actions_tensor.shape
        ace_variant = getattr(self.config, "ace_variant", "original")
        ace_action_mode = getattr(self.config, "ace_action_mode", "all")
        attentions = [
            attn
            for attn in language_model_output.attentions
            if torch.is_tensor(attn)
            and attn.ndim == 4
            and attn.shape[0] == batch_size
            and attn.shape[-1] == attn.shape[-2]
        ]
        if not attentions:
            return None

        if ace_action_mode == "second_half":
            target_action_start = chunk_size // 2
            target_action_end = chunk_size
        elif ace_action_mode == "custom":
            target_action_start = min(int(getattr(self.config, "ace_action_start", 0)), chunk_size)
            configured_end = int(getattr(self.config, "ace_action_end", -1))
            target_action_end = chunk_size if configured_end < 0 else min(configured_end, chunk_size)
        else:
            target_action_start = 0
            target_action_end = chunk_size

        if target_action_end <= target_action_start:
            raise ValueError(
                "ACE selected an empty action range: "
                f"mode={ace_action_mode}, start={target_action_start}, end={target_action_end}, "
                f"chunk_size={chunk_size}"
            )

        objective_actions = normalized_actions_tensor[:, target_action_start:target_action_end, :].float()
        if not objective_actions.requires_grad:
            return None

        action_token_start = num_patch_tokens_total + num_prompt_tokens
        query_start = action_token_start + target_action_start * ACTION_DIM
        query_end = action_token_start + target_action_end * ACTION_DIM
        visual_indices = torch.arange(1, 1 + num_visual_tokens, device=objective_actions.device)

        if self.config.ace_backprop_mode == "all_layers":
            if ace_variant == "no_relu":
                raise ValueError(
                    "ace_variant='no_relu' is only supported with ace_backprop_mode='last_layer'. "
                    "The all_layers relevance propagation path assumes non-negative transfer scores."
                )
            differentiable_attentions = [attn for attn in attentions if attn.requires_grad]
            if not differentiable_attentions:
                return None
            seq_len = differentiable_attentions[0].shape[-1]
            diag = torch.arange(seq_len, device=objective_actions.device)
            relevance = torch.eye(seq_len, device=objective_actions.device, dtype=torch.float32)
            relevance = relevance.unsqueeze(0).repeat(batch_size, 1, 1)

            if ace_variant == "dimension_independent":
                action_dim = min(objective_actions.shape[-1], ACTION_DIM)
                if action_dim <= 0:
                    return None
                dim_attn_bars = None
                for dim_idx in range(action_dim):
                    objective_dim = objective_actions[:, :, dim_idx].sum()
                    dim_grads = torch.autograd.grad(
                        objective_dim,
                        differentiable_attentions,
                        retain_graph=(dim_idx < action_dim - 1),
                        allow_unused=True,
                    )
                    current_dim = []
                    for attn, grad in zip(differentiable_attentions, dim_grads, strict=True):
                        if grad is None:
                            current_dim.append(None)
                            continue
                        current_dim.append((attn.detach().float() * grad.float().abs()).mean(dim=1))
                    if dim_attn_bars is None:
                        dim_attn_bars = current_dim
                    else:
                        for idx, current in enumerate(current_dim):
                            if current is None:
                                continue
                            if dim_attn_bars[idx] is None:
                                dim_attn_bars[idx] = current
                            else:
                                dim_attn_bars[idx] = dim_attn_bars[idx] + current
                assert dim_attn_bars is not None
                for idx, value in enumerate(dim_attn_bars):
                    if value is not None:
                        dim_attn_bars[idx] = value / action_dim
                attn_bars = [value for value in dim_attn_bars if value is not None]
                if not attn_bars:
                    return None
            else:
                objective = (objective_actions ** 2).sum()
                grads = torch.autograd.grad(
                    objective,
                    differentiable_attentions,
                    retain_graph=False,
                    allow_unused=True,
                )
                attn_grad_pairs = [
                    (attn, grad)
                    for attn, grad in zip(differentiable_attentions, grads, strict=True)
                    if grad is not None
                ]
                if not attn_grad_pairs:
                    return None
                attn_bars = []
                for attn, grad in attn_grad_pairs:
                    attn_f = attn.detach().float()
                    grad_f = grad.float()
                    if ace_variant == "abs_heads":
                        attn_bars.append((grad_f * attn_f).abs().mean(dim=1))
                    elif ace_variant == "grad_only_relu":
                        attn_bars.append(torch.relu(grad_f.mean(dim=1)))
                    elif ace_variant == "no_relu":
                        attn_bars.append((grad_f * attn_f).mean(dim=1))
                    else:
                        attn_bars.append(torch.relu((grad_f * attn_f).mean(dim=1)))

            for attn_bar in attn_bars:
                attn_hat = attn_bar.clone()
                attn_hat[:, diag, diag] += 1.0
                attn_hat = attn_hat / attn_hat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                relevance = torch.bmm(relevance, attn_hat)

            score_vis = relevance[:, query_start:query_end, :][:, :, visual_indices].mean(dim=1)
            if ace_variant in {"original", "grad_only_relu"}:
                score_vis = torch.relu(score_vis)
            elif ace_variant == "no_relu":
                score_vis = score_vis
            else:
                score_vis = score_vis.abs()
        else:
            last_attn = next((attn for attn in reversed(attentions) if attn.requires_grad), None)
            if last_attn is None:
                return None
            if ace_variant == "dimension_independent":
                action_dim = min(objective_actions.shape[-1], ACTION_DIM)
                if action_dim <= 0:
                    return None
                attn_bar = None
                last_attn_f = last_attn.detach().float()
                for dim_idx in range(action_dim):
                    objective_dim = objective_actions[:, :, dim_idx].sum()
                    grad_dim = torch.autograd.grad(
                        objective_dim,
                        last_attn,
                        retain_graph=(dim_idx < action_dim - 1),
                        allow_unused=True,
                    )[0]
                    if grad_dim is None:
                        continue
                    contribution = (last_attn_f * grad_dim.float().abs()).mean(dim=1)
                    attn_bar = contribution if attn_bar is None else attn_bar + contribution
                if attn_bar is None:
                    return None
                attn_bar = attn_bar / action_dim
            else:
                objective = (objective_actions ** 2).sum()
                grad_last = torch.autograd.grad(
                    objective,
                    last_attn,
                    retain_graph=False,
                    allow_unused=True,
                )[0]
                if grad_last is None:
                    return None
                grad_attn = grad_last.float() * last_attn.detach().float()
                if ace_variant == "abs_heads":
                    attn_bar = grad_attn.abs().mean(dim=1)
                elif ace_variant == "grad_only_relu":
                    attn_bar = torch.relu(grad_last.float().mean(dim=1))
                elif ace_variant == "no_relu":
                    attn_bar = grad_attn.mean(dim=1)
                else:
                    attn_bar = torch.relu(grad_attn.mean(dim=1))
            score_vis = attn_bar[:, query_start:query_end, :][:, :, visual_indices].mean(dim=1)
            if ace_variant in {"original", "grad_only_relu"}:
                score_vis = torch.relu(score_vis)
            elif ace_variant == "no_relu":
                score_vis = score_vis
            else:
                score_vis = score_vis.abs()

        num_images = max(1, self.vision_backbone.get_num_images_in_input())
        patches_per_image = num_visual_tokens // num_images
        if patches_per_image * num_images != num_visual_tokens:
            raise ValueError("Unable to split visual tokens evenly across input images.")

        score_tokens = []
        for image_idx in range(num_images):
            start = image_idx * patches_per_image
            end = start + patches_per_image
            score_tokens.append(score_vis[:, start:end])

        return score_tokens

    def _update_interpretability_state(self, score_tokens: list[torch.Tensor]) -> None:
        metas = [infer_patch_grid(score_token.shape[-1]) for score_token in score_tokens]
        keep_token_masks = [torch.ones_like(score_token, dtype=torch.bool) for score_token in score_tokens]
        self._finalize_token_selection_state(
            score_tokens=score_tokens,
            metas=metas,
            keep_token_masks=keep_token_masks,
            eval_frame=True,
        )

    def _split_visual_patch_embeddings(self, visual_patch_embeddings: torch.Tensor) -> tuple[list[torch.Tensor], list]:
        num_images = max(1, self.vision_backbone.get_num_images_in_input())
        patches_per_image = self.vision_backbone.get_num_patches()
        expected = num_images * patches_per_image
        if visual_patch_embeddings.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} visual tokens but got {visual_patch_embeddings.shape[1]}."
            )

        image_embs = []
        metas = []
        for image_idx in range(num_images):
            start = image_idx * patches_per_image
            end = start + patches_per_image
            emb = visual_patch_embeddings[:, start:end, :]
            image_embs.append(emb)
            metas.append(infer_patch_grid(emb.shape[1]))
        return image_embs, metas

    def _combine_visual_embeddings(
        self,
        image_embs: list[torch.Tensor],
        image_pad_masks: list[torch.Tensor] | None = None,
        proprio_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        combined_embeddings = torch.cat(image_embs, dim=1)
        combined_pad_mask = None
        if image_pad_masks is not None:
            combined_pad_mask = torch.cat(image_pad_masks, dim=1)
            if attention_mask is not None:
                combined_pad_mask = combined_pad_mask.to(dtype=attention_mask.dtype, device=attention_mask.device)

        if proprio_features is not None:
            combined_embeddings = torch.cat((combined_embeddings, proprio_features), dim=1)
            if combined_pad_mask is not None:
                proprio_mask = torch.ones(
                    (combined_embeddings.shape[0], proprio_features.shape[1]),
                    dtype=combined_pad_mask.dtype,
                    device=combined_pad_mask.device,
                )
                combined_pad_mask = torch.cat((combined_pad_mask, proprio_mask), dim=1)

        return combined_embeddings, combined_pad_mask

    def _compute_effective_keep_token_bounds(self) -> tuple[int, int]:
        cfg = self.config
        state = self._token_selection_state

        if cfg.ace_dynamic_prune_mode == "l1_threshold":
            prev_l1 = state.last_actions_l1
            if prev_l1 is not None and prev_l1 > cfg.ace_l1_dynamic_prune_threshold:
                return cfg.ace_min_kept_tokens, cfg.ace_min_kept_tokens
            return cfg.ace_max_kept_tokens, cfg.ace_max_kept_tokens

        if cfg.ace_dynamic_prune_mode == "ema":
            ema_l1 = state.ema_l1
            raw_l1 = state.last_actions_l1
            if ema_l1 is not None and raw_l1 is not None and ema_l1 > 1e-8:
                dev = compute_relative_deviation(raw_l1, ema_l1)
                assert dev is not None
                eff = ratio_to_keep_tokens(
                    sigmoid_ratio(dev),
                    cfg.ace_min_kept_tokens,
                    cfg.ace_max_kept_tokens,
                    cfg.ace_ema_direction,
                )
                return eff, eff
            return cfg.ace_max_kept_tokens, cfg.ace_max_kept_tokens

        if cfg.ace_dynamic_prune_mode == "accel":
            ema_xyz = state.ema_accel_xyz
            raw_xyz = state.last_accel_xyz
            ema_rot = state.ema_accel_rot
            raw_rot = state.last_accel_rot
            if (
                ema_xyz is not None
                and raw_xyz is not None
                and ema_xyz > 1e-8
                and ema_rot is not None
                and raw_rot is not None
                and ema_rot > 1e-8
            ):
                xyz_dev = compute_relative_deviation(raw_xyz, ema_xyz)
                rot_dev = compute_relative_deviation(raw_rot, ema_rot)
                assert xyz_dev is not None and rot_dev is not None
                xyz_ratio = sigmoid_ratio(xyz_dev)
                rot_ratio = sigmoid_ratio(rot_dev)
                half_span = (cfg.ace_max_kept_tokens - cfg.ace_min_kept_tokens) / 2.0
                xyz_delta = xyz_ratio * half_span
                rot_delta = rot_ratio * half_span
                if cfg.ace_ema_direction == "reverse":
                    eff = int(round(cfg.ace_min_kept_tokens + xyz_delta + rot_delta))
                else:
                    eff = int(round(cfg.ace_max_kept_tokens - xyz_delta - rot_delta))
                eff = max(min(eff, cfg.ace_max_kept_tokens), cfg.ace_min_kept_tokens)
                return eff, eff
            return cfg.ace_max_kept_tokens, cfg.ace_max_kept_tokens

        return cfg.ace_prune_ratio, cfg.ace_prune_ratio

    def _finalize_token_selection_state(
        self,
        *,
        score_tokens: list[torch.Tensor],
        metas: list,
        keep_token_masks: list[torch.Tensor],
        eval_frame: bool,
    ) -> None:
        cfg = self.config
        state = self._token_selection_state
        score_regions = []
        important_regions = []
        overlay_labels = []
        overlay_grids = []
        keep_grids = []
        heatmap_grids = []

        for score_token, meta, keep_token in zip(score_tokens, metas, keep_token_masks, strict=True):
            score_region = compute_region_scores(score_token, meta.patches_per_side, cfg.region_patch_size)
            keep_region = compute_region_scores(
                keep_token.float(),
                meta.patches_per_side,
                cfg.region_patch_size,
            ) > 0.5
            important_region = keep_region
            clipped_region = torch.zeros_like(keep_region, dtype=torch.bool)
            important_token = keep_token
            clipped_token = torch.zeros_like(keep_token, dtype=torch.bool)
            overlay_label = build_overlay_labels(keep_token, important_token, clipped_token)

            score_regions.append(score_region)
            important_regions.append(important_region)
            overlay_labels.append(overlay_label)
            overlay_grids.append(overlay_label.view(score_token.shape[0], meta.patches_per_side, meta.patches_per_side))
            keep_grids.append(keep_token.view(score_token.shape[0], meta.patches_per_side, meta.patches_per_side))

            if cfg.ace_debug_heatmap or cfg.overlay_mode in {"heatmap", "heatmap_plain"}:
                region_side = meta.patches_per_side // cfg.region_patch_size
                sr_f = score_region.float()
                sr_min = sr_f.min(dim=-1, keepdim=True).values
                sr_max = sr_f.max(dim=-1, keepdim=True).values
                sr_norm = torch.where(
                    sr_max > sr_min,
                    (sr_f - sr_min) / (sr_max - sr_min + 1e-8),
                    torch.zeros_like(sr_f),
                )
                heatmap_grids.append(sr_norm.view(score_token.shape[0], region_side, region_side))

        state.last_score_token = [score.detach() for score in score_tokens]
        state.last_score_region = [score.detach() for score in score_regions]
        state.last_important_region = [mask.detach() for mask in important_regions]
        state.last_overlay_labels = [label.detach() for label in overlay_labels]
        state.last_overlay_grid = [grid.detach() for grid in overlay_grids]
        state.last_keep_grid = [grid.detach() for grid in keep_grids]
        state.last_heatmap_grid = [grid.detach() for grid in heatmap_grids] if heatmap_grids else None
        if cfg.ace_debug_heatmap:
            state.last_heatmap_mask_grid = None
            state.last_heatmap_mask_mode = None
        else:
            state.last_heatmap_mask_grid = [grid.detach() for grid in keep_grids]
            state.last_heatmap_mask_mode = "pruned"

    def _compute_token_selection_masks(
        self,
        *,
        score_tokens: list[torch.Tensor],
        metas: list,
        eval_frame: bool,
    ) -> list[torch.Tensor]:
        cfg = self.config
        state = self._token_selection_state
        device = score_tokens[0].device
        batch_size = score_tokens[0].shape[0]

        valid_masks = []
        for meta in metas:
            num_regions = (meta.patches_per_side // cfg.region_patch_size) ** 2
            valid_masks.append(torch.ones(batch_size, num_regions, dtype=torch.bool, device=device))

        if (
            state.global_active_region_masks is None
            or len(state.global_active_region_masks) != len(valid_masks)
            or any(
                existing.shape != current.shape
                for existing, current in zip(state.global_active_region_masks or [], valid_masks, strict=True)
            )
        ):
            state.global_active_region_masks = [torch.ones_like(mask) for mask in valid_masks]

        restore_now = (
            eval_frame
            and cfg.ace_reset_discard_pool_on_gripper_close
            and state.pending_global_pool_restore
        )
        if restore_now:
            state.global_active_region_masks = [torch.ones_like(mask) for mask in valid_masks]
            state.pending_global_pool_restore = False

        eff_min, eff_max = self._compute_effective_keep_token_bounds()
        region_area = cfg.region_patch_size * cfg.region_patch_size
        min_regions = math.ceil(eff_min / region_area) if eff_min > 0 else 0
        max_regions = math.floor(eff_max / region_area) if eff_max > 0 else 0
        if max_regions <= 0:
            max_regions = (metas[0].patches_per_side // cfg.region_patch_size) ** 2
        min_regions_guard = math.ceil(cfg.ace_min_kept_tokens / region_area) if cfg.ace_min_kept_tokens > 0 else 0

        keep_token_masks = []
        score_regions_to_store = []
        important_regions = []
        overlay_labels = []
        overlay_grids = []
        keep_grids = []
        heatmap_grids = []

        for idx, (score_token, meta) in enumerate(zip(score_tokens, metas, strict=True)):
            score_region = compute_region_scores(score_token, meta.patches_per_side, cfg.region_patch_size)
            if eval_frame and cfg.ace_region_ema > 0 and state.last_score_region is not None and len(state.last_score_region) > idx:
                score_region = (
                    cfg.ace_region_ema * state.last_score_region[idx]
                    + (1.0 - cfg.ace_region_ema) * score_region
                )

            if (
                eval_frame
                and not restore_now
                and cfg.ace_discard_prev_kept_ratio > 0.0
                and state.last_score_region is not None
                and state.last_keep_grid is not None
                and len(state.last_score_region) > idx
                and len(state.last_keep_grid) > idx
            ):
                prev_scores = state.last_score_region[idx]
                prev_kept_tokens = state.last_keep_grid[idx].reshape(batch_size, -1).float()
                prev_kept_regions = compute_region_scores(
                    prev_kept_tokens,
                    meta.patches_per_side,
                    cfg.region_patch_size,
                ) > 0.5
                current_active = state.global_active_region_masks[idx].sum(dim=-1)
                max_discard = torch.clamp_min(current_active - min_regions_guard, 0)
                discard_mask = discard_top_scoring_regions(
                    prev_scores,
                    prev_kept_regions,
                    cfg.ace_discard_prev_kept_ratio,
                    max_discard=max_discard,
                    mode=cfg.ace_discard_mode,
                )
                state.global_active_region_masks[idx] &= ~discard_mask

            valid_mask = valid_masks[idx] & state.global_active_region_masks[idx]
            effective_score_region = torch.where(
                valid_mask,
                score_region,
                torch.full_like(score_region, -float("inf")),
            )

            if cfg.ace_debug_heatmap:
                important_region = torch.ones_like(score_region, dtype=torch.bool)
                keep_region = torch.ones_like(score_region, dtype=torch.bool)
                clipped_region = torch.zeros_like(score_region, dtype=torch.bool)
            else:
                if eval_frame:
                    important_region = valid_mask.clone()
                    if cfg.ace_keep_prev and state.last_important_region is not None and len(state.last_important_region) > idx:
                        important_region = important_region | (state.last_important_region[idx] & valid_mask)
                else:
                    if state.last_important_region is not None and len(state.last_important_region) > idx:
                        important_region = state.last_important_region[idx] & valid_mask
                    else:
                        important_region = valid_mask.clone()
                keep_pre = important_region & valid_mask
                keep_region, clipped_region = apply_min_max_constraints(
                    keep_pre,
                    effective_score_region,
                    min_regions=min_regions,
                    max_regions=max_regions,
                )

            keep_token = expand_region_mask(keep_region, meta.patches_per_side, cfg.region_patch_size)
            important_token = expand_region_mask(important_region, meta.patches_per_side, cfg.region_patch_size)
            clipped_token = expand_region_mask(clipped_region, meta.patches_per_side, cfg.region_patch_size)
            overlay_label = build_overlay_labels(keep_token, important_token, clipped_token)

            keep_token_masks.append(keep_token)
            score_regions_to_store.append(score_region)
            important_regions.append(important_region)
            overlay_labels.append(overlay_label)
            overlay_grids.append(overlay_label.view(batch_size, meta.patches_per_side, meta.patches_per_side))
            keep_grids.append(keep_token.view(batch_size, meta.patches_per_side, meta.patches_per_side))

            if cfg.ace_debug_heatmap or cfg.overlay_mode in {"heatmap", "heatmap_plain"}:
                region_side = meta.patches_per_side // cfg.region_patch_size
                sr_f = score_region.float()
                sr_min = sr_f.min(dim=-1, keepdim=True).values
                sr_max = sr_f.max(dim=-1, keepdim=True).values
                sr_norm = torch.where(
                    sr_max > sr_min,
                    (sr_f - sr_min) / (sr_max - sr_min + 1e-8),
                    torch.zeros_like(sr_f),
                )
                heatmap_grids.append(sr_norm.view(batch_size, region_side, region_side))

        state.last_score_token = [score.detach() for score in score_tokens]
        state.last_score_region = [score.detach() for score in score_regions_to_store]
        state.last_important_region = [mask.detach() for mask in important_regions]
        state.last_overlay_labels = [label.detach() for label in overlay_labels]
        state.last_overlay_grid = [grid.detach() for grid in overlay_grids]
        state.last_keep_grid = [grid.detach() for grid in keep_grids]
        state.last_heatmap_grid = [grid.detach() for grid in heatmap_grids] if heatmap_grids else None
        if cfg.ace_debug_heatmap:
            state.last_heatmap_mask_grid = None
            state.last_heatmap_mask_mode = None
        else:
            state.last_heatmap_mask_grid = [grid.detach() for grid in keep_grids]
            state.last_heatmap_mask_mode = "pruned"

        return keep_token_masks

    def _update_token_selection_action_stats(self, actions: torch.Tensor) -> None:
        cfg = self.config
        state = self._token_selection_state

        if cfg.ace_dynamic_prune_mode in ("l1_threshold", "ema", "accel"):
            l1_value = actions.detach().float().abs().sum(dim=-1).mean().item()
            state.last_actions_l1 = l1_value
            if cfg.ace_dynamic_prune_mode in ("ema", "accel"):
                if state.ema_l1 is None:
                    state.ema_l1 = l1_value
                else:
                    state.ema_l1 = cfg.ace_l1_ema_alpha * state.ema_l1 + (1.0 - cfg.ace_l1_ema_alpha) * l1_value
                state.ema_l1_mean, state.ema_l1_var = update_ema_mean_and_var(
                    l1_value,
                    state.ema_l1_mean,
                    state.ema_l1_var,
                    cfg.ace_l1_ema_alpha,
                )

            if cfg.ace_dynamic_prune_mode == "accel":
                act = actions.detach().float()
                if act.dim() == 3 and act.shape[1] > 1:
                    xyz_dims = min(3, act.shape[-1])
                    xyz = act[:, :, :xyz_dims]
                    xyz_dv = (xyz[:, 1:, :] - xyz[:, :-1, :]).abs()
                    accel_xyz = xyz_dv.sum().item() / act.shape[0]
                    rot_start = min(3, act.shape[-1])
                    rot_end = min(6, act.shape[-1])
                    if rot_end > rot_start:
                        rot = act[:, :, rot_start:rot_end]
                        rot_dv = (rot[:, 1:, :] - rot[:, :-1, :]).abs()
                        accel_rot = rot_dv.sum().item() / act.shape[0]
                    else:
                        accel_rot = 0.0
                else:
                    accel_xyz = 0.0
                    accel_rot = 0.0

                state.last_accel_xyz = accel_xyz
                state.last_accel_rot = accel_rot
                state.last_accel = 0.5 * (accel_xyz + accel_rot)
                prev_ema_xyz = state.ema_accel_xyz
                prev_ema_rot = state.ema_accel_rot
                if state.ema_accel_xyz is None:
                    state.ema_accel_xyz = accel_xyz
                else:
                    state.ema_accel_xyz = (
                        cfg.ace_l1_ema_alpha * state.ema_accel_xyz
                        + (1.0 - cfg.ace_l1_ema_alpha) * accel_xyz
                    )
                if state.ema_accel_rot is None:
                    state.ema_accel_rot = accel_rot
                else:
                    state.ema_accel_rot = (
                        cfg.ace_l1_ema_alpha * state.ema_accel_rot
                        + (1.0 - cfg.ace_l1_ema_alpha) * accel_rot
                    )
                state.ema_accel = 0.5 * (state.ema_accel_xyz + state.ema_accel_rot)
                _, state.ema_accel_xyz_var = update_ema_mean_and_var(
                    accel_xyz,
                    prev_ema_xyz,
                    state.ema_accel_xyz_var,
                    cfg.ace_l1_ema_alpha,
                )
                _, state.ema_accel_rot_var = update_ema_mean_and_var(
                    accel_rot,
                    prev_ema_rot,
                    state.ema_accel_rot_var,
                    cfg.ace_l1_ema_alpha,
                )

        if cfg.ace_reset_discard_pool_on_gripper_close and actions.numel() > 0:
            if (actions.detach().float()[..., -1] > cfg.ace_gripper_close_threshold).any().item():
                state.pending_global_pool_restore = True

    def _prepare_input_for_action_prediction(self, input_ids, attention_mask):
        """Prepares input for action prediction by adding necessary tokens"""
        # Add (ACTION_DIM * NUM_ACTIONS_CHUNK) placeholder tokens to input_ids to simulate action tokens
        placeholder_action_token_ids = (
            torch.ones((input_ids.shape[0], ACTION_DIM * NUM_ACTIONS_CHUNK)).to(input_ids.device).to(input_ids.dtype)
        )
        input_ids = torch.cat([input_ids, placeholder_action_token_ids], dim=-1)

        # Add stop token to sequence (needed in non-causal bi-directional self-attention, as it appears at train time)
        stop_token_id = torch.ones((input_ids.shape[0], 1)).to(input_ids.device).to(input_ids.dtype) * STOP_INDEX
        input_ids = torch.cat([input_ids, stop_token_id], dim=-1)

        # Extend the attention mask to fit the new shape of input
        # Note: Only batch size == 1 supported right now
        mask_extension = (
            torch.ones((attention_mask.shape[0], input_ids.shape[-1] - attention_mask.shape[-1]))
            .to(attention_mask.device)
            .to(attention_mask.dtype)
        )
        attention_mask = torch.cat([attention_mask, mask_extension], dim=-1)

        return input_ids, attention_mask

    def _prepare_labels_for_action_prediction(self, labels, input_ids):
        """Creates labels tensor for action prediction if not provided"""
        # Extend labels tensor with fake action labels
        ARBITRARY_ACTION_TOKEN_IDX = ACTION_TOKEN_BEGIN_IDX + 1
        labels_extension = (
            torch.ones((labels.shape[0], input_ids.shape[-1] - labels.shape[-1])).to(labels.device).to(labels.dtype)
            * ARBITRARY_ACTION_TOKEN_IDX
        )
        labels = torch.cat([labels, labels_extension], dim=-1)

        # Replace last label token with stop token
        labels[:, -1] = STOP_INDEX

        return labels

    def _unnormalize_actions(self, normalized_actions, unnorm_key=None):
        """Unnormalize actions using dataset statistics"""
        action_norm_stats = self.get_action_stats(unnorm_key)

        if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
            mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
            action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])
        elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
            mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
            action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        else:
            raise ValueError("Unsupported action/proprio normalization type detected!")

        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low + 1e-8) + action_low,
            normalized_actions,
        )

        return actions

    def _run_diffusion_prediction(
        self,
        input_embeddings,
        all_actions_mask,
        noise,
        action_head,
        projected_patch_embeddings,
        labels,
        attention_mask,
        NUM_PATCHES,
        NUM_PROMPT_TOKENS,
        noisy_action_projector,
    ):
        """Run diffusion-based action prediction"""
        # Clone embedding for reuse in each timestep
        orig_projected_patch_embeddings = projected_patch_embeddings.clone()
        curr_noisy_actions = noise

        # Reverse diffusion: Iteratively denoise to generate action prediction
        for t in action_head.noise_scheduler.timesteps:
            # Get diffusion model's noise prediction (conditioned on VLA latent embedding, current noisy action
            # embedding, and diffusion timestep embedding)
            timesteps = torch.Tensor([t]).to(labels.device)
            diffusion_timestep_embeddings = (
                action_head.time_encoder(timesteps).to(curr_noisy_actions.dtype).to(curr_noisy_actions.device)
            )  # (B, llm_dim)
            diffusion_timestep_embeddings = diffusion_timestep_embeddings.unsqueeze(1)  # (B, 1, llm_dim)

            # [Diffusion] Replace the embeddings of the action tokens with noisy actions
            # (Later on, the positional embeddings will be added to them)

            # For simplicity, append diffusion timestep embedding to the end of projected vision tokens
            projected_patch_embeddings = torch.cat(
                (orig_projected_patch_embeddings, diffusion_timestep_embeddings), dim=1
            )

            # Reshape and project noisy actions into language embedding space
            B = curr_noisy_actions.shape[0]
            orig_curr_noisy_actions_shape = curr_noisy_actions.shape
            curr_noisy_actions = curr_noisy_actions.reshape(B, -1).unsqueeze(-1)
            noisy_action_features = noisy_action_projector(curr_noisy_actions)
            curr_noisy_actions = curr_noisy_actions.reshape(orig_curr_noisy_actions_shape)

            # Replace action token embeddings with noisy action embeddings
            input_embeddings = self._replace_input_embeddings(
                input_embeddings.clone(), all_actions_mask, noisy_action_features
            )

            # Build multimodal embeddings and attention mask
            multimodal_embeddings, multimodal_attention_mask = self._build_multimodal_attention(
                input_embeddings, projected_patch_embeddings, attention_mask
            )

            # Forward pass through language model
            language_model_output = self.language_model(
                input_ids=None,
                attention_mask=multimodal_attention_mask,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=multimodal_embeddings,
                labels=None,
                use_cache=None,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            # Extract hidden states for action portion of response
            last_hidden_states = language_model_output.hidden_states[-1]  # (B, seq_len, D)
            actions_hidden_states = last_hidden_states[
                :,
                NUM_PATCHES + NUM_PROMPT_TOKENS : NUM_PATCHES + NUM_PROMPT_TOKENS + ACTION_DIM * NUM_ACTIONS_CHUNK,
                :,
            ]  # (B, act_chunk_len, D)

            # Predict noise and update noisy actions: x_t -> x_{t-1}
            noise_pred = action_head.predict_noise(actions_hidden_states)
            curr_noisy_actions = action_head.noise_scheduler.step(noise_pred, t, curr_noisy_actions).prev_sample

        curr_noisy_actions = curr_noisy_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)

        # Return final actions
        return curr_noisy_actions.float().cpu().detach().numpy(), actions_hidden_states

    def _regression_or_discrete_prediction(
        self,
        input_embeddings,
        all_actions_mask,
        projected_patch_embeddings,
        projected_patch_attention_mask,
        attention_mask,
        labels,
        NUM_PATCHES,
        NUM_PROMPT_TOKENS,
        action_head=None,
        past_key_values=None,
        output_attentions: bool = False,
    ):
        """Run L1 regression-based continuous action prediction or discrete action tokens prediction."""
        # Zero out action token embeddings
        all_actions_mask = all_actions_mask.unsqueeze(-1)  # (B, seq_len, 1)
        input_embeddings = input_embeddings * ~all_actions_mask

        # Build multimodal embeddings and attention mask
        with self._cuda_profile_section(
            "predict_action.build_multimodal",
            "stage_build_multimodal",
        ):
            multimodal_embeddings, multimodal_attention_mask = self._build_multimodal_attention(
                input_embeddings,
                projected_patch_embeddings,
                attention_mask,
                projected_patch_attention_mask=projected_patch_attention_mask,
            )

        # When ace_backprop_mode=last_layer, only the last transformer layer's
        # attention needs gradients for ACE scoring.  We temporarily replace
        # the first N-1 LLM layers with wrappers that run under
        # torch.no_grad(), so autograd never builds a computation graph for
        # them.  Only the last layer runs under torch.enable_grad(), keeping
        # its graph for the backward pass in _compute_ace_scores.  This is
        # significantly cheaper than the hook approach which still builds
        # the full graph and only frees saved tensors afterward.
        #
        # When _ace_wrapped_layers is pre-built (e.g. for torch.compile),
        # we swap it in instead of creating wrappers dynamically, so the
        # compiled graph stays stable and avoids recompilation.
        ace_backprop_mode = getattr(self.config, "ace_backprop_mode", "last_layer")
        _restore_layers = None
        if ace_backprop_mode == "last_layer" and output_attentions:
            try:
                _lm_layers = self.language_model.model.layers
            except AttributeError:
                _lm_layers = None
            if _lm_layers is not None and len(_lm_layers) > 1:
                # Check for pre-built wrapped layers (set by openvla_utils.get_vla).
                # When available, swap them in permanently — they stay across all
                # calls so torch.compile never sees a module-structure change.
                _pre_wrapped = getattr(self.language_model.model, "_ace_wrapped_layers", None)
                if _pre_wrapped is not None:
                    if _lm_layers is not _pre_wrapped:
                        self.language_model.model.layers = _pre_wrapped
                    # No restore: wrapped layers are the permanent home for
                    # all layers under torch.compile.
                else:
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

                    _orig_layers = list(_lm_layers)
                    _wrapped = torch.nn.ModuleList(
                        [_NoGradLayer(l) for l in _orig_layers[:-1]]
                        + [_GradLayer(_orig_layers[-1])]
                    )
                    self.language_model.model.layers = _wrapped
                    _restore_layers = _orig_layers

        # Forward pass through language model
        with self._cuda_profile_section(
            "predict_action.llm_forward",
            "stage_llm_forward",
        ):
            try:
                language_model_output = self.language_model(
                    input_ids=None,
                    attention_mask=multimodal_attention_mask,
                    position_ids=None,
                    past_key_values=past_key_values,
                    inputs_embeds=multimodal_embeddings,
                    labels=None,
                    use_cache=True if past_key_values is not None else None,
                    output_attentions=output_attentions,
                    output_hidden_states=True,
                    return_dict=True,
                )
            finally:
                if _restore_layers is not None:
                    self.language_model.model.layers = torch.nn.ModuleList(_restore_layers)

        # Extract hidden states for action tokens
        last_hidden_states = language_model_output.hidden_states[-1]  # (B, seq_len, D)
        action_start = last_hidden_states.shape[1] - ACTION_DIM * NUM_ACTIONS_CHUNK - 1
        action_end = last_hidden_states.shape[1] - 1
        actions_hidden_states = last_hidden_states[
            :,
            action_start:action_end,
            :,
        ]  # (B, act_chunk_len, D)

        # Handle different prediction methods
        # When ACE is enabled the outer context is torch.no_grad(); we need
        # torch.enable_grad() for the action head so that _compute_ace_scores
        # can backpropagate through it.
        _action_head_ctx = (
            torch.enable_grad()
            if getattr(self.config, "ace_enabled", False)
            and getattr(self.config, "ace_score_method", "ace") == "ace"
            else nullcontext()
        )
        if action_head is not None:
            # L1 regression prediction
            with self._cuda_profile_section(
                "predict_action.action_head",
                "stage_action_head",
            ):
                with _action_head_ctx:
                    normalized_actions_tensor = action_head.predict_action(actions_hidden_states)
                    normalized_actions_tensor = normalized_actions_tensor.reshape(
                        actions_hidden_states.shape[0], NUM_ACTIONS_CHUNK, ACTION_DIM
                    )
                normalized_actions = normalized_actions_tensor[0].float().cpu().detach().numpy()
        else:
            # Discrete token-based prediction
            with self._cuda_profile_section(
                "predict_action.discrete_decode",
                "stage_discrete_decode",
            ):
                predicted_action_token_ids = (
                    language_model_output.logits[
                        :,
                        action_start:action_end,
                    ]
                    .argmax(dim=2)
                    .cpu()
                    .numpy()
                )
                discretized_actions = self.vocab_size - predicted_action_token_ids
                discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)
                normalized_actions = self.bin_centers[discretized_actions]
                normalized_actions = normalized_actions.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM)
                normalized_actions_tensor = torch.as_tensor(
                    normalized_actions,
                    dtype=actions_hidden_states.dtype,
                    device=actions_hidden_states.device,
                ).unsqueeze(0)

        last_caches = None
        if past_key_values is not None or output_attentions:
            with self._cuda_profile_section(
                "predict_action.cache_pack",
                "stage_cache_pack",
            ):
                pkv = language_model_output.past_key_values
                # In ACE mode the KV cache is never reused across frames, so
                # detach it to avoid keeping the computation graph alive.
                # VLA-Cache mode reuses the cache, so keep it as-is.
                use_ace_cache = bool(getattr(self.config, "ace_enabled", False))
                if use_ace_cache and pkv is not None and hasattr(pkv, "key_cache"):
                    pkv.key_cache = [k.detach() if torch.is_tensor(k) else k for k in pkv.key_cache]
                    pkv.value_cache = [v.detach() if torch.is_tensor(v) else v for v in pkv.value_cache]
                last_caches = {
                    "past_key_values": pkv,
                    "attentions": tuple(att.detach() if torch.is_tensor(att) else att for att in language_model_output.attentions)
                    if language_model_output.attentions is not None
                    else None,
                }

        return normalized_actions, actions_hidden_states, language_model_output, normalized_actions_tensor, last_caches

    def predict_action(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        unnorm_key: Optional[str] = None,
        proprio=None,
        proprio_projector=None,
        action_head=None,
        noisy_action_projector=None,
        use_film: bool = False,
        past_key_values=None,
        output_attentions: bool = False,
        **kwargs: str,
    ) -> np.ndarray:
        """Predict actions from input sequence, with options for different prediction methods.

        Args:
            input_ids: Input token ids
            unnorm_key: Key for unnormalization statistics
            proprio: Proprioceptive features
            proprio_projector: Projector for proprioceptive features
            action_head: Optional head for L1 regression or diffusion-based prediction
            noisy_action_projector: Projector for noisy actions in diffusion-based prediction
            use_film: Whether to use FiLM conditioning
            **kwargs: Additional arguments including pixel_values and attention_mask

        Returns:
            Tuple of (unnormalized_actions, action_hidden_states)
        """
        # If the special empty token ('') does not already appear after the colon (':') token in the prompt
        # (after "OUT:" or "ASSISTANT:"), insert it to match the inputs seen at training time
        if not torch.all(input_ids[:, -1] == 29871):
            input_ids = torch.cat(
                (input_ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(input_ids.device)), dim=1
            )

        pixel_values = kwargs["pixel_values"]
        attention_mask = kwargs["attention_mask"]

        # Create fake labels tensor (needed for action mask)
        labels = input_ids.clone()
        labels[:] = IGNORE_INDEX

        # Get number of tokens in prompt (excluding the start token)
        NUM_PROMPT_TOKENS = input_ids.shape[-1] - 1  # Subtract action tokens and stop token

        # Prepare inputs by adding necessary tokens
        input_ids, attention_mask = self._prepare_input_for_action_prediction(input_ids, attention_mask)

        # Update labels tensor for action mask computation later
        labels = self._prepare_labels_for_action_prediction(labels, input_ids)

        # Get input embeddings and action masks
        input_embeddings = self.get_input_embeddings()(input_ids)
        all_actions_mask = self._process_action_masks(labels)

        # Extract language embeddings
        language_embeddings = input_embeddings[~all_actions_mask].reshape(
            input_embeddings.shape[0], -1, input_embeddings.shape[2]
        )

        # Use diffusion if provided, otherwise use regression or discrete prediction
        use_diffusion = noisy_action_projector is not None and hasattr(action_head, "noise_scheduler")
        use_ace = (
            bool(getattr(self.config, "ace_enabled", False))
            and getattr(self.config, "ace_score_method", "ace") == "ace"
        )

        # Token-selection frame cadence and conditional fast path for true pruned vision forward.
        token_state = self._token_selection_state
        eval_interval = self.config.ace_eval_interval if self.config.ace_eval_interval > 0 else 1
        eval_frame = bool(self.config.ace_debug_heatmap) or (token_state.frame_idx % eval_interval == 0)

        num_images = max(1, self.vision_backbone.get_num_images_in_input())
        patches_per_image = self.vision_backbone.get_num_patches()
        NUM_VISUAL_PATCHES = patches_per_image * num_images

        need_pruned_vision_backbone_forward = (
            use_ace
            and bool(getattr(self.config, "ace_prune_enabled", False))
            and bool(getattr(self.config, "ace_prune_upper_vision_model", False))
            and not bool(getattr(self.config, "ace_debug_heatmap", False))
            and not eval_frame
            and token_state.last_score_token is not None
        )

        # Validate cached score shape before skipping full vision forward.
        if need_pruned_vision_backbone_forward:
            cached_scores = token_state.last_score_token
            assert cached_scores is not None
            if len(cached_scores) != num_images:
                need_pruned_vision_backbone_forward = False
            else:
                batch_size = int(input_embeddings.shape[0])
                for score in cached_scores:
                    if score.shape[0] != batch_size or score.shape[1] != patches_per_image:
                        need_pruned_vision_backbone_forward = False
                        break

        self.vision_backbone.set_runtime_profile_options(
            nvtx_enabled=bool(getattr(self, "_cuda_profile_nvtx_enabled", False)),
            parallel_fused_vision_backbone=bool(getattr(self.config, "parallel_fused_vision_backbone", True)),
        )

        visual_patch_features = None
        visual_patch_embeddings = None
        image_embs: list[torch.Tensor] = []
        metas = [infer_patch_grid(patches_per_image) for _ in range(num_images)]
        raw_image_embs: list[torch.Tensor] = []
        raw_metas = metas
        token_norms: list[torch.Tensor] = []

        if not need_pruned_vision_backbone_forward:
            # When ace_backprop_mode=last_layer, ACE scoring only needs
            # gradients from the last LLM layer's attention.  The ViT
            # (vision backbone + projector) does not need to be
            # differentiable, so run it under torch.no_grad() to avoid
            # saving intermediate activations for autograd.
            _vit_ctx = (
                torch.no_grad()
                if getattr(self.config, "ace_backprop_mode", "last_layer") == "last_layer"
                and use_ace
                else nullcontext()
            )
            with _vit_ctx:
                with self._cuda_profile_section(
                    "predict_action.vision_backbone",
                    "stage_vision_backbone",
                ):
                    visual_patch_features = self._process_vision_features(
                        pixel_values,
                        language_embeddings,
                        use_film,
                        project_to_llm=False,
                    )

                with self._cuda_profile_section(
                    "predict_action.vision_projector",
                    "stage_vision_projector",
                ):
                    visual_patch_embeddings = self.projector(visual_patch_features)

            image_embs, metas = self._split_visual_patch_embeddings(visual_patch_embeddings)
            raw_image_embs, raw_metas = self._split_visual_patch_embeddings(visual_patch_features)

            if token_state.last_score_token is not None:
                if len(token_state.last_score_token) != len(image_embs):
                    token_state.reset()
                else:
                    for idx, score in enumerate(token_state.last_score_token):
                        if score.shape[0] != image_embs[idx].shape[0] or score.shape[1] != image_embs[idx].shape[1]:
                            token_state.reset()
                            break

            token_norms = [torch.linalg.vector_norm(emb.float(), dim=-1) for emb in image_embs]

        # Build proprio token separately so visual tokens can be pruned independently.
        use_proprio = proprio_projector is not None and proprio is not None
        proprio_features = None
        if use_proprio:
            proprio_device = visual_patch_embeddings.device if visual_patch_embeddings is not None else input_embeddings.device
            proprio_dtype = visual_patch_embeddings.dtype if visual_patch_embeddings is not None else input_embeddings.dtype
            proprio = torch.Tensor(proprio).to(proprio_device, dtype=proprio_dtype)
            proprio = proprio.reshape(input_embeddings.shape[0], -1)
            proprio_features = proprio_projector(proprio).unsqueeze(dim=1)

        img_masks = [
            torch.ones(input_embeddings.shape[0], dtype=torch.bool, device=input_embeddings.device)
            for _ in range(len(metas))
        ]
        last_caches = None

        if use_diffusion:
            if use_ace:
                raise NotImplementedError(
                    "ACE is currently implemented only for the non-diffusion OpenVLA action path."
                )
            projected_patch_embeddings, _ = self._combine_visual_embeddings(
                image_embs,
                image_pad_masks=None,
                proprio_features=proprio_features,
                attention_mask=attention_mask,
            )
            num_patch_tokens_current = projected_patch_embeddings.shape[1]
            # Sample random noise with shape equal to output action, used as the starting state for reverse diffusion
            noise = torch.randn(
                size=(1, NUM_ACTIONS_CHUNK, ACTION_DIM), device=input_embeddings.device, dtype=input_embeddings.dtype
            )

            # Run diffusion-based prediction
            normalized_actions, actions_hidden_states = self._run_diffusion_prediction(
                input_embeddings,
                all_actions_mask,
                noise,
                action_head,
                projected_patch_embeddings,
                labels,
                attention_mask,
                num_patch_tokens_current + 1 if use_diffusion else num_patch_tokens_current,
                NUM_PROMPT_TOKENS,
                noisy_action_projector,
            )
        else:
            normalized_actions = None
            actions_hidden_states = None
            normalized_actions_tensor = None
            score_tokens = None

            if use_ace and eval_frame:
                if action_head is None:
                    raise NotImplementedError(
                        "ACE for the discrete OpenVLA head is not implemented. "
                        "Use the L1 regression head for OpenVLA-OFT."
                    )
                full_patch_embeddings, full_patch_attention_mask = self._combine_visual_embeddings(
                    image_embs,
                    image_pad_masks=None,
                    proprio_features=proprio_features,
                    attention_mask=attention_mask,
                )
                num_patch_tokens_current = full_patch_embeddings.shape[1]
                (
                    normalized_actions,
                    actions_hidden_states,
                    language_model_output,
                    normalized_actions_tensor,
                    last_caches,
                ) = self._regression_or_discrete_prediction(
                    input_embeddings,
                    all_actions_mask,
                    full_patch_embeddings,
                    full_patch_attention_mask,
                    attention_mask,
                    labels,
                    num_patch_tokens_current,
                    NUM_PROMPT_TOKENS,
                    action_head,
                    past_key_values=past_key_values,
                    output_attentions=True,
                )
                with self._cuda_profile_section(
                    "predict_action.ace_token_scoring",
                    "stage_ace_token_scoring",
                ):
                    score_tokens = self._compute_ace_scores(
                        language_model_output=language_model_output,
                        normalized_actions_tensor=normalized_actions_tensor,
                        num_prompt_tokens=NUM_PROMPT_TOKENS,
                        num_patch_tokens_total=num_patch_tokens_current,
                        num_visual_tokens=NUM_VISUAL_PATCHES,
                    )
                # Free the computation graph held by language_model_output and
                # normalized_actions_tensor. After _compute_ace_scores the graph
                # is no longer needed; keeping it alive wastes GPU memory.
                language_model_output = None
                normalized_actions_tensor = normalized_actions_tensor.detach()
            elif use_ace:
                score_tokens = token_state.last_score_token

            if use_ace and score_tokens is None:
                score_tokens = token_norms

            if use_ace:
                with self._cuda_profile_section(
                    "predict_action.ace_token_mask_selection",
                    "stage_ace_token_mask_selection",
                ):
                    keep_token_masks = self._compute_token_selection_masks(
                        score_tokens=score_tokens,
                        metas=metas,
                        eval_frame=eval_frame,
                    )
            else:
                keep_token_masks = [torch.ones_like(score, dtype=torch.bool) for score in token_norms]

            need_pruned_forward = (
                use_ace
                and self.config.ace_prune_enabled
                and not self.config.ace_debug_heatmap
                and not eval_frame
            )

            if normalized_actions is None or need_pruned_forward:
                image_embs_for_forward = image_embs
                image_pad_masks = None
                if need_pruned_forward:
                    prune_upstream_vision = bool(getattr(self.config, "ace_prune_upper_vision_model", False))
                    if prune_upstream_vision:
                        with self._cuda_profile_section(
                            "predict_action.ace_prune_upper_vision",
                            "stage_ace_prune_upper_vision",
                        ):
                            if need_pruned_vision_backbone_forward:
                                pruned_raw_image_embs, pruned_raw_pad_masks = self.vision_backbone.forward_pruned(
                                    pixel_values,
                                    keep_token_masks,
                                    img_masks,
                                )
                            else:
                                pruned_raw_image_embs, pruned_raw_pad_masks = prune_image_embeddings(
                                    raw_image_embs,
                                    keep_token_masks,
                                    img_masks,
                                    raw_metas,
                                )

                        with self._cuda_profile_section(
                            "predict_action.vision_projector_pruned",
                            "stage_vision_projector_pruned",
                        ):
                            image_embs_for_forward = [self.projector(emb) for emb in pruned_raw_image_embs]
                        image_pad_masks = pruned_raw_pad_masks
                    else:
                        with self._cuda_profile_section(
                            "predict_action.ace_prune_embeddings",
                            "stage_ace_prune_embeddings",
                        ):
                            image_embs_for_forward, image_pad_masks = prune_image_embeddings(
                                image_embs,
                                keep_token_masks,
                                img_masks,
                                metas,
                            )

                with self._cuda_profile_section(
                    "predict_action.combine_visual_embeddings",
                    "stage_combine_visual_embeddings",
                ):
                    projected_patch_embeddings, projected_patch_attention_mask = self._combine_visual_embeddings(
                        image_embs_for_forward,
                        image_pad_masks=image_pad_masks,
                        proprio_features=proprio_features,
                        attention_mask=attention_mask,
                    )
                num_patch_tokens_current = projected_patch_embeddings.shape[1]
                (
                    normalized_actions,
                    actions_hidden_states,
                    _,
                    normalized_actions_tensor,
                    last_caches,
                ) = self._regression_or_discrete_prediction(
                    input_embeddings,
                    all_actions_mask,
                    projected_patch_embeddings,
                    projected_patch_attention_mask,
                    attention_mask,
                    labels,
                    num_patch_tokens_current,
                    NUM_PROMPT_TOKENS,
                    action_head,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                )

            if use_ace and normalized_actions_tensor is not None:
                self._update_token_selection_action_stats(normalized_actions_tensor)
                token_state.frame_idx += 1

        # Unnormalize predicted actions
        actions = self._unnormalize_actions(normalized_actions, unnorm_key)

        if last_caches is not None:
            last_caches["metadata"] = {
                "num_prompt_tokens": int(NUM_PROMPT_TOKENS),
                "num_visual_tokens": int(NUM_VISUAL_PATCHES),
                "num_patch_tokens_total": int(
                    NUM_VISUAL_PATCHES + (proprio_features.shape[1] if proprio_features is not None else 0)
                ),
                "num_images": int(len(image_embs)),
                "patches_per_image": int(image_embs[0].shape[1]) if image_embs else 0,
            }

        return actions, actions_hidden_states, last_caches

    @staticmethod
    def _check_unnorm_key(norm_stats: Dict[str, Dict[str, Any]], unnorm_key: Optional[str]) -> str:
        """Validate and resolve the unnormalization key for action statistics"""
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key

    def get_action_dim(self, unnorm_key: Optional[str] = None) -> int:
        """Get the dimensionality of the policy's action space."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return len(self.norm_stats[unnorm_key]["action"]["min"])

    def get_action_stats(self, unnorm_key: Optional[str] = None) -> Dict[str, Any]:
        """Get all the logged statistics for the given dataset."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return self.norm_stats[unnorm_key]["action"]
