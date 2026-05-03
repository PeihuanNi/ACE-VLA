"""Utilities for OpenVLA-OFT VLA-Cache token reuse."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from prismatic.util.interpretability_utils import PatchGridMeta, infer_patch_grid


def _as_rgb_numpy(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        image_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        image_np = np.asarray(image, dtype=np.uint8)
        if image_np.ndim != 3 or image_np.shape[-1] != 3:
            raise ValueError("Expected an RGB image with shape [H, W, 3].")
    return image_np


def patchify_image(image: Image.Image | np.ndarray, patch_size: int) -> np.ndarray:
    image_np = _as_rgb_numpy(image)
    height, width, channels = image_np.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError("Image size must be divisible by patch_size.")

    grid_h = height // patch_size
    grid_w = width // patch_size
    patches = image_np.reshape(grid_h, patch_size, grid_w, patch_size, channels)
    patches = patches.transpose(0, 2, 1, 3, 4).reshape(grid_h * grid_w, patch_size, patch_size, channels)
    return patches


def calculate_patch_similarity(patches_a: np.ndarray, patches_b: np.ndarray) -> np.ndarray:
    if patches_a.shape != patches_b.shape:
        raise ValueError("Patch tensors must have identical shape.")

    flat_a = patches_a.reshape(patches_a.shape[0], -1).astype(np.float32)
    flat_b = patches_b.reshape(patches_b.shape[0], -1).astype(np.float32)
    dot = np.sum(flat_a * flat_b, axis=1)
    norm_a = np.linalg.norm(flat_a, axis=1)
    norm_b = np.linalg.norm(flat_b, axis=1)
    return dot / (norm_a * norm_b + 1e-8)


def find_static_patches(
    current_image: Image.Image | np.ndarray,
    previous_image: Image.Image | np.ndarray,
    *,
    patch_size: int,
    top_k: int,
    similarity_threshold: float,
) -> list[int]:
    current_patches = patchify_image(current_image, patch_size)
    previous_patches = patchify_image(previous_image, patch_size)
    similarity = calculate_patch_similarity(current_patches, previous_patches)

    candidate_indices = np.nonzero(similarity >= similarity_threshold)[0]
    if candidate_indices.size == 0:
        return []

    ranked = candidate_indices[np.argsort(similarity[candidate_indices])[::-1]]
    return ranked[:top_k].tolist()


def _extract_attention_layers(multihead_attention: Any) -> list[Tensor]:
    if multihead_attention is None:
        return []
    return [attn for attn in multihead_attention if torch.is_tensor(attn) and attn.ndim == 4]


def _metadata_schedule_to_tensor(metadata: dict[str, Any], device: torch.device) -> Tensor | None:
    reuse_schedule = metadata.get("vla_cache_reuse_schedule")
    if reuse_schedule is None:
        return None
    if torch.is_tensor(reuse_schedule):
        return reuse_schedule.to(device=device, dtype=torch.float32)
    if isinstance(reuse_schedule, (list, tuple)) and reuse_schedule:
        return torch.tensor(reuse_schedule, device=device, dtype=torch.float32)
    return None


def _get_effective_reuse_count_for_layer(
    layer_idx: int,
    reusable_token_count: int,
    reuse_schedule: Tensor | None,
    pruning_loc: list[int] | tuple[int, ...] | None,
) -> int:
    if reusable_token_count <= 0 or reuse_schedule is None or not pruning_loc:
        return 0

    effective_top_k = 0
    for pruning_layer in pruning_loc:
        pruning_layer = int(pruning_layer)
        if pruning_layer > layer_idx or pruning_layer >= int(reuse_schedule.numel()):
            continue
        layer_top_k = max(1, int(float(reuse_schedule[pruning_layer].item()) * reusable_token_count))
        effective_top_k = max(effective_top_k, layer_top_k)
    return min(effective_top_k, reusable_token_count)


def _get_query_positions_for_layer(attn_map: Tensor, metadata: dict[str, Any], layer_idx: int) -> Tensor:
    query_len, key_len = int(attn_map.shape[0]), int(attn_map.shape[1])
    full_positions = torch.arange(key_len, device=attn_map.device, dtype=torch.long)

    if query_len == key_len:
        return full_positions

    reusable_tokens = metadata.get("vla_cache_reusable_tokens") or []
    reuse_schedule = _metadata_schedule_to_tensor(metadata, attn_map.device)
    pruning_loc = metadata.get("vla_cache_pruning_loc")

    effective_top_k = _get_effective_reuse_count_for_layer(
        layer_idx=layer_idx,
        reusable_token_count=len(reusable_tokens),
        reuse_schedule=reuse_schedule,
        pruning_loc=pruning_loc,
    )
    if effective_top_k <= 0:
        return full_positions[:query_len]

    selected_reusable = torch.as_tensor(
        reusable_tokens[:effective_top_k],
        device=attn_map.device,
        dtype=torch.long,
    )
    query_positions = full_positions[~torch.isin(full_positions, selected_reusable)]
    if int(query_positions.numel()) != query_len:
        # Fall back to a length match instead of crashing when metadata and attention shapes drift.
        return full_positions[:query_len]
    return query_positions


@torch.no_grad()
def get_layer_mask_schedule(
    multihead_attention: Any,
    *,
    apply_weighted_growth: bool = True,
    growth_factor: float = 0.55,
    required_num_layers: int | None = None,
) -> Tensor | None:
    attention_layers = _extract_attention_layers(multihead_attention)
    if len(attention_layers) <= 1:
        return None

    entropies = []
    for attn in attention_layers[:-1]:
        attn_mean = attn.detach().float().mean(dim=1)[0]
        attn_mean = attn_mean / attn_mean.sum(dim=-1, keepdim=True).clamp(min=1e-10)
        attn_mean = torch.nan_to_num(attn_mean, nan=0.0)
        token_entropy = -torch.sum(attn_mean * torch.log(attn_mean + 1e-10), dim=-1)
        entropies.append(token_entropy.mean())

    if not entropies:
        return None

    entropies_t = torch.stack(entropies)
    norm_entropy = (entropies_t - entropies_t.min()) / (entropies_t.max() - entropies_t.min() + 1e-10)
    reuse = 1.0 - norm_entropy

    if apply_weighted_growth:
        reuse_list = reuse.tolist()
        for idx in range(1, len(reuse_list)):
            delta = reuse_list[idx] - reuse_list[idx - 1]
            if delta > 0:
                reuse_list[idx] = reuse_list[idx - 1] + delta * growth_factor
        reuse = torch.tensor(reuse_list, dtype=torch.float32, device=attention_layers[0].device)

    if required_num_layers is not None and required_num_layers > 0:
        target_num_layers = max(int(required_num_layers), int(reuse.numel()))
        if reuse.numel() < target_num_layers:
            expanded_reuse = torch.empty(target_num_layers, dtype=reuse.dtype, device=reuse.device)
            expanded_reuse[: reuse.numel()] = reuse
            expanded_reuse[reuse.numel() :] = reuse[-1]
            reuse = expanded_reuse

    return reuse


def _resolve_layer_index(num_layers: int, layer_id: int) -> int:
    if num_layers <= 0:
        raise ValueError("No attention layers available.")
    if layer_id < 0:
        layer_id += num_layers
    return min(max(layer_id, 0), num_layers - 1)


@torch.no_grad()
def compute_attention_score_tokens(
    multihead_attention: Any,
    metadata: dict[str, Any],
    *,
    attention_layer: int,
) -> tuple[list[Tensor], list[PatchGridMeta]]:
    attention_layers = _extract_attention_layers(multihead_attention)
    if not attention_layers:
        return [], []

    layer_idx = _resolve_layer_index(len(attention_layers), attention_layer)
    attn_map = attention_layers[layer_idx].detach().float().squeeze(0).mean(dim=0)
    query_positions = _get_query_positions_for_layer(attn_map, metadata, layer_idx)

    patches_per_image = int(metadata["patches_per_image"])
    num_images = int(metadata["num_images"])
    num_patch_tokens_total = int(metadata["num_patch_tokens_total"])
    num_prompt_tokens = int(metadata["num_prompt_tokens"])

    prompt_start = 1 + num_patch_tokens_total
    prompt_end = prompt_start + num_prompt_tokens
    text_mask = (query_positions >= prompt_start) & (query_positions < prompt_end)

    score_tokens: list[Tensor] = []
    metas: list[PatchGridMeta] = []
    for image_idx in range(num_images):
        visual_start = 1 + image_idx * patches_per_image
        visual_end = min(visual_start + patches_per_image, attn_map.shape[1])
        if not torch.any(text_mask) or visual_end <= visual_start:
            scores = torch.zeros((1, patches_per_image), dtype=torch.float32, device=attn_map.device)
        else:
            relation = attn_map[text_mask, visual_start:visual_end]
            if relation.numel() == 0:
                scores = torch.zeros((1, patches_per_image), dtype=torch.float32, device=attn_map.device)
            else:
                scores = relation.mean(dim=0, keepdim=True)
                if scores.shape[-1] < patches_per_image:
                    padded = torch.zeros((1, patches_per_image), dtype=scores.dtype, device=scores.device)
                    padded[:, : scores.shape[-1]] = scores
                    scores = padded
        score_tokens.append(scores)
        metas.append(infer_patch_grid(patches_per_image))

    return score_tokens, metas


@torch.no_grad()
def select_reusable_visual_tokens(
    current_images: list[Image.Image | np.ndarray],
    previous_images: list[Image.Image | np.ndarray],
    previous_attentions: Any,
    metadata: dict[str, Any],
    *,
    patch_size: int,
    similarity_threshold: float,
    static_top_k: int,
    attention_top_k: int,
    attention_layer: int,
    required_num_layers: int | None = None,
) -> tuple[list[Tensor], list[PatchGridMeta], list[Tensor], list[int], Tensor | None]:
    score_tokens, metas = compute_attention_score_tokens(
        previous_attentions,
        metadata,
        attention_layer=attention_layer,
    )
    if not score_tokens:
        return [], [], [], [], None

    num_images = min(len(current_images), len(previous_images), len(score_tokens))
    patches_per_image = int(metadata["patches_per_image"])
    reusable_token_indices: list[int] = []
    reuse_masks: list[Tensor] = []

    for image_idx in range(num_images):
        static_patch_ids = find_static_patches(
            current_images[image_idx],
            previous_images[image_idx],
            patch_size=patch_size,
            top_k=static_top_k,
            similarity_threshold=similarity_threshold,
        )
        scores = score_tokens[image_idx][0]
        top_k = min(max(attention_top_k, 0), scores.numel())
        if top_k > 0:
            task_relevant_patch_ids = torch.topk(scores, k=top_k, dim=-1).indices.tolist()
        else:
            task_relevant_patch_ids = []

        reusable_patch_ids = sorted(set(static_patch_ids) - set(task_relevant_patch_ids))
        reuse_mask = torch.zeros((1, patches_per_image), dtype=torch.bool, device=scores.device)
        if reusable_patch_ids:
            reuse_mask[0, reusable_patch_ids] = True
            token_offset = 1 + image_idx * patches_per_image
            reusable_token_indices.extend(token_offset + patch_id for patch_id in reusable_patch_ids)
        reuse_masks.append(reuse_mask)

    schedule = get_layer_mask_schedule(previous_attentions, required_num_layers=required_num_layers)
    return score_tokens[:num_images], metas[:num_images], reuse_masks, reusable_token_indices, schedule
