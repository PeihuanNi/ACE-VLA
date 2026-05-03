"""Utilities for ACE scoring, token pruning, and rollout overlays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor


@dataclass
class PatchGridMeta:
    num_patches: int
    num_extra_tokens: int
    patches_per_side: int


@dataclass
class TokenSelectionState:
    frame_idx: int = 0
    last_score_token: list[Tensor] | None = None
    last_score_region: list[Tensor] | None = None
    last_important_region: list[Tensor] | None = None
    last_overlay_labels: list[Tensor] | None = None
    last_overlay_grid: list[Tensor] | None = None
    global_active_region_masks: list[Tensor] | None = None
    pending_global_pool_restore: bool = False
    last_heatmap_grid: list[Tensor] | None = None
    last_keep_grid: list[Tensor] | None = None
    last_heatmap_mask_grid: list[Tensor] | None = None
    last_heatmap_mask_mode: str | None = None
    last_actions_l1: float | None = None
    ema_l1: float | None = None
    ema_l1_mean: float | None = None
    ema_l1_var: float = 0.0
    last_accel: float | None = None
    ema_accel: float | None = None
    last_accel_xyz: float | None = None
    ema_accel_xyz: float | None = None
    ema_accel_xyz_var: float = 0.0
    last_accel_rot: float | None = None
    ema_accel_rot: float | None = None
    ema_accel_rot_var: float = 0.0

    def reset(self) -> None:
        self.frame_idx = 0
        self.last_score_token = None
        self.last_score_region = None
        self.last_important_region = None
        self.last_overlay_labels = None
        self.last_overlay_grid = None
        self.global_active_region_masks = None
        self.pending_global_pool_restore = False
        self.last_heatmap_grid = None
        self.last_keep_grid = None
        self.last_heatmap_mask_grid = None
        self.last_heatmap_mask_mode = None
        self.last_actions_l1 = None
        self.ema_l1 = None
        self.ema_l1_mean = None
        self.ema_l1_var = 0.0
        self.last_accel = None
        self.ema_accel = None
        self.last_accel_xyz = None
        self.ema_accel_xyz = None
        self.ema_accel_xyz_var = 0.0
        self.last_accel_rot = None
        self.ema_accel_rot = None
        self.ema_accel_rot_var = 0.0


def infer_patch_grid(num_tokens: int) -> PatchGridMeta:
    patches_per_side = int(round(math.sqrt(num_tokens)))
    if patches_per_side * patches_per_side != num_tokens:
        raise ValueError(f"Unable to infer square patch grid from token count {num_tokens}.")
    return PatchGridMeta(num_patches=num_tokens, num_extra_tokens=0, patches_per_side=patches_per_side)


def compute_region_scores(token_scores: Tensor, patches_per_side: int, region_patch_size: int) -> Tensor:
    if patches_per_side % region_patch_size != 0:
        raise ValueError(
            f"region_patch_size ({region_patch_size}) must divide patches_per_side ({patches_per_side})."
        )
    batch_size, num_patches = token_scores.shape
    if num_patches != patches_per_side * patches_per_side:
        raise ValueError("Token scores do not match the inferred patch grid.")
    region_h = patches_per_side // region_patch_size
    region_w = patches_per_side // region_patch_size
    reshaped = token_scores.view(batch_size, region_h, region_patch_size, region_w, region_patch_size)
    region_scores = reshaped.mean(dim=(2, 4))
    return region_scores.view(batch_size, region_h * region_w)


def expand_region_mask(region_mask: Tensor, patches_per_side: int, region_patch_size: int) -> Tensor:
    if patches_per_side % region_patch_size != 0:
        raise ValueError(
            f"region_patch_size ({region_patch_size}) must divide patches_per_side ({patches_per_side})."
        )
    batch_size, num_regions = region_mask.shape
    region_h = patches_per_side // region_patch_size
    region_w = patches_per_side // region_patch_size
    if num_regions != region_h * region_w:
        raise ValueError("Region mask does not match the inferred patch grid.")
    region_mask_2d = region_mask.view(batch_size, region_h, region_w)
    expanded = region_mask_2d.repeat_interleave(region_patch_size, dim=1).repeat_interleave(region_patch_size, dim=2)
    return expanded.view(batch_size, patches_per_side * patches_per_side)


def compute_relative_deviation(raw_value: float | None, ema_value: float | None) -> float | None:
    if raw_value is None or ema_value is None:
        return None
    denom = max(abs(ema_value), 1e-8)
    return (raw_value - ema_value) / denom


def sigmoid_ratio(value: float) -> float:
    x = max(min(value, 60.0), -60.0)
    return 1.0 / (1.0 + math.exp(-x))


def ratio_to_keep_tokens(
    ratio: float,
    min_kept_tokens: int,
    max_kept_tokens: int,
    direction: str,
) -> int:
    ratio = max(min(ratio, 1.0), 0.0)
    span = max_kept_tokens - min_kept_tokens
    if direction == "reverse":
        eff = min_kept_tokens + ratio * span
    else:
        eff = max_kept_tokens - ratio * span
    return int(round(min(max(eff, min_kept_tokens), max_kept_tokens)))


def update_ema_mean_and_var(
    value: float,
    mean: float | None,
    var: float,
    alpha: float,
) -> tuple[float, float]:
    if mean is None:
        return value, 0.0
    new_mean = alpha * mean + (1.0 - alpha) * value
    new_var = alpha * var + (1.0 - alpha) * (value - mean) * (value - new_mean)
    return new_mean, max(new_var, 0.0)


def build_overlay_labels(keep: Tensor, important: Tensor, clipped: Tensor) -> Tensor:
    if keep.dim() == 1:
        keep = keep.unsqueeze(0)
    if important.dim() == 1:
        important = important.unsqueeze(0)
    if clipped.dim() == 1:
        clipped = clipped.unsqueeze(0)

    overlay = torch.zeros_like(keep, dtype=torch.uint8)
    overlay[keep & ~important] = 1
    overlay[keep & important] = 2
    overlay[clipped] = 3
    return overlay


def select_regions_by_mass(score_region: Tensor, mass: float) -> Tensor:
    if mass <= 0.0:
        top_idx = torch.argmax(score_region, dim=-1, keepdim=True)
        keep = torch.zeros_like(score_region, dtype=torch.bool)
        keep.scatter_(1, top_idx, True)
        return keep
    if mass >= 1.0:
        return torch.ones_like(score_region, dtype=torch.bool)

    scores = torch.clamp(score_region.float(), min=0.0)
    batch_size, num_regions = scores.shape
    keep = torch.zeros_like(scores, dtype=torch.bool)
    order = torch.argsort(scores, dim=-1, descending=True)
    sorted_scores = torch.gather(scores, 1, order)
    cumulative = torch.cumsum(sorted_scores, dim=-1)
    totals = sorted_scores.sum(dim=-1, keepdim=True)

    for batch_idx in range(batch_size):
        if float(totals[batch_idx].item()) <= 0.0:
            keep[batch_idx, order[batch_idx, 0]] = True
            continue

        threshold = float(totals[batch_idx].item()) * mass
        cutoff = int(torch.searchsorted(cumulative[batch_idx], cumulative.new_tensor(threshold), right=False).item())
        cutoff = min(cutoff, num_regions - 1)
        chosen = order[batch_idx, : cutoff + 1]
        keep[batch_idx, chosen] = True

    return keep


def apply_min_max_constraints(
    keep_pre: Tensor,
    score_region: Tensor,
    min_regions: int,
    max_regions: int,
) -> tuple[Tensor, Tensor]:
    batch_size, num_regions = keep_pre.shape
    min_regions = max(min_regions, 0)
    max_regions = min(max_regions, num_regions) if max_regions > 0 else num_regions
    keep_mask = keep_pre.clone()
    clipped_mask = torch.zeros_like(keep_pre, dtype=torch.bool)
    order = torch.argsort(score_region, dim=-1, descending=True)
    for batch_idx in range(batch_size):
        keep_count = int(keep_mask[batch_idx].sum().item())
        if keep_count < min_regions:
            needed = min_regions - keep_count
            add_indices = [idx for idx in order[batch_idx].tolist() if not keep_mask[batch_idx, idx]][:needed]
            if add_indices:
                keep_mask[batch_idx, add_indices] = True
        keep_count = int(keep_mask[batch_idx].sum().item())
        if keep_count > max_regions:
            top = order[batch_idx, :max_regions]
            new_keep = torch.zeros_like(keep_mask[batch_idx])
            new_keep[top] = True
            clipped = keep_mask[batch_idx] & ~new_keep
            keep_mask[batch_idx] = new_keep
            clipped_mask[batch_idx] = clipped
    return keep_mask, clipped_mask


def discard_top_scoring_regions(
    score_region: Tensor,
    keep_region: Tensor,
    discard_ratio: float,
    max_discard: Tensor | None = None,
    mode: str = "top",
) -> Tensor:
    batch_size = score_region.shape[0]
    discard_mask = torch.zeros_like(keep_region, dtype=torch.bool)
    if discard_ratio <= 0.0:
        return discard_mask

    for batch_idx in range(batch_size):
        kept_indices = keep_region[batch_idx].nonzero(as_tuple=True)[0]
        if len(kept_indices) == 0:
            continue

        num_to_discard = int(math.ceil(len(kept_indices) * discard_ratio))
        if max_discard is not None:
            num_to_discard = min(num_to_discard, int(max_discard[batch_idx].item()))
        if num_to_discard <= 0:
            continue

        kept_scores = score_region[batch_idx, kept_indices]
        if mode == "middle":
            sorted_idx = torch.argsort(kept_scores, descending=False)
            n = len(sorted_idx)
            mid_start = (n - num_to_discard) // 2
            mid_end = mid_start + num_to_discard
            selected_idx = sorted_idx[mid_start:mid_end]
        else:
            descending = mode == "top"
            selected_idx = torch.argsort(kept_scores, descending=descending)[:num_to_discard]

        absolute_indices = kept_indices[selected_idx]
        discard_mask[batch_idx, absolute_indices] = True

    return discard_mask


def prune_image_embeddings(
    image_embs: list[Tensor],
    keep_token_masks: list[Tensor],
    img_masks: list[Tensor],
    metas: list[PatchGridMeta],
) -> tuple[list[Tensor], list[Tensor]]:
    pruned_embs: list[Tensor] = []
    pruned_pad_masks: list[Tensor] = []
    use_nvtx = torch.cuda.is_available()
    for emb, keep_mask, img_mask, meta in zip(image_embs, keep_token_masks, img_masks, metas, strict=True):
        batch_size, _, hidden = emb.shape
        per_batch_tokens = []
        lengths = []
        for batch_idx in range(batch_size):
            if not bool(img_mask[batch_idx].item()):
                per_batch_tokens.append(emb.new_zeros((0, hidden)))
                lengths.append(0)
                continue
            keep_idx = torch.nonzero(keep_mask[batch_idx], as_tuple=False).squeeze(-1)
            if use_nvtx and emb.is_cuda:
                torch.cuda.nvtx.range_push("ace_prune.index_select")
            try:
                kept = emb[batch_idx].index_select(0, keep_idx) if keep_idx.numel() > 0 else emb[batch_idx, :0]
            finally:
                if use_nvtx and emb.is_cuda:
                    torch.cuda.nvtx.range_pop()
            per_batch_tokens.append(kept)
            lengths.append(kept.shape[0])
        max_len = max(lengths) if lengths else 0
        padded = emb.new_zeros((batch_size, max_len, hidden))
        pad_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=emb.device)
        for batch_idx, length in enumerate(lengths):
            if length > 0:
                if use_nvtx and emb.is_cuda:
                    torch.cuda.nvtx.range_push("ace_prune.pad_copy")
                try:
                    padded[batch_idx, :length] = per_batch_tokens[batch_idx]
                    pad_mask[batch_idx, :length] = True
                finally:
                    if use_nvtx and emb.is_cuda:
                        torch.cuda.nvtx.range_pop()
        pruned_embs.append(padded)
        pruned_pad_masks.append(pad_mask)
    return pruned_embs, pruned_pad_masks


def update_token_selection_state(
    score_tokens: list[Tensor],
    metas: list[PatchGridMeta],
    state: TokenSelectionState,
    *,
    region_patch_size: int,
    grad_region_mass: float,
    grad_region_ema: float,
    grad_keep_prev: bool,
    overlay_mode: str,
    score_debug_heatmap: bool,
) -> None:
    if not score_tokens:
        return

    score_regions: list[Tensor] = []
    important_regions: list[Tensor] = []
    overlay_labels: list[Tensor] = []
    overlay_grids: list[Tensor] = []
    keep_grids: list[Tensor] = []
    heatmap_grids: list[Tensor] = []

    for idx, score_token in enumerate(score_tokens):
        meta = metas[idx]
        batch_size = score_token.shape[0]
        score_region = compute_region_scores(score_token, meta.patches_per_side, region_patch_size)

        if grad_region_ema > 0 and state.last_score_region is not None and len(state.last_score_region) > idx:
            score_region = grad_region_ema * state.last_score_region[idx] + (1.0 - grad_region_ema) * score_region

        if score_debug_heatmap:
            important_region = torch.ones_like(score_region, dtype=torch.bool)
        else:
            important_region = select_regions_by_mass(score_region, grad_region_mass)
            if grad_keep_prev and state.last_important_region is not None and len(state.last_important_region) > idx:
                important_region = important_region | state.last_important_region[idx]

        keep_region = important_region
        keep_token = expand_region_mask(keep_region, meta.patches_per_side, region_patch_size)
        important_token = expand_region_mask(important_region, meta.patches_per_side, region_patch_size)
        clipped_token = torch.zeros_like(keep_token, dtype=torch.bool)

        overlay_label = build_overlay_labels(keep_token, important_token, clipped_token)
        overlay_grid = overlay_label.view(batch_size, meta.patches_per_side, meta.patches_per_side)
        keep_grid = keep_token.view(batch_size, meta.patches_per_side, meta.patches_per_side)

        score_regions.append(score_region)
        important_regions.append(important_region)
        overlay_labels.append(overlay_label)
        overlay_grids.append(overlay_grid)
        keep_grids.append(keep_grid)

        if score_debug_heatmap or overlay_mode in {"heatmap", "heatmap_plain"}:
            region_side = meta.patches_per_side // region_patch_size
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
    state.last_score_region = [score.detach() for score in score_regions]
    state.last_important_region = [mask.detach() for mask in important_regions]
    state.last_overlay_labels = [label.detach() for label in overlay_labels]
    state.last_overlay_grid = [grid.detach() for grid in overlay_grids]
    state.last_keep_grid = [grid.detach() for grid in keep_grids]
    state.last_heatmap_grid = [grid.detach() for grid in heatmap_grids] if heatmap_grids else None
    if score_debug_heatmap:
        state.last_heatmap_mask_grid = None
        state.last_heatmap_mask_mode = None
    else:
        state.last_heatmap_mask_grid = [grid.detach() for grid in keep_grids]
        state.last_heatmap_mask_mode = "pruned"
    state.frame_idx += 1


def update_heatmap_mask_state(
    score_tokens: list[Tensor],
    metas: list[PatchGridMeta],
    state: TokenSelectionState,
    *,
    region_patch_size: int,
    mask_tokens: list[Tensor] | None = None,
    mask_mode: str | None = None,
) -> None:
    if not score_tokens:
        state.last_score_token = None
        state.last_score_region = None
        state.last_important_region = None
        state.last_overlay_labels = None
        state.last_overlay_grid = None
        state.last_keep_grid = None
        state.last_heatmap_grid = None
        state.last_heatmap_mask_grid = None
        state.last_heatmap_mask_mode = None
        return

    score_regions: list[Tensor] = []
    important_regions: list[Tensor] | None = [] if mask_tokens is not None else None
    keep_grids: list[Tensor] = []
    heatmap_grids: list[Tensor] = []
    heatmap_mask_grids: list[Tensor] = []

    for idx, score_token in enumerate(score_tokens):
        meta = metas[idx]
        batch_size = score_token.shape[0]
        score_region = compute_region_scores(score_token, meta.patches_per_side, region_patch_size)
        score_regions.append(score_region)

        region_side = meta.patches_per_side // region_patch_size
        sr_f = score_region.float()
        sr_min = sr_f.min(dim=-1, keepdim=True).values
        sr_max = sr_f.max(dim=-1, keepdim=True).values
        sr_norm = torch.where(
            sr_max > sr_min,
            (sr_f - sr_min) / (sr_max - sr_min + 1e-8),
            torch.zeros_like(sr_f),
        )
        heatmap_grids.append(sr_norm.view(batch_size, region_side, region_side))

        if mask_tokens is None:
            continue

        keep_token = mask_tokens[idx].to(dtype=torch.bool)
        keep_grids.append(keep_token.view(batch_size, meta.patches_per_side, meta.patches_per_side))
        keep_region = compute_region_scores(
            keep_token.float(),
            meta.patches_per_side,
            region_patch_size,
        ) > 0.5
        heatmap_mask_grids.append(keep_region.view(batch_size, region_side, region_side))
        assert important_regions is not None
        important_regions.append(keep_region)

    state.last_score_token = [score.detach() for score in score_tokens]
    state.last_score_region = [score.detach() for score in score_regions]
    state.last_important_region = [mask.detach() for mask in important_regions] if important_regions is not None else None
    state.last_overlay_labels = None
    state.last_overlay_grid = None
    state.last_keep_grid = [grid.detach() for grid in keep_grids] if keep_grids else None
    state.last_heatmap_grid = [grid.detach() for grid in heatmap_grids]
    state.last_heatmap_mask_grid = [grid.detach() for grid in heatmap_mask_grids] if heatmap_mask_grids else None
    state.last_heatmap_mask_mode = mask_mode if heatmap_mask_grids else None


def get_stacked_token_selection_state(state: TokenSelectionState | None) -> dict[str, Tensor | str] | None:
    if state is None:
        return None

    stacked_state: dict[str, Tensor | str] = {}

    if state.last_overlay_grid:
        stacked_state["last_overlay_grid"] = torch.stack(state.last_overlay_grid, dim=0)
    if state.last_score_token:
        stacked_state["last_token_scores"] = torch.stack(state.last_score_token, dim=0)
    if state.last_score_region:
        stacked_state["last_region_scores"] = torch.stack(state.last_score_region, dim=0)
    if state.last_heatmap_grid:
        stacked_state["last_heatmap_grid"] = torch.stack(state.last_heatmap_grid, dim=0)
    if state.last_keep_grid:
        stacked_state["last_keep_grid"] = torch.stack(state.last_keep_grid, dim=0)
    if state.last_heatmap_mask_grid:
        stacked_state["last_heatmap_mask_grid"] = torch.stack(state.last_heatmap_mask_grid, dim=0)
    if state.last_heatmap_mask_mode is not None:
        stacked_state["last_heatmap_mask_mode"] = state.last_heatmap_mask_mode

    return stacked_state or None


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, list):
        if not value:
            return None
        if torch.is_tensor(value[0]):
            return torch.stack(value, dim=0).detach().cpu().numpy()
        return np.stack(value, axis=0)
    return np.array(value)


def _extract_primary_overlay(
    state: dict[str, Tensor | str] | None,
    region_patch_size: int = 1,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str | None]:
    if not state:
        return None, None, None, None, None

    overlay_grid = _to_numpy(state.get("last_overlay_grid"))
    region_scores = _to_numpy(state.get("last_region_scores"))
    heatmap_grid = _to_numpy(state.get("last_heatmap_grid"))
    heatmap_mask_grid = _to_numpy(state.get("last_heatmap_mask_grid"))
    heatmap_mask_mode = state.get("last_heatmap_mask_mode")

    def _pick_primary(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        if arr.ndim >= 4:
            return arr[0, 0]
        if arr.ndim == 3:
            return arr[0, 0] if arr.shape[1] == 1 else arr[0]
        return arr

    overlay_primary = _pick_primary(overlay_grid)
    region_scores_primary = _pick_primary(region_scores)
    heatmap_primary = _pick_primary(heatmap_grid)
    heatmap_mask_primary = _pick_primary(heatmap_mask_grid)

    if (
        overlay_primary is not None
        and overlay_primary.ndim == 2
        and region_patch_size > 1
        and overlay_primary.shape[0] % region_patch_size == 0
        and overlay_primary.shape[1] % region_patch_size == 0
    ):
        grid_h, grid_w = overlay_primary.shape
        region_h = grid_h // region_patch_size
        region_w = grid_w // region_patch_size
        labels = overlay_primary.reshape(region_h, region_patch_size, region_w, region_patch_size)

        if region_scores_primary is not None and region_scores_primary.size == grid_h * grid_w:
            scores = region_scores_primary.reshape(region_h, region_patch_size, region_w, region_patch_size)
            label_scores = np.zeros((4, region_h, region_w), dtype=np.float32)
            for label in range(4):
                label_scores[label] = (scores * (labels == label)).sum(axis=(1, 3))
            overlay_primary = label_scores.argmax(axis=0).astype(np.uint8)
            region_scores_primary = scores.mean(axis=(1, 3))
        else:
            label_counts = np.zeros((4, region_h, region_w), dtype=np.int32)
            for label in range(4):
                label_counts[label] = (labels == label).sum(axis=(1, 3))
            overlay_primary = label_counts.argmax(axis=0).astype(np.uint8)

    if region_scores_primary is not None:
        if region_scores_primary.ndim > 1:
            region_scores_primary = region_scores_primary.reshape(-1)
        target_shape = None
        if heatmap_primary is not None:
            target_shape = heatmap_primary.shape
        elif overlay_primary is not None:
            target_shape = overlay_primary.shape
        if target_shape is not None and region_scores_primary.size == int(np.prod(target_shape)):
            region_scores_primary = region_scores_primary.reshape(target_shape)

    return (
        overlay_primary,
        region_scores_primary,
        heatmap_primary,
        heatmap_mask_primary,
        heatmap_mask_mode if isinstance(heatmap_mask_mode, str) else None,
    )


def _apply_heatmap_overlay(
    image: np.ndarray,
    heatmap_grid: np.ndarray | None,
    region_scores: np.ndarray | None = None,
    *,
    alpha: float = 0.5,
    mask_grid: np.ndarray | None = None,
    mask_mode: str = "pruned",
    prune_darken: float = 0.5,
    prune_stripe_gap: int = 4,
    plain_style: bool = False,
) -> np.ndarray:
    if heatmap_grid is None:
        return image

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return image

    image_np = image.astype(np.uint8, copy=False)
    height, width = image_np.shape[:2]

    heatmap_image = Image.fromarray(heatmap_grid.astype(np.float32), mode="F")
    heatmap_up = np.array(heatmap_image.resize((width, height), resample=Image.NEAREST))

    def _jet_colormap(values: np.ndarray) -> np.ndarray:
        red = np.clip(1.5 - np.abs(values - 0.75) * 4.0, 0.0, 1.0)
        green = np.clip(1.5 - np.abs(values - 0.5) * 4.0, 0.0, 1.0)
        blue = np.clip(1.5 - np.abs(values - 0.25) * 4.0, 0.0, 1.0)
        return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)

    heat_rgb = _jet_colormap(np.clip(heatmap_up, 0.0, 1.0))
    blended = (
        image_np.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha
    ).astype(np.uint8)

    if mask_grid is not None:
        mask_arr = mask_grid.astype(np.uint8) if mask_grid.dtype != np.uint8 else mask_grid
        mask_image = Image.fromarray(mask_arr, mode="L").resize((width, height), resample=Image.NEAREST)
        mask_up = np.array(mask_image)
        marked_mask = (mask_up != 0) if mask_mode == "reused" else (mask_up == 0)

        if mask_mode != "reused":
            blended_f = blended.astype(np.float32)
            blended_f[marked_mask] *= prune_darken
            blended = blended_f.astype(np.uint8)

        if prune_stripe_gap > 0 and not plain_style:
            yy, xx = np.mgrid[:height, :width]
            stripe = ((xx + yy) % prune_stripe_gap) < max(1, prune_stripe_gap // 3)
            stripe_mask = marked_mask & stripe
            blended_f = blended.astype(np.float32)
            blended_f[stripe_mask] = blended_f[stripe_mask] * 0.6 + 255.0 * 0.4
            blended = blended_f.astype(np.uint8)

    if region_scores is None:
        return blended

    region_scores = region_scores.astype(np.float32)
    total = float(region_scores.sum())
    if total > 0:
        region_scores = region_scores / total

    region_h, region_w = heatmap_grid.shape
    cell_w = width / max(region_w, 1)
    cell_h = height / max(region_h, 1)
    pil_img = Image.fromarray(blended)
    draw = ImageDraw.Draw(pil_img)
    font_size = max(7, min(12, int(min(cell_w, cell_h) * 0.38)))

    def _load_font(size: int):
        for font_name in ("DejaVuSansMono.ttf", "DejaVuSans.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(font_name, size=size)
            except OSError:
                continue
        return ImageFont.load_default()

    font = _load_font(font_size)
    for row in range(region_h):
        for col in range(region_w):
            x = int((col + 0.03) * cell_w)
            y = int((row + 0.03) * cell_h)
            text = f"{region_scores[row, col]:.3f}"
            draw.text((x + 1, y + 1), text, fill=(0, 0, 0), font=font)
            draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return np.array(pil_img)


def _apply_overlay(
    image: np.ndarray,
    overlay_grid: np.ndarray | None,
    region_scores: np.ndarray | None = None,
    *,
    alpha: float = 0.35,
    show_ids: bool = False,
) -> np.ndarray:
    if overlay_grid is None:
        return image

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return image

    image_np = image.astype(np.uint8, copy=False)
    height, width = image_np.shape[:2]

    overlay_image = Image.fromarray(overlay_grid.astype(np.uint8)).resize((width, height), resample=Image.NEAREST)
    overlay_labels = np.array(overlay_image)

    overlay_colors = np.zeros_like(image_np)
    overlay_colors[overlay_labels == 0] = (0, 255, 0)
    overlay_colors[overlay_labels == 1] = (255, 255, 0)
    overlay_colors[overlay_labels == 2] = (255, 0, 0)
    overlay_colors[overlay_labels == 3] = (0, 0, 255)

    blended = (
        image_np.astype(np.float32) * (1.0 - alpha) + overlay_colors.astype(np.float32) * alpha
    ).astype(np.uint8)

    show_scores = region_scores is not None
    if not show_scores and not show_ids:
        return blended

    if region_scores is not None:
        region_scores = region_scores.astype(np.float32)
        total = float(region_scores.sum())
        if total > 0:
            region_scores = region_scores / total

    region_h, region_w = overlay_grid.shape
    cell_w = width / max(region_w, 1)
    cell_h = height / max(region_h, 1)
    pil_img = Image.fromarray(blended)
    draw = ImageDraw.Draw(pil_img)

    def _load_font(size: int):
        for font_name in ("DejaVuSansMono.ttf", "DejaVuSans.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(font_name, size=size)
            except OSError:
                continue
        return ImageFont.load_default()

    id_font = _load_font(max(10, min(16, int(min(cell_w, cell_h) * 0.55))))
    score_font = _load_font(max(7, min(12, int(min(cell_w, cell_h) * 0.38))))

    for row in range(region_h):
        for col in range(region_w):
            x = int((col + 0.03) * cell_w)
            y = int((row + 0.03) * cell_h)
            if show_ids:
                region_id = row * region_w + col
                label = str(region_id)
                draw.text((x + 1, y + 1), label, fill=(0, 0, 0), font=id_font)
                draw.text((x, y), label, fill=(255, 255, 255), font=id_font)
                y += int(id_font.size * 0.85) if hasattr(id_font, "size") else 10
            if show_scores and region_scores is not None:
                text = f"{region_scores[row, col]:.3f}"
                draw.text((x + 1, y + 1), text, fill=(0, 0, 0), font=score_font)
                draw.text((x, y), text, fill=(255, 255, 255), font=score_font)

    return np.array(pil_img)


def overlay_interpretability_frame(
    image: np.ndarray,
    state: dict[str, Tensor | str] | None,
    *,
    region_patch_size: int = 1,
    overlay_mode: str,
    show_scores: bool,
    show_ids: bool,
    score_debug_heatmap: bool,
) -> np.ndarray:
    overlay_grid, region_scores, heatmap_grid, heatmap_mask_grid, heatmap_mask_mode = _extract_primary_overlay(
        state,
        region_patch_size=region_patch_size,
    )
    if heatmap_grid is not None and (score_debug_heatmap or overlay_mode in {"heatmap", "heatmap_plain"}):
        mask_grid = None if score_debug_heatmap else heatmap_mask_grid
        return _apply_heatmap_overlay(
            image,
            heatmap_grid,
            region_scores if show_scores else None,
            mask_grid=mask_grid,
            mask_mode=heatmap_mask_mode or "pruned",
            plain_style=overlay_mode == "heatmap_plain",
        )
    if overlay_grid is not None:
        return _apply_overlay(
            image,
            overlay_grid,
            region_scores if show_scores else None,
            show_ids=show_ids,
        )
    return image
