# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Assemble grouped observations for the depth Student policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    assemble_perceptive_obs_dict,
    build_perceptive_obs_cfg,
    flatten_perceptive_obs,
    prod_dims,
    unflatten_perceptive_obs,
)
from rsl_rl.modules.sonic.utils import ConfigDict, to_config

# Re-export teacher flatten helpers for storage reuse (depth stored under height_map key).
__all__ = [
    "assemble_student_obs_dict",
    "extract_depth_tensor",
    "flatten_perceptive_obs",
    "normalize_depth_for_encoder",
    "resolve_student_obs_cfg",
    "unflatten_perceptive_obs",
]


def extract_depth_tensor(
    perception: torch.Tensor | Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Pull the depth image out of an Isaac Lab ``perception`` group.

    ``PerceptionCfg.concatenate_terms=False`` yields a dict; a single-term
    concat group yields a raw tensor.
    """

    if isinstance(perception, Mapping):
        if "depth_image" in perception:
            return perception["depth_image"]
        if len(perception) == 1:
            return next(iter(perception.values()))
        raise KeyError(
            "perception group is a mapping without 'depth_image'; "
            f"keys={list(perception.keys())}"
        )
    if not torch.is_tensor(perception):
        raise TypeError(f"Expected depth tensor or mapping, got {type(perception)}")
    return perception


def normalize_depth_for_encoder(depth: torch.Tensor) -> torch.Tensor:
    """Normalize depth to ``(B, T, H, W)`` (latest history layout).

    Accepted layouts::

        (B, H, W)
        (B, H, W, 1)
        (B, T, H, W)
        (B, T, H, W, 1)
        (B, T, H*W)          # flat spatial, rare
    """

    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    if depth.ndim == 4 and depth.shape[-1] == 1 and depth.shape[1] > 8:
        # ``(B, H, W, 1)`` rather than ``(B, T, H, W)`` when H is large.
        depth = depth.squeeze(-1).unsqueeze(1)
    if depth.ndim == 3:
        # ``(B, H, W)`` or ``(B, T, N)`` — cannot always disambiguate; treat as H×W
        # when last two dims look spatial (H,W >= 8). Caller cfg resolves shape.
        depth = depth.unsqueeze(1)
    if depth.ndim != 4:
        raise ValueError(
            f"Unsupported depth shape {tuple(depth.shape)}; expected rank-4 (B,T,H,W)."
        )
    return depth


def _infer_depth_hw(
    depth: torch.Tensor, configured: Sequence[int] | None
) -> tuple[int, int]:
    if configured is not None and len(configured) == 2:
        return int(configured[0]), int(configured[1])
    if depth.ndim == 4:
        return int(depth.shape[-2]), int(depth.shape[-1])
    raise ValueError(f"Cannot infer depth H×W from shape {tuple(depth.shape)}")


def resolve_student_obs_cfg(
    policy_cfg: Mapping[str, Any], extras: Mapping[str, Any]
) -> ConfigDict:
    """Infer Student obs dims from env grouped observations (depth, not height)."""

    if policy_cfg.get("perceptive_obs_cfg") is not None:
        return to_config(policy_cfg["perceptive_obs_cfg"])

    obs_groups = {
        "actor_obs": "policy",
        "depth": "perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
    }
    obs_groups.update(policy_cfg.get("perceptive_obs_groups") or {})

    grouped_obs = extras.get("observations", {})
    required = [
        obs_groups["actor_obs"],
        obs_groups["depth"],
        obs_groups["proprio_seq"],
        obs_groups["motion_ref"],
    ]
    missing = [name for name in required if name not in grouped_obs]
    if missing:
        raise ValueError(
            "Perceptive SONIC Student requires grouped observations in env extras. "
            f"Missing groups: {missing}. Available: {list(grouped_obs.keys())}"
        )

    actor_obs = grouped_obs[obs_groups["actor_obs"]]
    depth = normalize_depth_for_encoder(
        extract_depth_tensor(grouped_obs[obs_groups["depth"]])
    )
    proprio_seq = grouped_obs[obs_groups["proprio_seq"]]

    depth_hw = policy_cfg.get("depth_shape") or policy_cfg.get("height_map_shape")
    grid_h, grid_w = _infer_depth_hw(depth, depth_hw)
    depth_sequence_length = int(depth.shape[1])
    height_map_shape = (grid_h, grid_w)

    if proprio_seq.ndim != 2:
        raise ValueError(
            f"Expected flat proprio_seq (B, T·D), got {tuple(proprio_seq.shape)}."
        )
    proprio_term_dims = policy_cfg.get("proprio_term_dims") or (3, 29, 29, 29, 3)
    proprio_seq_dim = int(sum(int(d) for d in proprio_term_dims))
    if proprio_seq.shape[1] % proprio_seq_dim != 0:
        raise ValueError(
            f"Flat proprio_seq dim {proprio_seq.shape[1]} is not divisible by "
            f"per-frame dim {proprio_seq_dim}."
        )
    sequence_length = int(proprio_seq.shape[1] // proprio_seq_dim)

    if actor_obs.ndim == 2 and actor_obs.shape[-1] == sequence_length * proprio_seq_dim:
        actor_obs_dim = proprio_seq_dim
    else:
        actor_obs_dim = int(actor_obs.shape[-1])

    motion_ref_dims = policy_cfg.get("motion_ref_dims")
    motion_ref_names = policy_cfg.get("motion_ref_names")
    if not motion_ref_dims or not motion_ref_names:
        raise ValueError(
            "policy.motion_ref_dims and policy.motion_ref_names are required."
        )

    # Feed the raw motion reference to the intent query.
    adaptor_motion_ref_dim = int(
        sum(prod_dims(motion_ref_dims[name]) for name in motion_ref_names)
    )
    if not bool(policy_cfg.get("intent_use_motion_ref", True)):
        adaptor_motion_ref_dim = 0

    # Privileged labels are storage/loss-only, never depth encoder inputs.
    label_dims = {}
    for key, dim_key in (
        ("foot_scans", "foot_scan_dim"),
        ("proprio_velocity_target", "proprio_velocity_target_dim"),
    ):
        if key in obs_groups:
            value = grouped_obs[obs_groups[key]]
            label_dims[dim_key] = int(value.reshape(value.shape[0], -1).shape[-1])
    if label_dims.get("proprio_velocity_target_dim", 3) != 3:
        raise ValueError("Student velocity target must contain vx, vy, vz")

    return build_perceptive_obs_cfg(
        actor_obs_dim=actor_obs_dim,
        height_map_shape=height_map_shape,
        proprio_seq_dim=proprio_seq_dim,
        sequence_length=sequence_length,
        motion_ref_dims=motion_ref_dims,
        motion_ref_names=motion_ref_names,
        sequence_center_index=policy_cfg.get("sequence_center_index"),
        perceptive_dim=policy_cfg.get("perceptive_dim", 64),
        residual_scale=policy_cfg.get("residual_scale", 1.0),
        proprio_term_dims=proprio_term_dims,
        height_map_sequence_length=depth_sequence_length,
        adaptor_motion_ref_dim=adaptor_motion_ref_dim,
        # Keep both keys: the generic PPO flatten path calls this tensor a
        # ``height_map``, while the Student semantic contract calls it depth.
        obs_groups={**obs_groups, "height_map": obs_groups["depth"]},
        **label_dims,
    )


def assemble_student_obs_dict(
    obs: torch.Tensor | Mapping[str, torch.Tensor],
    extras: Mapping[str, Any] | None,
    perceptive_obs_cfg: Mapping[str, Any],
    *,
    obs_groups: Mapping[str, str] | None = None,
) -> dict[str, torch.Tensor]:
    """Build the structured dict consumed by :class:`PerceptiveSonicStudentModule`.

    Depth is stored under ``height_map`` so shared spatial-encoder / flatten
    helpers stay reusable (Student replaces height with depth at the group map).
    """

    cfg = to_config(perceptive_obs_cfg)
    groups = {
        "actor_obs": "policy",
        "depth": "perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
    }
    if obs_groups:
        groups.update(obs_groups)

    if isinstance(obs, Mapping):
        obs_dict = dict(obs)
        if "height_map" not in obs_dict and "depth" in obs_dict:
            obs_dict["height_map"] = obs_dict["depth"]
    else:
        grouped = (extras or {}).get("observations", {})
        depth = extract_depth_tensor(grouped[groups["depth"]])
        obs_dict = {
            "actor_obs": grouped.get(groups["actor_obs"], obs),
            "height_map": depth,
            "proprio_seq": grouped[groups["proprio_seq"]],
            "motion_ref": grouped[groups["motion_ref"]],
        }
        for key in ("foot_scans", "proprio_velocity_target"):
            if key in cfg.get("obs_groups", {}):
                obs_dict[key] = grouped[cfg.obs_groups[key]]

    depth = normalize_depth_for_encoder(obs_dict["height_map"])
    grid_h, grid_w = int(cfg.height_map_shape[0]), int(cfg.height_map_shape[1])
    if depth.shape[-2] != grid_h or depth.shape[-1] != grid_w:
        # Allow flat ``(B, T, H*W)`` recovery.
        if depth.shape[-1] == grid_h * grid_w and depth.ndim == 3:
            depth = depth.reshape(depth.shape[0], depth.shape[1], grid_h, grid_w)
        else:
            raise ValueError(
                f"Depth spatial shape {tuple(depth.shape[-2:])} != configured "
                f"{grid_h}x{grid_w}."
            )
    obs_dict["height_map"] = depth

    # Reuse teacher assembler for proprio / motion_ref / actor_obs packaging.
    return assemble_perceptive_obs_dict(obs_dict, None, cfg)
