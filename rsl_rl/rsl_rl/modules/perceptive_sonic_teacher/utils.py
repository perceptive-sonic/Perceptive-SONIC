# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Shared helpers for Perceptive SONIC Teacher modules.

Working observation contract (current env / agent cfg):
  - ``policy`` / ``proprio_seq``: flat history ``(B, T·D)``
  - ``teacher_perception``: unflattened height history ``(B, T, N)``
  - ``motion_ref``: flat ATM tokenizer features ``(B, 640)``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rsl_rl.modules.sonic.utils import ConfigDict, to_config


def prod_dims(dims: Sequence[int]) -> int:
    return int(torch.tensor(tuple(dims)).prod().item())


def height_map_frame_dim(height_map_shape: Sequence[int]) -> int:
    return prod_dims(height_map_shape)


def flatten_height_map_sequence(height_map: torch.Tensor) -> torch.Tensor:
    """Flatten a height-map sequence to ``(B, T · prod(shape))``."""

    return height_map.reshape(height_map.shape[0], -1)


def reshape_height_map_sequence(
    height_map: torch.Tensor,
    height_map_shape: Sequence[int],
    sequence_length: int,
) -> torch.Tensor:
    """Restore height-map tensor to ``(B, T, *height_map_shape)``."""

    shape = tuple(int(v) for v in height_map_shape)
    expected = sequence_length * height_map_frame_dim(shape)
    if height_map.ndim >= 3 and height_map.shape[1] == sequence_length:
        return height_map
    flat = height_map.reshape(height_map.shape[0], -1)
    if flat.shape[-1] != expected:
        raise ValueError(f"Height-map flat dim {flat.shape[-1]} != expected {expected}.")
    return flat.reshape(height_map.shape[0], sequence_length, *shape)


def term_major_flat_to_frame_major(
    flat: torch.Tensor,
    term_dims: Sequence[int],
    sequence_length: int,
) -> torch.Tensor:
    """Convert Isaac Lab term-major flat history to frame-major ``(B, T, D)``.

    Isaac Lab ``concatenate_terms=True`` + per-term ``flatten_history_dim`` yields::

        [term0_t0..tT | term1_t0..tT | ...]

    SONIC ``g1_dyn`` was trained on that flat vector. Perceptive encoder / adaptor
    skip need true frames::

        [frame_t0(all terms) | ... | frame_tT]
    """

    if flat.ndim != 2:
        raise ValueError(f"Expected flat proprio (B, T·D), got {tuple(flat.shape)}.")
    term_dims = [int(d) for d in term_dims]
    if not term_dims:
        raise ValueError("term_dims must be non-empty.")
    batch = flat.shape[0]
    per_frame = int(sum(term_dims))
    expected = sequence_length * per_frame
    if flat.shape[-1] != expected:
        raise ValueError(
            f"Proprio flat dim {flat.shape[-1]} != expected {expected} "
            f"(T={sequence_length}, term_dims={term_dims})."
        )
    pieces: list[torch.Tensor] = []
    offset = 0
    for dim in term_dims:
        width = sequence_length * dim
        pieces.append(flat[:, offset : offset + width].view(batch, sequence_length, dim))
        offset += width
    return torch.cat(pieces, dim=-1)


def reshape_proprio_sequence(
    proprio: torch.Tensor,
    sequence_length: int,
    proprio_dim: int,
    term_dims: Sequence[int] | None = None,
) -> torch.Tensor:
    """Restore proprioception to frame-major ``(B, T, D)`` for the perceptive encoder.

    When ``term_dims`` is provided, converts Isaac Lab **term-major** flat history
    into true temporal frames. Without ``term_dims``, falls back to a naive
    ``view(B, T, D)`` (only safe when the flat layout is already frame-major).
    """

    if proprio.ndim == 3:
        return proprio
    flat = proprio.reshape(proprio.shape[0], -1)
    if term_dims is not None:
        return term_major_flat_to_frame_major(flat, term_dims, sequence_length)
    if flat.shape[-1] != sequence_length * proprio_dim:
        raise ValueError(
            f"Proprio flat dim {flat.shape[-1]} != expected {sequence_length * proprio_dim}."
        )
    return flat.reshape(proprio.shape[0], sequence_length, proprio_dim)


def build_perceptive_obs_cfg(
    *,
    actor_obs_dim: int,
    height_map_shape: Sequence[int],
    proprio_seq_dim: int,
    sequence_length: int,
    motion_ref_dims: Mapping[str, Sequence[int]],
    motion_ref_names: Sequence[str] | None = None,
    sequence_center_index: int | None = None,
    perceptive_dim: int = 64,
    residual_scale: float = 0.1,
    proprio_term_dims: Sequence[int] | None = None,
    height_map_sequence_length: int | None = None,
    foothold_intent_dim: int = 0,
    foot_scan_dim: int = 0,
    foot_xy_dim: int = 0,
    control_intent_dim: int = 0,
    contact_event_dim: int = 0,
    adaptor_motion_ref_dim: int = 0,
    correction_descriptor_dim: int = 0,
    proprio_velocity_target_dim: int = 0,
    obs_groups: Mapping[str, str] | None = None,
) -> ConfigDict:
    """Build config consumed by Perceptive SONIC Teacher modules.

    ``sequence_length`` is the proprio / actor history length (SONIC T=10).
    ``height_map_sequence_length`` is independent (Teacher CNN uses current frame;
    default 1).

    ``sequence_center_index`` selects the current frame in proprio history
    ``(B, T, ...)`` (Isaac Lab: ``T-1`` is newest). Default ``T-1``.

    ``proprio_term_dims`` is the per-frame width of each Isaac Lab policy term in
    concatenation order (e.g. local_dir_hist: ang=3, jp=29, jv=29, act=29, grav=3).
    """

    motion_ref_names = list(motion_ref_names) if motion_ref_names is not None else list(motion_ref_dims.keys())
    missing_names = [n for n in motion_ref_names if n not in motion_ref_dims]
    if missing_names:
        raise KeyError(f"motion_ref_names missing from motion_ref_dims: {missing_names}")
    # Keep the full dim table (may include inactive encoder inputs for dual g1+smpl
    # construct). Env / flatten paths still iterate ``motion_ref_names`` only.
    motion_ref_dims_full = {key: tuple(int(v) for v in motion_ref_dims[key]) for key in motion_ref_dims}
    height_map_shape = tuple(int(v) for v in height_map_shape)
    sequence_length = int(sequence_length)
    if height_map_sequence_length is None:
        height_map_sequence_length = 1
    height_map_sequence_length = int(height_map_sequence_length)
    if sequence_center_index is None:
        center = sequence_length - 1
    else:
        center = int(sequence_center_index)
        if center < 0:
            center = sequence_length + center
        center = max(0, min(center, sequence_length - 1))
    height_center = max(0, height_map_sequence_length - 1)
    if proprio_term_dims is None:
        # Match PolicyCfg / sonic_release local_dir_hist term order.
        proprio_term_dims = (3, 29, 29, 29, 3)
    proprio_term_dims = tuple(int(d) for d in proprio_term_dims)
    if int(sum(proprio_term_dims)) != int(proprio_seq_dim):
        raise ValueError(
            f"sum(proprio_term_dims)={sum(proprio_term_dims)} != proprio_seq_dim={proprio_seq_dim}."
        )
    obs_groups = dict(obs_groups or {})
    return ConfigDict(
        {
            "actor_obs_dim": int(actor_obs_dim),
            "height_map_shape": height_map_shape,
            "height_map_sequence_length": height_map_sequence_length,
            "height_map_center_index": int(height_center),
            "proprio_seq_dim": int(proprio_seq_dim),
            "proprio_term_dims": proprio_term_dims,
            "sequence_length": sequence_length,
            "sequence_center_index": int(center),
            "motion_ref_dims": motion_ref_dims_full,
            "motion_ref_names": motion_ref_names,
            "perceptive_dim": int(perceptive_dim),
            "residual_scale": float(residual_scale),
            "foothold_intent_dim": int(foothold_intent_dim),
            "foot_scan_dim": int(foot_scan_dim),
            "foot_xy_dim": int(foot_xy_dim),
            "control_intent_dim": int(control_intent_dim),
            "contact_event_dim": int(contact_event_dim),
            "adaptor_motion_ref_dim": int(adaptor_motion_ref_dim),
            "correction_descriptor_dim": int(correction_descriptor_dim),
            "proprio_velocity_target_dim": int(proprio_velocity_target_dim),
            "obs_groups": obs_groups,
        }
    )


def resolve_perceptive_obs_cfg(policy_cfg: Mapping[str, Any], extras: Mapping[str, Any]) -> ConfigDict:
    """Infer perceptive observation dimensions from Isaac Lab grouped observations."""

    if str(policy_cfg.get("perceptive_obs_mode", "height")).lower() == "depth":
        # Avoid duplicating the Student's camera-history / tensor-layout logic.
        # Import locally to keep the base Teacher module dependency direction clean.
        from rsl_rl.modules.perceptive_sonic_student.utils import resolve_student_obs_cfg

        return resolve_student_obs_cfg(policy_cfg, extras)

    if "perceptive_obs_cfg" in policy_cfg and policy_cfg["perceptive_obs_cfg"] is not None:
        return to_config(policy_cfg["perceptive_obs_cfg"])

    obs_groups = {
        "actor_obs": "policy",
        "height_map": "teacher_perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
    }
    obs_groups.update(policy_cfg.get("perceptive_obs_groups") or {})

    grouped_obs = extras.get("observations", {})
    missing = [name for name in obs_groups.values() if name not in grouped_obs]
    if missing:
        raise ValueError(
            "Perceptive SONIC Teacher requires grouped observations in env extras. "
            f"Missing groups: {missing}. Available: {list(grouped_obs.keys())}"
        )

    actor_obs = grouped_obs[obs_groups["actor_obs"]]
    height_map = grouped_obs[obs_groups["height_map"]]
    proprio_seq = grouped_obs[obs_groups["proprio_seq"]]

    if height_map.ndim == 2:
        # Single-frame flat ``(B, N)`` — treat as T_h=1.
        height_map_sequence_length = 1
        height_map_shape = (int(height_map.shape[1]),)
    elif height_map.ndim == 3:
        height_map_sequence_length = int(height_map.shape[1])
        height_map_shape = (int(height_map.shape[2]),)
    else:
        raise ValueError(
            f"Expected teacher_perception shape (B, N) or (B, T, N), got {tuple(height_map.shape)}. "
            "Set ObservationGroupCfg.flatten_history_dim=False on TeacherPerceptionCfg."
        )

    if proprio_seq.ndim != 2:
        raise ValueError(f"Expected flat proprio_seq (B, T·D), got {tuple(proprio_seq.shape)}.")
    # Proprio / actor history length (SONIC T), independent of height-map T.
    proprio_term_dims = policy_cfg.get("proprio_term_dims") or (3, 29, 29, 29, 3)
    proprio_seq_dim = int(sum(int(d) for d in proprio_term_dims))
    if proprio_seq.shape[1] % proprio_seq_dim != 0:
        raise ValueError(
            f"Flat proprio_seq dim {proprio_seq.shape[1]} is not divisible by "
            f"per-frame dim {proprio_seq_dim}."
        )
    sequence_length = int(proprio_seq.shape[1] // proprio_seq_dim)

    # policy shares proprio layout: flat history (B, T·D) → single-frame actor dim D.
    if actor_obs.ndim == 2 and actor_obs.shape[-1] == sequence_length * proprio_seq_dim:
        actor_obs_dim = proprio_seq_dim
    else:
        actor_obs_dim = int(actor_obs.shape[-1])

    motion_ref_dims = policy_cfg.get("motion_ref_dims")
    motion_ref_names = policy_cfg.get("motion_ref_names")
    if not motion_ref_dims or not motion_ref_names:
        raise ValueError("policy.motion_ref_dims and policy.motion_ref_names are required.")

    foothold_intent_dim = 0
    foothold_group = obs_groups.get("foothold_intent")
    if foothold_group is not None:
        foothold_intent = grouped_obs[foothold_group]
        foothold_intent_dim = int(foothold_intent.reshape(foothold_intent.shape[0], -1).shape[-1])

    foot_scan_dim = 0
    velocity_group = obs_groups.get("proprio_velocity_target")
    velocity_dim = 0
    if velocity_group is not None:
        velocity_dim = int(grouped_obs[velocity_group].reshape(grouped_obs[velocity_group].shape[0], -1).shape[-1])
        if velocity_dim != 3:
            raise ValueError("proprio_velocity_target must contain body-frame vx, vy, vz")
    foot_scan_group = obs_groups.get("foot_scans")
    if foot_scan_group is not None:
        foot_scans = grouped_obs[foot_scan_group]
        foot_scan_dim = int(foot_scans.reshape(foot_scans.shape[0], -1).shape[-1])

    foot_xy_dim = 0
    foot_xy_group = obs_groups.get("foot_xy_scanner")
    if foot_xy_group is not None:
        foot_xy = grouped_obs[foot_xy_group]
        foot_xy_dim = int(foot_xy.reshape(foot_xy.shape[0], -1).shape[-1])

    control_intent_dim = 0
    control_intent_group = obs_groups.get("control_intent")
    if control_intent_group is not None:
        control_intent = grouped_obs[control_intent_group]
        control_intent_dim = int(control_intent.reshape(control_intent.shape[0], -1).shape[-1])

    contact_event_dim = 0
    contact_event_group = obs_groups.get("contact_event")
    if contact_event_group is not None:
        contact_event = grouped_obs[contact_event_group]
        contact_event_dim = int(contact_event.reshape(contact_event.shape[0], -1).shape[-1])

    correction_descriptor_dim = 0
    correction_group = obs_groups.get("correction_descriptor")
    if correction_group is not None:
        correction_descriptor = grouped_obs[correction_group]
        correction_descriptor_dim = int(
            correction_descriptor.reshape(correction_descriptor.shape[0], -1).shape[-1]
        )

    adaptor_motion_ref_dim = 0
    if bool(policy_cfg.get("intent_use_motion_ref", False)):
        adaptor_motion_ref_dim = int(
            sum(prod_dims(motion_ref_dims[name]) for name in motion_ref_names)
        )

    return build_perceptive_obs_cfg(
        actor_obs_dim=actor_obs_dim,
        height_map_shape=height_map_shape,
        proprio_seq_dim=proprio_seq_dim,
        sequence_length=sequence_length,
        motion_ref_dims=motion_ref_dims,
        motion_ref_names=motion_ref_names,
        sequence_center_index=policy_cfg.get("sequence_center_index"),
        perceptive_dim=policy_cfg.get("perceptive_dim", 64),
        residual_scale=policy_cfg.get("residual_scale", 0.1),
        proprio_term_dims=proprio_term_dims,
        height_map_sequence_length=height_map_sequence_length,
        foothold_intent_dim=foothold_intent_dim,
        foot_scan_dim=foot_scan_dim,
        foot_xy_dim=foot_xy_dim,
        control_intent_dim=control_intent_dim,
        contact_event_dim=contact_event_dim,
        adaptor_motion_ref_dim=adaptor_motion_ref_dim,
        correction_descriptor_dim=correction_descriptor_dim,
        proprio_velocity_target_dim=velocity_dim,
        obs_groups=obs_groups,
    )


def motion_ref_flat_dim(perceptive_obs_cfg: Mapping[str, Any]) -> int:
    """Flat dim of one-step tokenizer features."""

    cfg = to_config(perceptive_obs_cfg)
    return int(sum(prod_dims(cfg.motion_ref_dims[name]) for name in cfg.motion_ref_names))


def normalize_motion_ref_to_sonic_tokenizer(
    motion_ref: torch.Tensor,
    perceptive_obs_cfg: Mapping[str, Any],
) -> torch.Tensor:
    """Convert env ``motion_ref`` to SONIC tokenizer layout ``(B, 1, flat)``.

    Official ATM ``parse_tokenizer_obs`` expects **term-major** flat features::

        [command_multi_future_nonflat (F·58) | motion_anchor_ori_b_mf_nonflat (F·6)]

    Isaac Lab ``concatenate_terms=True`` with ``non_flatten=True`` instead yields
    **frame-major** ``(B, F, 58+6)``. This helper converts both layouts.
    """

    cfg = to_config(perceptive_obs_cfg)
    expected = motion_ref_flat_dim(cfg)
    names = list(cfg.motion_ref_names)
    dims = [tuple(cfg.motion_ref_dims[name]) for name in names]
    if not dims:
        raise ValueError("motion_ref_dims is empty.")
    num_frames = int(dims[0][0])
    if any(int(d[0]) != num_frames for d in dims):
        raise ValueError(f"Inconsistent motion_ref temporal dims: {dims}")
    per_frame = int(sum(int(d[-1]) for d in dims))

    # Already term-major flat: (B, flat) or (B, 1, flat) or (B, T, flat) with flat=expected.
    if motion_ref.ndim == 2 and motion_ref.shape[-1] == expected:
        return motion_ref.unsqueeze(1)
    if motion_ref.ndim == 3 and motion_ref.shape[-1] == expected:
        if motion_ref.shape[1] == 1:
            return motion_ref
        center = int(cfg.sequence_center_index)
        return motion_ref[:, center : center + 1]

    # Frame-major concat from Isaac Lab ObsManager: (B, F, sum_last).
    if motion_ref.ndim == 3 and motion_ref.shape[1] == num_frames and motion_ref.shape[-1] == per_frame:
        pieces: list[torch.Tensor] = []
        offset = 0
        batch = motion_ref.shape[0]
        for d in dims:
            width = int(d[-1])
            pieces.append(motion_ref[..., offset : offset + width].reshape(batch, -1))
            offset += width
        flat = torch.cat(pieces, dim=-1)
        if flat.shape[-1] != expected:
            raise ValueError(f"Normalized motion_ref dim {flat.shape[-1]} != expected {expected}.")
        return flat.unsqueeze(1)

    raise ValueError(
        f"Unsupported motion_ref shape {tuple(motion_ref.shape)}; "
        f"expected flat dim {expected} or frame-major ({num_frames}, {per_frame})."
    )


def assemble_perceptive_obs_dict(
    obs: torch.Tensor | Mapping[str, torch.Tensor],
    extras: Mapping[str, Any] | None,
    perceptive_obs_cfg: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Build the structured observation dict used by the Teacher actor module."""

    cfg = to_config(perceptive_obs_cfg)
    if isinstance(obs, Mapping):
        obs_dict = dict(obs)
    else:
        grouped_obs = (extras or {}).get("observations", {})
        obs_groups = {
            "actor_obs": "policy",
            "height_map": "teacher_perception",
            "proprio_seq": "proprio_seq",
            "motion_ref": "motion_ref",
        }
        obs_groups.update(cfg.get("obs_groups", {}) or {})
        obs_dict = {
            "actor_obs": grouped_obs.get(obs_groups["actor_obs"], obs),
            "height_map": grouped_obs[obs_groups["height_map"]],
            "proprio_seq": grouped_obs[obs_groups["proprio_seq"]],
            "motion_ref": grouped_obs[obs_groups["motion_ref"]],
        }
        if int(cfg.get("foothold_intent_dim", 0)) > 0:
            obs_dict["foothold_intent"] = grouped_obs[obs_groups.get("foothold_intent", "foothold_intent")]
        if int(cfg.get("foot_scan_dim", 0)) > 0:
            obs_dict["foot_scans"] = grouped_obs[obs_groups.get("foot_scans", "foot_scans")]
        if int(cfg.get("proprio_velocity_target_dim", 0)) > 0:
            obs_dict["proprio_velocity_target"] = grouped_obs[obs_groups["proprio_velocity_target"]]
        if int(cfg.get("foot_xy_dim", 0)) > 0:
            obs_dict["foot_xy_scanner"] = grouped_obs[
                obs_groups.get("foot_xy_scanner", "foot_xy_scanner")
            ]
        if int(cfg.get("control_intent_dim", 0)) > 0:
            obs_dict["control_intent"] = grouped_obs[obs_groups.get("control_intent", "control_intent")]
        if int(cfg.get("contact_event_dim", 0)) > 0:
            obs_dict["contact_event"] = grouped_obs[obs_groups.get("contact_event", "contact_event")]
        if int(cfg.get("correction_descriptor_dim", 0)) > 0:
            obs_dict["correction_descriptor"] = grouped_obs[
                obs_groups.get("correction_descriptor", "correction_descriptor")
            ]

    height_len = int(cfg.get("height_map_sequence_length", 1))
    height_map = reshape_height_map_sequence(
        obs_dict["height_map"], cfg.height_map_shape, height_len
    )
    # Isaac Lab policy history is term-major flat. Keep it for frozen SONIC decode,
    # and convert to frame-major ``(B, T, D)`` for the Adaptor proprio skip.
    proprio_flat = obs_dict.get("proprio_flat", obs_dict["proprio_seq"])
    if proprio_flat.ndim != 2:
        proprio_flat = proprio_flat.reshape(proprio_flat.shape[0], -1)
    term_dims = cfg.get("proprio_term_dims", None)
    proprio_seq = reshape_proprio_sequence(
        proprio_flat,
        cfg.sequence_length,
        cfg.proprio_seq_dim,
        term_dims=term_dims,
    )

    # Rollout storage keeps a single-frame ``actor_obs`` of dim ``D``. Encode only
    # needs batch/seq shape from this tensor; decode uses term-major ``proprio_flat``.
    actor_obs = obs_dict["actor_obs"]
    if actor_obs.ndim != 2:
        actor_obs = actor_obs.reshape(actor_obs.shape[0], -1)
    expected_hist = cfg.sequence_length * cfg.actor_obs_dim
    if actor_obs.shape[-1] == expected_hist:
        actor_obs = actor_obs[:, : cfg.actor_obs_dim].unsqueeze(1)
    elif actor_obs.shape[-1] == cfg.actor_obs_dim:
        actor_obs = actor_obs.unsqueeze(1)
    else:
        raise ValueError(
            f"Unsupported actor_obs shape {tuple(actor_obs.shape)}; "
            f"expected (B, {cfg.actor_obs_dim}) or (B, {expected_hist})."
        )

    motion_ref = obs_dict.get("motion_ref", obs_dict.get("tokenizer"))
    if motion_ref is None:
        raise KeyError("Perceptive observations require 'motion_ref'.")
    motion_ref = normalize_motion_ref_to_sonic_tokenizer(motion_ref, cfg)

    foothold_intent_dim = int(cfg.get("foothold_intent_dim", 0))
    foothold_intent = obs_dict.get("foothold_intent")
    if foothold_intent_dim > 0:
        if foothold_intent is None:
            raise KeyError("Perceptive observations require 'foothold_intent'.")
        foothold_intent = foothold_intent.reshape(foothold_intent.shape[0], -1)
        if foothold_intent.shape[-1] != foothold_intent_dim:
            raise ValueError(
                f"Foothold intent dim {foothold_intent.shape[-1]} != expected {foothold_intent_dim}."
            )

    foot_scan_dim = int(cfg.get("foot_scan_dim", 0))
    foot_scans = obs_dict.get("foot_scans")
    if foot_scan_dim > 0:
        if foot_scans is None:
            raise KeyError("Perceptive observations require 'foot_scans'.")
        foot_scans = foot_scans.reshape(foot_scans.shape[0], -1)
        if foot_scans.shape[-1] != foot_scan_dim:
            raise ValueError(
                f"Foot scan dim {foot_scans.shape[-1]} != expected {foot_scan_dim}."
            )

    foot_xy_dim = int(cfg.get("foot_xy_dim", 0))
    foot_xy_scanner = obs_dict.get("foot_xy_scanner")
    if foot_xy_dim > 0:
        if foot_xy_scanner is None:
            raise KeyError("Perceptive observations require 'foot_xy_scanner'.")
        # Keep (B,T,7) when possible so the dual-query encoder sees time explicitly.
        # Layout: [Lx,Ly,Rx,Ry,vx,vy,wz].
        if foot_xy_scanner.ndim == 3 and foot_xy_scanner.shape[-1] == 7:
            pass
        else:
            foot_xy_scanner = foot_xy_scanner.reshape(foot_xy_scanner.shape[0], -1)
            if foot_xy_scanner.shape[-1] != foot_xy_dim:
                raise ValueError(
                    f"Foot XY dim {foot_xy_scanner.shape[-1]} != expected {foot_xy_dim}."
                )

    control_intent_dim = int(cfg.get("control_intent_dim", 0))
    control_intent = obs_dict.get("control_intent")
    if control_intent_dim > 0:
        if control_intent is None:
            raise KeyError("Hierarchical observations require 'control_intent'.")
        control_intent = control_intent.reshape(control_intent.shape[0], -1)
        if control_intent.shape[-1] != control_intent_dim:
            raise ValueError(
                f"Control intent dim {control_intent.shape[-1]} != expected {control_intent_dim}."
            )

    contact_event_dim = int(cfg.get("contact_event_dim", 0))
    contact_event = obs_dict.get("contact_event")
    if contact_event_dim > 0:
        if contact_event is None:
            raise KeyError("Perceptive observations require 'contact_event'.")
        contact_event = contact_event.reshape(contact_event.shape[0], -1)
        if contact_event.shape[-1] != contact_event_dim:
            raise ValueError(
                f"contact_event dim {contact_event.shape[-1]} != expected {contact_event_dim}."
            )

    correction_descriptor_dim = int(cfg.get("correction_descriptor_dim", 0))
    correction_descriptor = obs_dict.get("correction_descriptor")
    if correction_descriptor_dim > 0:
        if correction_descriptor is None:
            raise KeyError("Perceptive observations require 'correction_descriptor'.")
        correction_descriptor = correction_descriptor.reshape(
            correction_descriptor.shape[0], -1
        )
        if correction_descriptor.shape[-1] != correction_descriptor_dim:
            raise ValueError(
                f"correction_descriptor dim {correction_descriptor.shape[-1]} != "
                f"expected {correction_descriptor_dim}."
            )

    output = {
        "actor_obs": actor_obs,
        "height_map": height_map,
        "proprio_seq": proprio_seq,
        "proprio_flat": proprio_flat,
        "tokenizer": motion_ref,
    }
    if foothold_intent_dim > 0:
        output["foothold_intent"] = foothold_intent
    if foot_scan_dim > 0:
        output["foot_scans"] = foot_scans
    if int(cfg.get("proprio_velocity_target_dim", 0)) > 0:
        output["proprio_velocity_target"] = _velocity_target(obs_dict, cfg)
    if foot_xy_dim > 0:
        output["foot_xy_scanner"] = foot_xy_scanner
    if control_intent_dim > 0:
        output["control_intent"] = control_intent
    if contact_event_dim > 0:
        output["contact_event"] = contact_event
    if correction_descriptor_dim > 0:
        output["correction_descriptor"] = correction_descriptor
    return output

def perceptive_obs_flat_dim(perceptive_obs_cfg: Mapping[str, Any]) -> int:
    """Flat observation dimension used by rollout storage."""

    cfg = to_config(perceptive_obs_cfg)
    height_len = int(cfg.get("height_map_sequence_length", 1))
    height_dim = height_len * prod_dims(cfg.height_map_shape)
    proprio_dim = cfg.sequence_length * cfg.proprio_seq_dim
    foothold_dim = int(cfg.get("foothold_intent_dim", 0))
    foot_scan_dim = int(cfg.get("foot_scan_dim", 0))
    foot_xy_dim = int(cfg.get("foot_xy_dim", 0))
    control_intent_dim = int(cfg.get("control_intent_dim", 0))
    contact_event_dim = int(cfg.get("contact_event_dim", 0))
    correction_descriptor_dim = int(cfg.get("correction_descriptor_dim", 0))
    return int(
        cfg.actor_obs_dim
        + height_dim
        + proprio_dim
        + foot_scan_dim
        + foot_xy_dim
        + control_intent_dim
        + foothold_dim
        + contact_event_dim
        + correction_descriptor_dim
        + int(cfg.get("proprio_velocity_target_dim", 0))
        + motion_ref_flat_dim(cfg)
    )


def build_perceptive_env_config(perceptive_obs_cfg: Mapping[str, Any], num_actions: int):
    """Build env config for the frozen SONIC submodule.

    Official SONIC ``g1_dyn`` proprioception is flattened actor history ``T · D``.
    """

    cfg = to_config(perceptive_obs_cfg)
    names = list(cfg.motion_ref_names)
    # Full dim table may include inactive encoder inputs (dual g1+smpl construct).
    all_dims = {key: tuple(int(v) for v in cfg.motion_ref_dims[key]) for key in cfg.motion_ref_dims}
    missing = [n for n in names if n not in all_dims]
    if missing:
        raise KeyError(f"motion_ref_names missing from motion_ref_dims: {missing}")
    active_dims = {name: all_dims[name] for name in names}
    tokenizer_dim = sum(prod_dims(active_dims[name]) for name in names)
    sonic_actor_obs_dim = int(cfg.sequence_length) * int(cfg.actor_obs_dim)
    return to_config(
        {
            "robot": {
                "actions_dim": num_actions,
                "algo_obs_dim_dict": {
                    "actor_obs": sonic_actor_obs_dim,
                    "tokenizer": tokenizer_dim,
                },
            },
            "obs": {
                "group_obs_dims": {"tokenizer": all_dims},
                "group_obs_names": {"tokenizer": names},
            },
        }
    )


def flatten_perceptive_obs(obs_dict: Mapping[str, torch.Tensor], perceptive_obs_cfg: Mapping[str, Any]) -> torch.Tensor:
    """Flatten structured perceptive observations for rollout storage."""

    cfg = to_config(perceptive_obs_cfg)
    if "tokenizer" not in obs_dict:
        obs_dict = assemble_perceptive_obs_dict(obs_dict, None, cfg)

    height_len = int(cfg.get("height_map_sequence_length", 1))
    height_map = reshape_height_map_sequence(
        obs_dict["height_map"], cfg.height_map_shape, height_len
    )
    # Storage must keep Isaac Lab **term-major** flat for frozen SONIC decode.
    if "proprio_flat" in obs_dict:
        proprio_flat = obs_dict["proprio_flat"].reshape(obs_dict["proprio_flat"].shape[0], -1)
    else:
        proprio_flat = obs_dict["proprio_seq"].reshape(obs_dict["proprio_seq"].shape[0], -1)
    expected_proprio = cfg.sequence_length * cfg.proprio_seq_dim
    if proprio_flat.shape[-1] != expected_proprio:
        raise ValueError(
            f"Flattened proprio dim {proprio_flat.shape[-1]} != expected {expected_proprio}."
        )
    actor_obs = obs_dict["actor_obs"].reshape(obs_dict["actor_obs"].shape[0], -1)
    motion_ref = obs_dict["tokenizer"].reshape(obs_dict["tokenizer"].shape[0], -1)
    foothold_dim = int(cfg.get("foothold_intent_dim", 0))
    foothold_intent = obs_dict.get("foothold_intent")
    if foothold_dim > 0:
        if foothold_intent is None:
            raise KeyError("Flattening R3c observations requires 'foothold_intent'.")
        foothold_intent = foothold_intent.reshape(foothold_intent.shape[0], -1)
        if foothold_intent.shape[-1] != foothold_dim:
            raise ValueError(
                f"Flattened foothold intent dim {foothold_intent.shape[-1]} != expected {foothold_dim}."
            )
    foot_scan_dim = int(cfg.get("foot_scan_dim", 0))
    foot_scans = obs_dict.get("foot_scans")
    if foot_scan_dim > 0:
        if foot_scans is None:
            raise KeyError("Flattening R3d observations requires 'foot_scans'.")
        foot_scans = foot_scans.reshape(foot_scans.shape[0], -1)
        if foot_scans.shape[-1] != foot_scan_dim:
            raise ValueError(
                f"Flattened foot scan dim {foot_scans.shape[-1]} != expected {foot_scan_dim}."
            )
    foot_xy_dim = int(cfg.get("foot_xy_dim", 0))
    foot_xy_scanner = obs_dict.get("foot_xy_scanner")
    if foot_xy_dim > 0:
        if foot_xy_scanner is None:
            raise KeyError("Flattening FootQ observations requires 'foot_xy_scanner'.")
        foot_xy_scanner = foot_xy_scanner.reshape(foot_xy_scanner.shape[0], -1)
        if foot_xy_scanner.shape[-1] != foot_xy_dim:
            raise ValueError(
                f"Flattened foot_xy_scanner dim {foot_xy_scanner.shape[-1]} != "
                f"expected {foot_xy_dim}."
            )
    control_intent_dim = int(cfg.get("control_intent_dim", 0))
    control_intent = obs_dict.get("control_intent")
    if control_intent_dim > 0:
        if control_intent is None:
            raise KeyError("Flattening hierarchical observations requires 'control_intent'.")
        control_intent = control_intent.reshape(control_intent.shape[0], -1)
        if control_intent.shape[-1] != control_intent_dim:
            raise ValueError(
                f"Flattened control intent dim {control_intent.shape[-1]} != expected {control_intent_dim}."
            )
    contact_event_dim = int(cfg.get("contact_event_dim", 0))
    contact_event = obs_dict.get("contact_event")
    if contact_event_dim > 0:
        if contact_event is None:
            raise KeyError("Flattening V7 observations requires 'contact_event'.")
        contact_event = contact_event.reshape(contact_event.shape[0], -1)
        if contact_event.shape[-1] != contact_event_dim:
            raise ValueError(
                f"Flattened contact_event dim {contact_event.shape[-1]} != expected {contact_event_dim}."
            )
    correction_descriptor_dim = int(cfg.get("correction_descriptor_dim", 0))
    correction_descriptor = obs_dict.get("correction_descriptor")
    if correction_descriptor_dim > 0:
        if correction_descriptor is None:
            raise KeyError("Flattening requires 'correction_descriptor'.")
        correction_descriptor = correction_descriptor.reshape(
            correction_descriptor.shape[0], -1
        )
        if correction_descriptor.shape[-1] != correction_descriptor_dim:
            raise ValueError(
                f"Flattened correction_descriptor dim {correction_descriptor.shape[-1]} != "
                f"expected {correction_descriptor_dim}."
            )
    if actor_obs.shape[-1] != cfg.actor_obs_dim:
        raise ValueError(
            f"Flattened actor_obs dim {actor_obs.shape[-1]} != expected {cfg.actor_obs_dim}."
        )
    if motion_ref.shape[-1] != motion_ref_flat_dim(cfg):
        raise ValueError(
            f"Flattened motion_ref dim {motion_ref.shape[-1]} != expected {motion_ref_flat_dim(cfg)}."
        )
    pieces = [actor_obs, flatten_height_map_sequence(height_map), proprio_flat]
    if foot_scan_dim > 0:
        pieces.append(foot_scans)
    if foot_xy_dim > 0:
        pieces.append(foot_xy_scanner)
    if control_intent_dim > 0:
        pieces.append(control_intent)
    if foothold_dim > 0:
        pieces.append(foothold_intent)
    if contact_event_dim > 0:
        pieces.append(contact_event)
    if correction_descriptor_dim > 0:
        pieces.append(correction_descriptor)
    pieces.append(motion_ref)
    if int(cfg.get("proprio_velocity_target_dim", 0)) > 0:
        pieces.append(_velocity_target(obs_dict, cfg))
    return torch.cat(pieces, dim=-1)


def unflatten_perceptive_obs(flat_obs: torch.Tensor, perceptive_obs_cfg: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Restore structured perceptive observations from rollout storage tensors."""

    cfg = to_config(perceptive_obs_cfg)
    offset = 0
    actor_obs = flat_obs[:, offset : offset + cfg.actor_obs_dim]
    offset += cfg.actor_obs_dim

    height_len = int(cfg.get("height_map_sequence_length", 1))
    height_dim = height_len * prod_dims(cfg.height_map_shape)
    height_map = flat_obs[:, offset : offset + height_dim]
    offset += height_dim

    proprio_dim = cfg.sequence_length * cfg.proprio_seq_dim
    proprio_flat = flat_obs[:, offset : offset + proprio_dim]
    offset += proprio_dim

    foot_scan_dim = int(cfg.get("foot_scan_dim", 0))
    foot_scans = flat_obs[:, offset : offset + foot_scan_dim]
    offset += foot_scan_dim

    foot_xy_dim = int(cfg.get("foot_xy_dim", 0))
    foot_xy_scanner = flat_obs[:, offset : offset + foot_xy_dim]
    offset += foot_xy_dim

    control_intent_dim = int(cfg.get("control_intent_dim", 0))
    control_intent = flat_obs[:, offset : offset + control_intent_dim]
    offset += control_intent_dim

    foothold_dim = int(cfg.get("foothold_intent_dim", 0))
    foothold_intent = flat_obs[:, offset : offset + foothold_dim]
    offset += foothold_dim

    contact_event_dim = int(cfg.get("contact_event_dim", 0))
    contact_event = flat_obs[:, offset : offset + contact_event_dim]
    offset += contact_event_dim

    correction_descriptor_dim = int(cfg.get("correction_descriptor_dim", 0))
    correction_descriptor = flat_obs[:, offset : offset + correction_descriptor_dim]
    offset += correction_descriptor_dim

    motion_ref_dim = motion_ref_flat_dim(cfg)
    motion_ref = flat_obs[:, offset : offset + motion_ref_dim]
    velocity_start = offset + motion_ref_dim

    term_dims = cfg.get("proprio_term_dims", None)
    proprio_seq = reshape_proprio_sequence(
        proprio_flat,
        cfg.sequence_length,
        cfg.proprio_seq_dim,
        term_dims=term_dims,
    )
    output = {
        "actor_obs": actor_obs.unsqueeze(1),
        "height_map": reshape_height_map_sequence(height_map, cfg.height_map_shape, height_len),
        "proprio_seq": proprio_seq,
        "proprio_flat": proprio_flat,
        "tokenizer": motion_ref.unsqueeze(1),
    }
    if foothold_dim > 0:
        output["foothold_intent"] = foothold_intent
    if foot_scan_dim > 0:
        output["foot_scans"] = foot_scans
    if foot_xy_dim > 0:
        # Restore (B, T, 7) when dim matches FootQ hist so the dual-query
        # encoder sees time explicitly (same contract as assemble_*).
        seq_len = int(cfg.sequence_length)
        if foot_xy_dim == seq_len * 7:
            output["foot_xy_scanner"] = foot_xy_scanner.reshape(-1, seq_len, 7)
        else:
            output["foot_xy_scanner"] = foot_xy_scanner
    if control_intent_dim > 0:
        output["control_intent"] = control_intent
    if contact_event_dim > 0:
        output["contact_event"] = contact_event
    if correction_descriptor_dim > 0:
        output["correction_descriptor"] = correction_descriptor
    if int(cfg.get("proprio_velocity_target_dim", 0)) > 0:
        output["proprio_velocity_target"] = flat_obs[:, velocity_start : velocity_start + 3]
    return output


def _velocity_target(obs_dict, cfg):
    """Privileged rollout-only label; actor branches never consume this key."""
    value = obs_dict.get("proprio_velocity_target")
    if value is None:
        raise KeyError("Missing privileged proprio_velocity_target")
    value = value.reshape(value.shape[0], -1)
    if value.shape[-1] != 3 or int(cfg.proprio_velocity_target_dim) != 3:
        raise ValueError("proprio_velocity_target must have three body-frame components")
    return value
