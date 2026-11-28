# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""G1 joint-order helpers for reduced-dim Δa (scatter into full env action).

Isaac Lab ``JointPositionAction(joint_names=[".*"], preserve_order=False)`` and
the SONIC decoder use articulation order.  That order is *not* Unitree SDK /
MuJoCo deploy order; confusing the two silently applies per-joint std, masks and
regularizers to the wrong semantic joints.

Presets:
  * ``all`` — full 29-DoF residual
  * ``legs_waist`` — 15 DoF; arms/wrists fixed to ``a_SONIC`` (Δa≡0)
  * ``legs`` — 12 DoF; waist+arms fixed to ``a_SONIC``
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

# Unitree SDK / MuJoCo order, used only as the source naming table.
G1_29DOF_SDK_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Isaac articulation index -> SDK index (GEAR-SONIC
# ``G1_MUJOCO_TO_ISAACLAB_DOF`` used as ``isaac = mujoco[..., mapping]``).
G1_29DOF_ACTION_TO_SDK_INDEX: tuple[int, ...] = (
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
)

# Canonical order for policy outputs, env actions and Δa dimensions.
G1_29DOF_JOINT_ORDER: tuple[str, ...] = tuple(
    G1_29DOF_SDK_JOINT_ORDER[i] for i in G1_29DOF_ACTION_TO_SDK_INDEX
)

_ARM_TOKENS = ("shoulder", "elbow", "wrist")


def is_leg_joint(name: str) -> bool:
    return any(tok in name for tok in ("hip", "knee", "ankle"))


def is_waist_joint(name: str) -> bool:
    return "waist" in name


def is_arm_joint(name: str) -> bool:
    return any(tok in name for tok in _ARM_TOKENS)


def is_upper_waist_joint(name: str) -> bool:
    """Waist ∪ shoulder/elbow/wrist (excludes hip/knee/ankle)."""
    return is_waist_joint(name) or is_arm_joint(name)


def resolve_upper_waist_active_indices(
    active_joint_names: Sequence[str],
) -> list[int]:
    """Indices into *active* Δa dims for waist + upper-body joints.

    ``active_joint_names`` must already be the policy residual axis (same order
    as ``last["delta_h"]`` / ``delta_a_active_joint_names``), which is
    canonicalized to Isaac articulation ``G1_29DOF_JOINT_ORDER`` — not SDK order.
    """
    return [
        i
        for i, name in enumerate(active_joint_names)
        if is_upper_waist_joint(str(name))
    ]


def joint_names_for_group(group: str, joint_order: Sequence[str] = G1_29DOF_JOINT_ORDER) -> list[str]:
    """Return ordered joint names for a named Δa preset."""
    key = str(group).strip().lower()
    order = list(joint_order)
    if key in ("all", "full", "g1_29"):
        return order
    if key in ("legs_waist", "leg_waist", "no_arms", "noarms"):
        return [n for n in order if not is_arm_joint(n)]
    if key in ("legs_waist_rp", "legs_waist_roll_pitch", "legs_waist_rollpitch"):
        return legs_waist_roll_pitch_joint_names(order)
    if key in ("legs", "leg_only", "legs_only"):
        return [n for n in order if is_leg_joint(n)]
    raise ValueError(
        f"Unknown delta_a_joint_group={group!r}; expected all|legs_waist|legs_waist_rp|legs"
    )


def legs_waist_roll_pitch_joint_names(
    joint_order: Sequence[str] = G1_29DOF_JOINT_ORDER,
) -> list[str]:
    """12 leg + ``waist_roll`` + ``waist_pitch`` (no yaw)."""
    return [
        n
        for n in joint_names_for_group("legs_waist", joint_order)
        if "waist_yaw" not in n
    ]


def resolve_delta_a_active_joints(
    *,
    joint_order: Sequence[str] = G1_29DOF_JOINT_ORDER,
    joint_group: str | None = None,
    active_joint_names: Sequence[str] | None = None,
    num_joint_actions: int | None = None,
) -> tuple[list[int], list[str]]:
    """Resolve active residual indices + names in ``joint_order``.

    ``active_joint_names`` wins over ``joint_group``. Empty / ``None`` group
    defaults to all joints in ``joint_order``.
    """
    order = list(joint_order)
    if num_joint_actions is not None and int(num_joint_actions) != len(order):
        raise ValueError(
            f"num_joint_actions={num_joint_actions} != len(joint_order)={len(order)}"
        )
    name_to_idx = {name: i for i, name in enumerate(order)}
    if active_joint_names is not None:
        names = [str(n) for n in active_joint_names]
    else:
        names = joint_names_for_group(joint_group or "all", order)

    if not names:
        raise ValueError("delta_a active joint list is empty")

    missing = [n for n in names if n not in name_to_idx]
    if missing:
        raise ValueError(
            "delta_a_active_joint_names not in G1 joint order: "
            + ", ".join(missing)
        )

    # Preserve caller list order but require uniqueness.
    seen: set[str] = set()
    ordered_names: list[str] = []
    for name in names:
        if name in seen:
            raise ValueError(f"duplicate delta_a joint name: {name}")
        seen.add(name)
        ordered_names.append(name)

    # Canonicalize to joint_order index order so scatter/logging stay sorted.
    ordered_names.sort(key=lambda n: name_to_idx[n])
    indices = [name_to_idx[n] for n in ordered_names]
    return indices, ordered_names


def resolve_delta_a_policy_dim(
    joint_dim: int,
    *,
    joint_group: str | None = None,
    active_joint_names: Sequence[str] | None = None,
    joint_order: Sequence[str] = G1_29DOF_JOINT_ORDER,
) -> int:
    """PPO Δa dim after optional arm/waist lock."""
    if joint_dim != len(joint_order):
        # Non-G1 layouts: only explicit name lists are supported.
        if active_joint_names is not None:
            return len(list(active_joint_names))
        if joint_group in (None, "", "all", "full", "g1_29"):
            return int(joint_dim)
        raise ValueError(
            f"delta_a_joint_group={joint_group!r} requires len(joint_order)="
            f"{len(joint_order)} to match joint_dim={joint_dim}"
        )
    indices, _ = resolve_delta_a_active_joints(
        joint_order=joint_order,
        joint_group=joint_group,
        active_joint_names=active_joint_names,
        num_joint_actions=joint_dim,
    )
    return len(indices)


def residual_magnitude_dim_weights(
    *,
    leg_scale: float = 0.25,
    other_scale: float = 1.0,
    joint_order: Sequence[str] = G1_29DOF_JOINT_ORDER,
    joint_group: str | None = None,
    active_joint_names: Sequence[str] | None = None,
) -> list[float]:
    """Per-active-dim scales for weighted ``residual_magnitude`` (Δa).

    Legs (hip/knee/ankle) get ``leg_scale``; waist + arms get ``other_scale``.
    Length matches the active residual dim after optional joint locking.
    """
    _, names = resolve_delta_a_active_joints(
        joint_order=joint_order,
        joint_group=joint_group,
        active_joint_names=active_joint_names,
        num_joint_actions=len(list(joint_order)),
    )
    return [
        float(leg_scale) if is_leg_joint(name) else float(other_scale) for name in names
    ]


def scatter_delta_a(
    delta_active: torch.Tensor,
    active_indices: torch.Tensor,
    joint_dim: int,
) -> torch.Tensor:
    """Map ``(B, K)`` active residual into ``(B, J)`` with zeros elsewhere."""
    if delta_active.ndim != 2:
        raise ValueError(f"delta_active must be (B, K), got {tuple(delta_active.shape)}")
    if active_indices.ndim != 1:
        raise ValueError(f"active_indices must be (K,), got {tuple(active_indices.shape)}")
    if delta_active.shape[-1] != active_indices.numel():
        raise ValueError(
            f"Δa active dim {delta_active.shape[-1]} != "
            f"len(active_indices)={active_indices.numel()}"
        )
    out = delta_active.new_zeros(delta_active.shape[0], int(joint_dim))
    out[:, active_indices.long()] = delta_active
    return out
