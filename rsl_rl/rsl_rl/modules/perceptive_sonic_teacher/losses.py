# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Auxiliary residual losses for Perceptive SONIC Teacher (doc §14).

These operate on tensors only. Env-side terrain sensing stays outside rsl-rl;
the runner computes soft ``flat_mask = 1 − u`` from the shared local height-Δh
gate (same ``u`` as lower-body tracking) and passes it into the algorithm.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

LossFn = Callable[[Mapping[str, Any], Mapping[str, Any] | None], torch.Tensor]


def _per_sample_l2_sq(x: torch.Tensor) -> torch.Tensor:
    """``||x||_2^2`` per batch element → shape ``(B,)``."""
    return x.reshape(x.shape[0], -1).pow(2).sum(dim=-1)


def _mean_masked(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean of ``values`` (B,), optionally weighted by ``mask`` (B,) or (B, 1)."""
    if mask is None:
        return values.mean()
    w = mask.reshape(-1).float()
    denom = w.sum().clamp(min=1.0)
    return (values * w).sum() / denom


def height_scan_variance(height_scan: torch.Tensor) -> torch.Tensor:
    """Per-env variance over all non-batch dims of a height scan.

    Parameters
    ----------
    height_scan:
        ``(B, ...)`` height values (single frame or flattened spatial map).

    Returns
    -------
    ``(B,)`` variance (population, ``unbiased=False``).
    """
    flat = height_scan.reshape(height_scan.shape[0], -1)
    return flat.var(dim=-1, unbiased=False)


def latest_height_scan_frame(
    height_map: torch.Tensor,
    center_index: int | None = None,
) -> torch.Tensor:
    """Select the current height-scan frame from a history tensor.

    Accepts ``(B, T, ...)`` (uses ``center_index`` or last frame) or ``(B, ...)``.
    """
    if height_map.ndim >= 3:
        idx = int(center_index) if center_index is not None else int(height_map.shape[1] - 1)
        idx = max(0, min(idx, height_map.shape[1] - 1))
        return height_map[:, idx]
    return height_map


# Matches ``PerceptiveSonicSceneCfg.height_scanner`` RayCaster XY offset
# (torso +0.25 m forward). Gate crops are robot-local, so this shift is
# compensated inside ``height_grid_robot_local_crop_mask``.
HEIGHT_SCANNER_ORIGIN_XY: tuple[float, float] = (0.25, 0.0)
HEIGHT_SCANNER_FULL_SIZE_XY: tuple[float, float] = (1.5, 1.5)
HEIGHT_SCANNER_RESOLUTION: float = 0.1


def height_scanner_grid_xy(
    *,
    full_size: tuple[float, float] = HEIGHT_SCANNER_FULL_SIZE_XY,
    resolution: float = HEIGHT_SCANNER_RESOLUTION,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Isaac Lab ``GridPattern`` scanner-frame meshgrids ``(ny, nx)``.

    Matches ``height_grid_robot_local_crop_mask``: ``ordering=\"xy\"``, span
    ``[-size/2, size/2]`` in the **height-scanner** frame (not robot frame).
    """
    x = torch.arange(
        -float(full_size[0]) / 2.0,
        float(full_size[0]) / 2.0 + 1.0e-9,
        float(resolution),
        device=device,
    )
    y = torch.arange(
        -float(full_size[1]) / 2.0,
        float(full_size[1]) / 2.0 + 1.0e-9,
        float(resolution),
        device=device,
    )
    return torch.meshgrid(x, y, indexing="xy")


def height_token_scanner_xy(
    *,
    full_size: tuple[float, float] = HEIGHT_SCANNER_FULL_SIZE_XY,
    resolution: float = HEIGHT_SCANNER_RESOLUTION,
    token_grid: tuple[int, int] = (4, 4),
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Mean **scanner-frame** ``(x, y)`` for each AdaptiveAvgPool token cell.

    Returns ``(num_tokens, 2)`` in the same flatten order as
    ``feat.view(B, C, Th*Tw).transpose(1, 2)`` after pool to ``token_grid``.
    """
    grid_x, grid_y = height_scanner_grid_xy(
        full_size=full_size, resolution=resolution, device=device
    )
    # meshgrid indexing='xy' → shapes (ny, nx); CNN maps H←ny, W←nx.
    ny, nx = int(grid_x.shape[0]), int(grid_x.shape[1])
    th, tw = int(token_grid[0]), int(token_grid[1])
    if ny % th != 0 or nx % tw != 0:
        raise ValueError(
            f"Grid {ny}x{nx} is not divisible by token_grid {th}x{tw} for exact pool PE."
        )
    bh, bw = ny // th, nx // tw
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for i in range(th):
        for j in range(tw):
            xs.append(grid_x[i * bh : (i + 1) * bh, j * bw : (j + 1) * bw].mean())
            ys.append(grid_y[i * bh : (i + 1) * bh, j * bw : (j + 1) * bw].mean())
    return torch.stack([torch.stack(xs), torch.stack(ys)], dim=-1)


def height_token_robot_xy(
    *,
    full_size: tuple[float, float] = HEIGHT_SCANNER_FULL_SIZE_XY,
    resolution: float = HEIGHT_SCANNER_RESOLUTION,
    token_grid: tuple[int, int] = (4, 4),
    scanner_origin_xy: tuple[float, float] = HEIGHT_SCANNER_ORIGIN_XY,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Mean **robot / torso-yaw** ``(x, y)`` for each pooled height token.

    ``x_robot = x_scanner + origin_x`` (default origin ``(+0.25, 0)``), so the
    default map spans roughly ``x ∈ [-0.50, 1.0]``, ``y ∈ [-0.75, 0.75]``.
    """
    xy = height_token_scanner_xy(
        full_size=full_size,
        resolution=resolution,
        token_grid=token_grid,
        device=device,
    )
    origin = torch.tensor(
        [float(scanner_origin_xy[0]), float(scanner_origin_xy[1])],
        dtype=xy.dtype,
        device=xy.device,
    )
    return xy + origin


def height_grid_robot_local_crop_mask(
    *,
    full_size: tuple[float, float] = (1.5, 1.5),
    crop_size: tuple[float, float] = (0.6, 0.5),
    resolution: float = 0.1,
    scanner_origin_xy: tuple[float, float] = HEIGHT_SCANNER_ORIGIN_XY,
    crop_x_back: float | None = None,
    crop_x_front: float | None = None,
    crop_y_half_width: float | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Boolean ray mask for a **robot-local** crop of an Isaac Lab ``GridPattern``.

    Grid points live in the scanner frame (``ordering=\"xy\"``, span
    ``[-size/2, size/2]``).  The scanner sits at ``scanner_origin_xy`` in the
    robot/yaw frame (default ``(+0.25, 0)``), so robot-frame coordinates are::

        x_robot = x_scanner + scanner_origin_xy[0]
        y_robot = y_scanner + scanner_origin_xy[1]

    By default the crop keeps ``|x_robot| ≤ crop_size[0]/2`` and
    ``|y_robot| ≤ crop_size[1]/2`` so the window is centred on the robot, not
    on the forward-biased scanner.  A caller may instead supply the explicit
    robot-local asymmetric bounds ``crop_x_back/front`` and
    ``crop_y_half_width``.  This is used by PosTrack R1 to privilege the
    terrain ahead of the feet without widening the lateral field.
    """
    grid_x, grid_y = height_scanner_grid_xy(
        full_size=full_size, resolution=resolution, device=device
    )
    ox = float(scanner_origin_xy[0])
    oy = float(scanner_origin_xy[1])
    x_robot = grid_x + ox
    y_robot = grid_y + oy
    back = 0.5 * float(crop_size[0]) if crop_x_back is None else float(crop_x_back)
    front = 0.5 * float(crop_size[0]) if crop_x_front is None else float(crop_x_front)
    half_y = 0.5 * float(crop_size[1]) if crop_y_half_width is None else float(crop_y_half_width)
    if back < 0.0 or front < 0.0 or half_y <= 0.0:
        raise ValueError("crop_x_back/front must be non-negative and crop_y_half_width positive")
    return (
        (x_robot >= -back - 1.0e-9)
        & (x_robot <= front + 1.0e-9)
        & (y_robot.abs() <= half_y + 1.0e-9)
    ).reshape(-1)


# Back-compat alias used by older call sites / tests.
def height_grid_center_crop_mask(**kwargs) -> torch.Tensor:
    return height_grid_robot_local_crop_mask(**kwargs)


def crop_height_scan_center(
    height_scan: torch.Tensor,
    *,
    full_size: tuple[float, float] = (1.5, 1.5),
    crop_size: tuple[float, float] = (0.6, 0.5),
    resolution: float = 0.1,
    scanner_origin_xy: tuple[float, float] = HEIGHT_SCANNER_ORIGIN_XY,
    crop_x_back: float | None = None,
    crop_x_front: float | None = None,
    crop_y_half_width: float | None = None,
) -> torch.Tensor:
    """Crop the robot-local window from a flattened height scan ``(B, N)``.

    If ``N`` does not match the expected full grid, returns the input flattened
    unchanged (safe fallback for atypical scanners).
    """
    flat = height_scan.reshape(height_scan.shape[0], -1)
    mask = height_grid_robot_local_crop_mask(
        full_size=full_size,
        crop_size=crop_size,
        resolution=resolution,
        scanner_origin_xy=scanner_origin_xy,
        crop_x_back=crop_x_back,
        crop_x_front=crop_x_front,
        crop_y_half_width=crop_y_half_width,
        device=flat.device,
    )
    if int(mask.numel()) != int(flat.shape[-1]):
        return flat
    return flat[:, mask]


def local_height_delta_gate(
    height_map: torch.Tensor,
    *,
    flat_dh: float = 0.05,
    hard_dh: float = 0.20,
    center_index: int | None = None,
    full_size: tuple[float, float] = (1.5, 1.5),
    crop_size: tuple[float, float] = (0.6, 0.5),
    resolution: float = 0.1,
    scanner_origin_xy: tuple[float, float] = HEIGHT_SCANNER_ORIGIN_XY,
    crop_x_back: float | None = None,
    crop_x_front: float | None = None,
    crop_y_half_width: float | None = None,
) -> torch.Tensor:
    """Shared local-Δh gate ``u ∈ [0, 1]`` for flat_identity and lower tracking.

    Uses the robot-local ``crop_size`` window (scanner +0.25 m offset compensated).
    ``Δh < flat_dh → 0`` (locally flat); ``Δh ≥ hard_dh → 1`` (terrain
    transition); linear in between.  Relative height-scan values preserve
    world-Z range under a shared sensor origin.
    """
    lo = float(flat_dh)
    hi = float(hard_dh)
    if hi <= lo:
        raise ValueError(f"flat_dh/hard_dh must satisfy flat < hard, got {lo}, {hi}")
    frame = latest_height_scan_frame(height_map, center_index=center_index)
    cropped = crop_height_scan_center(
        frame,
        full_size=full_size,
        crop_size=crop_size,
        resolution=resolution,
        scanner_origin_xy=scanner_origin_xy,
        crop_x_back=crop_x_back,
        crop_x_front=crop_x_front,
        crop_y_half_width=crop_y_half_width,
    )
    valid = torch.isfinite(cropped)
    neg_inf = torch.full_like(cropped, -1.0e6)
    pos_inf = torch.full_like(cropped, 1.0e6)
    z_max = torch.where(valid, cropped, neg_inf).amax(dim=-1)
    z_min = torch.where(valid, cropped, pos_inf).amin(dim=-1)
    any_valid = valid.any(dim=-1)
    dh = torch.where(any_valid, (z_max - z_min).clamp(min=0.0), torch.zeros_like(z_max))
    return ((dh - lo) / (hi - lo)).clamp(0.0, 1.0)


def compute_flat_mask(
    height_map: torch.Tensor,
    variance_threshold: float | None = None,
    center_index: int | None = None,
    *,
    gate_mode: str = "local_dh",
    flat_dh: float = 0.05,
    hard_dh: float = 0.20,
    full_size: tuple[float, float] = (1.5, 1.5),
    crop_size: tuple[float, float] = (0.6, 0.5),
    resolution: float = 0.1,
    crop_x_back: float | None = None,
    crop_x_front: float | None = None,
    crop_y_half_width: float | None = None,
) -> torch.Tensor:
    """Return the deterministic flat-identity weight for the selected contract.

    ``local_dh`` maps a robot-local terrain gate to the weight. ``variance``
    uses the complete latest height scan and ``variance_threshold``.

    Returns
    -------
    ``(B, 1)`` float weights in ``[0, 1]``.
    """
    if gate_mode == "variance":
        frame = latest_height_scan_frame(height_map, center_index=center_index)
        valid = torch.isfinite(frame)
        count = valid.sum(dim=-1).clamp_min(1)
        values = torch.where(valid, frame, torch.zeros_like(frame))
        mean = values.sum(dim=-1) / count
        var = torch.where(valid, (frame - mean.unsqueeze(-1)).square(), torch.zeros_like(frame)).sum(dim=-1) / count
        threshold = 1.0e-4 if variance_threshold is None else float(variance_threshold)
        # An empty/non-finite scan is never evidence that the terrain is flat.
        return (valid.any(dim=-1) & (var < threshold)).to(dtype=values.dtype).unsqueeze(-1)
    if gate_mode not in ("local_dh", "local_dh_binary"):
        raise ValueError(f"Unknown flat_identity gate_mode={gate_mode!r}")
    u = local_height_delta_gate(
        height_map,
        flat_dh=flat_dh,
        hard_dh=hard_dh,
        center_index=center_index,
        full_size=full_size,
        crop_size=crop_size,
        resolution=resolution,
        crop_x_back=crop_x_back,
        crop_x_front=crop_x_front,
        crop_y_half_width=crop_y_half_width,
    )
    if gate_mode == "local_dh_binary":
        # Release identity outside the flat-height threshold.
        weight = (u <= 0.0).to(dtype=height_map.dtype if torch.is_floating_point(height_map) else torch.float32)
    else:
        weight = (1.0 - u).to(dtype=height_map.dtype if torch.is_floating_point(height_map) else torch.float32)
    return weight.unsqueeze(-1)


def residual_magnitude_loss(
    delta_h: torch.Tensor,
    dim_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """§14.1 ``L_res = mean(Δh_t^2)`` (optionally per-dim weighted).

    This is an element-wise mean over all non-batch dims (not a per-sample
    sum over latent dimensions).

    When ``dim_weights`` is set (length = flat residual dim), computes
    ``mean(Δh^2 * w)``. Use for Δa to down-weight legs while keeping
    upper-body residual magnitude pressure.
    """
    if dim_weights is None:
        return delta_h.pow(2).mean()
    flat = delta_h.reshape(delta_h.shape[0], -1)
    w = dim_weights.to(device=flat.device, dtype=flat.dtype).reshape(-1)
    if w.numel() != flat.shape[-1]:
        raise ValueError(
            f"residual_magnitude dim_weights numel={w.numel()} "
            f"!= residual flat dim={flat.shape[-1]}"
        )
    return (flat.pow(2) * w.unsqueeze(0)).mean()


def residual_velocity_loss(
    delta_h: torch.Tensor,
    delta_h_prev: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """§14.2 ``L_vel = ||Δh_t - Δh_{t-1}||_2^2``."""
    return _mean_masked(_per_sample_l2_sq(delta_h - delta_h_prev), valid_mask)


def residual_acceleration_loss(
    delta_h: torch.Tensor,
    delta_h_prev: torch.Tensor,
    delta_h_prev2: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """§14.3 ``L_acc = ||Δh_t - 2 Δh_{t-1} + Δh_{t-2}||_2^2``."""
    acc = delta_h - 2.0 * delta_h_prev + delta_h_prev2
    return _mean_masked(_per_sample_l2_sq(acc), valid_mask)


def flat_identity_loss(
    delta_h: torch.Tensor,
    flat_mask: torch.Tensor,
) -> torch.Tensor:
    """§14.4 ``L_id = mean( w · ||Δh||² )`` with soft local-Δh weight ``w=1−u``.

    ``w=1`` on locally flat → full identity quota; ``w=0`` on hard terrain →
    fully released.  Absolute mean (not denom-normalized) so a uniform mid
    gate actually scales the loss rather than cancelling out.

    When the runner OR's an idle-speed gate into ``flat_mask``, the same
    formula is the Student ``flat_idle_identity`` loss (flat ∪ idle triggers).
    """
    values = _per_sample_l2_sq(delta_h)
    w = flat_mask.reshape(-1).to(device=values.device, dtype=values.dtype)
    return (values * w).mean()


def flat_idle_identity_loss(
    delta_h: torch.Tensor,
    flat_idle_mask: torch.Tensor,
) -> torch.Tensor:
    """Alias of :func:`flat_identity_loss` for flat ∪ idle-EMA identity."""
    return flat_identity_loss(delta_h, flat_idle_mask)


def upper_waist_residual_magnitude_loss(
    delta: torch.Tensor,
    active_indices: Sequence[int] | torch.Tensor | None,
) -> torch.Tensor:
    """Always-on ``mean(Δ²)`` over waist ∪ upper-body *active* residual dims.

    Indices are into the policy residual axis (``delta_a_active_joint_names`` /
    articulation order), not SDK joint order. Empty / ``None`` indices → 0.
    """
    if active_indices is None:
        return delta.new_zeros(())
    flat = delta.reshape(delta.shape[0], -1)
    if isinstance(active_indices, torch.Tensor):
        idx = active_indices.long().reshape(-1)
        if idx.numel() == 0:
            return flat.new_zeros(())
        if int(idx.max().item()) >= flat.shape[-1] or int(idx.min().item()) < 0:
            raise ValueError(
                f"upper_waist_residual_magnitude indices out of range for "
                f"residual dim={flat.shape[-1]}: {idx.tolist()}"
            )
        return flat.index_select(-1, idx.to(device=flat.device)).pow(2).mean()
    idx_list = [int(i) for i in active_indices]
    if not idx_list:
        return flat.new_zeros(())
    if min(idx_list) < 0 or max(idx_list) >= flat.shape[-1]:
        raise ValueError(
            f"upper_waist_residual_magnitude indices out of range for "
            f"residual dim={flat.shape[-1]}: {idx_list}"
        )
    return flat[:, idx_list].pow(2).mean()


def token_change_rate(z_ref: torch.Tensor, z_adapt: torch.Tensor) -> torch.Tensor:
    """§14.5 fraction of FSQ dims that differ (monitoring, no grad)."""
    return (z_ref != z_adapt).float().mean()


class PerceptiveSonicTeacherLossRegistry:
    """Weighted auxiliary losses for Teacher residual constraints."""

    DEFAULT_COEFS = {
        "residual_magnitude": 1.0e-1,
        "residual_velocity": 0.0,
        "residual_acceleration": 0.0,
        "flat_identity": 1.0e-2,
        "flat_idle_identity": 0.0,
        "upper_waist_residual_magnitude": 0.0,
    }

    def __init__(
        self,
        loss_fns: Mapping[str, LossFn] | None = None,
        loss_coefs: Mapping[str, float] | None = None,
    ):
        self.loss_fns = dict(loss_fns or {})
        self.loss_coefs = dict(self.DEFAULT_COEFS)
        if loss_coefs:
            self.loss_coefs.update({k: float(v) for k, v in loss_coefs.items()})

    @classmethod
    def build_default(
        cls,
        loss_coefs: Mapping[str, float] | None = None,
        residual_magnitude_dim_weights: Sequence[float] | torch.Tensor | None = None,
        upper_waist_active_indices: Sequence[int] | None = None,
    ) -> PerceptiveSonicTeacherLossRegistry:
        """Registry with doc §14.1–14.4 losses wired to ``forward_output`` / ``targets``."""

        mag_w: torch.Tensor | None = None
        if residual_magnitude_dim_weights is not None:
            if isinstance(residual_magnitude_dim_weights, torch.Tensor):
                mag_w = residual_magnitude_dim_weights.detach().float().reshape(-1).cpu()
            else:
                mag_w = torch.tensor(
                    [float(x) for x in residual_magnitude_dim_weights],
                    dtype=torch.float32,
                )
        uw_idx: list[int] = (
            [int(i) for i in upper_waist_active_indices]
            if upper_waist_active_indices is not None
            else []
        )

        def _res(out: Mapping[str, Any], _tgt: Mapping[str, Any] | None) -> torch.Tensor:
            return residual_magnitude_loss(out["delta_h"], dim_weights=mag_w)

        def _vel(out: Mapping[str, Any], tgt: Mapping[str, Any] | None) -> torch.Tensor:
            assert tgt is not None
            return residual_velocity_loss(out["delta_h"], tgt["delta_h_prev"], tgt.get("valid_vel"))

        def _acc(out: Mapping[str, Any], tgt: Mapping[str, Any] | None) -> torch.Tensor:
            assert tgt is not None
            return residual_acceleration_loss(
                out["delta_h"],
                tgt["delta_h_prev"],
                tgt["delta_h_prev2"],
                tgt.get("valid_acc"),
            )

        def _flat(out: Mapping[str, Any], tgt: Mapping[str, Any] | None) -> torch.Tensor:
            assert tgt is not None
            return flat_identity_loss(out["delta_h"], tgt["flat_mask"])

        def _flat_idle(
            out: Mapping[str, Any], tgt: Mapping[str, Any] | None
        ) -> torch.Tensor:
            assert tgt is not None
            return flat_idle_identity_loss(out["delta_h"], tgt["flat_mask"])

        def _uw(out: Mapping[str, Any], _tgt: Mapping[str, Any] | None) -> torch.Tensor:
            return upper_waist_residual_magnitude_loss(out["delta_h"], uw_idx)

        return cls(
            loss_fns={
                "residual_magnitude": _res,
                "residual_velocity": _vel,
                "residual_acceleration": _acc,
                "flat_identity": _flat,
                "flat_idle_identity": _flat_idle,
                "upper_waist_residual_magnitude": _uw,
            },
            loss_coefs=loss_coefs,
        )

    def register(self, name: str, loss_fn: LossFn, coef: float = 1.0):
        self.loss_fns[name] = loss_fn
        self.loss_coefs[name] = float(coef)

    def compute(
        self,
        forward_output: Mapping[str, Any],
        targets: Mapping[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        return {name: loss_fn(forward_output, targets) for name, loss_fn in self.loss_fns.items()}

    def weighted_sum(self, losses: Mapping[str, torch.Tensor]) -> torch.Tensor:
        total = None
        for name, value in losses.items():
            coef = float(self.loss_coefs.get(name, 1.0))
            if coef == 0.0:
                continue
            weighted = value * coef
            total = weighted if total is None else total + weighted
        if total is None:
            if losses:
                sample = next(iter(losses.values()))
                return sample.new_zeros(())
            return torch.tensor(0.0)
        return total
