# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#  limitations under the License.
#
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/reference_contact_events.py
# Description:
#     Offline reference-foot contact extraction and compact sidecar
#     access.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Offline reference-foot contact extraction and compact sidecar access.

Contact is inferred from a body's stationary point in world space, without
using ground height, terrain mesh, walking phase, or a fixed foot-height threshold.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.signal import savgol_filter


FORMAT_VERSION = 1
FOOT_NAMES = ("left", "right")


@dataclass(frozen=True)
class ContactExtractionConfig:
    """Time-based thresholds; frame counts are derived from each target FPS."""

    target_fps: float = 50.0
    smoothing_window_s: float = 0.10
    stationarity_window_s: float = 0.10
    velocity_on_mps: float = 0.12
    acceleration_on_mps2: float = 3.0
    stationary_radius_m: float = 0.025
    velocity_off_mps: float = 0.22
    contact_on_s: float = 0.06
    contact_off_s: float = 0.06
    min_contact_s: float = 0.06
    min_flight_s: float = 0.08
    contact_point_window_s: float = 0.10

    def validate(self) -> None:
        positive = {
            key: value
            for key, value in asdict(self).items()
            if key not in () and float(value) <= 0.0
        }
        if positive:
            raise ValueError(f"contact extraction values must be positive: {positive}")
        if self.velocity_off_mps <= self.velocity_on_mps:
            raise ValueError("velocity_off_mps must exceed velocity_on_mps")


def _odd_window(seconds: float, fps: float, frames: int, *, minimum: int = 3) -> int:
    value = max(minimum, int(round(float(seconds) * float(fps))))
    if value % 2 == 0:
        value += 1
    max_odd = frames if frames % 2 == 1 else frames - 1
    return max(1, min(value, max_odd))


def _duration_frames(seconds: float, fps: float) -> int:
    return max(1, int(round(float(seconds) * float(fps))))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return true runs as ``[start, end)`` pairs."""
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 1:
        raise ValueError(f"mask must be 1-D, got {values.shape}")
    padded = np.pad(values.astype(np.int8), (1, 1))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _smooth_positions(points: np.ndarray, fps: float, window_s: float) -> np.ndarray:
    frames = points.shape[0]
    window = _odd_window(window_s, fps, frames)
    if window < 3:
        return points.astype(np.float64, copy=True)
    polyorder = min(2, window - 1)
    return savgol_filter(
        points.astype(np.float64),
        window_length=window,
        polyorder=polyorder,
        axis=0,
        mode="interp",
    )


def _stationarity_radius(points: np.ndarray, fps: float, window_s: float) -> np.ndarray:
    frames = points.shape[0]
    window = _odd_window(window_s, fps, frames)
    radius = window // 2
    result = np.zeros(points.shape[:-1], dtype=np.float64)
    for frame in range(frames):
        start = max(0, frame - radius)
        end = min(frames, frame + radius + 1)
        local = points[start:end]
        median = np.median(local, axis=0)
        result[frame] = np.linalg.norm(local - median[None], axis=-1).max(axis=0)
    return result


def _angular_speed(rotation_matrices: np.ndarray, fps: float) -> np.ndarray:
    frames = rotation_matrices.shape[0]
    result = np.zeros(rotation_matrices.shape[:2], dtype=np.float64)
    if frames < 2:
        return result
    relative = np.einsum(
        "tfji,tfjk->tfik", rotation_matrices[:-1], rotation_matrices[1:]
    )
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    pair_speed = np.arccos(cosine) * float(fps)
    result[0] = pair_speed[0]
    result[-1] = pair_speed[-1]
    if frames > 2:
        result[1:-1] = 0.5 * (pair_speed[:-1] + pair_speed[1:])
    return result


def _retain_min_runs(mask: np.ndarray, minimum: int) -> np.ndarray:
    output = np.zeros_like(mask, dtype=np.bool_)
    for start, end in _runs(mask):
        if end - start >= minimum:
            output[start:end] = True
    return output


def _expand_stable_cores(
    core: np.ndarray,
    speed: np.ndarray,
    *,
    velocity_off: float,
    off_frames: int,
) -> np.ndarray:
    """Expand stable cores to impact/liftoff boundaries using velocity hysteresis."""
    frames = len(core)
    contact = np.zeros(frames, dtype=np.bool_)
    for core_start, core_end in _runs(core):
        left = 0
        high_count = 0
        for frame in range(core_start - 1, -1, -1):
            if speed[frame] > velocity_off:
                high_count += 1
                if high_count >= off_frames:
                    left = frame + off_frames
                    break
            else:
                high_count = 0

        right = frames
        high_count = 0
        for frame in range(core_end, frames):
            if speed[frame] > velocity_off:
                high_count += 1
                if high_count >= off_frames:
                    right = frame - off_frames + 1
                    break
            else:
                high_count = 0
        contact[left:right] = True
    return contact


def _temporal_cleanup(
    contact: np.ndarray, *, min_contact_frames: int, min_flight_frames: int
) -> np.ndarray:
    """Fill short internal flights, then remove short contact islands."""
    output = np.asarray(contact, dtype=np.bool_).copy()
    for _ in range(2):
        flight = ~output
        for start, end in _runs(flight):
            bounded = start > 0 and end < len(output)
            if bounded and end - start < min_flight_frames:
                output[start:end] = True
        for start, end in _runs(output):
            if end - start < min_contact_frames:
                output[start:end] = False
    return output


def _contact_mask_for_foot(
    speed: np.ndarray,
    acceleration: np.ndarray,
    stationarity: np.ndarray,
    config: ContactExtractionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Last dimension is contact keypoint.  Heel/toe rolling remains contact if
    # any physical sole point is world-stationary; all three criteria must hold
    # for the same point.
    if speed.ndim == 1:
        speed = speed[:, None]
        acceleration = acceleration[:, None]
        stationarity = stationarity[:, None]
    core_per_point = (
        (speed < config.velocity_on_mps)
        & (acceleration < config.acceleration_on_mps2)
        & (stationarity < config.stationary_radius_m)
    )
    core_raw = core_per_point.any(axis=-1)
    core = _retain_min_runs(
        core_raw, _duration_frames(config.contact_on_s, config.target_fps)
    )
    contact = _expand_stable_cores(
        core,
        speed.min(axis=-1),
        velocity_off=config.velocity_off_mps,
        off_frames=_duration_frames(config.contact_off_s, config.target_fps),
    )
    contact = _temporal_cleanup(
        contact,
        min_contact_frames=_duration_frames(config.min_contact_s, config.target_fps),
        min_flight_frames=_duration_frames(config.min_flight_s, config.target_fps),
    )

    q_velocity = np.exp(-0.5 * np.square(speed / config.velocity_on_mps))
    q_acceleration = np.exp(
        -0.5 * np.square(acceleration / config.acceleration_on_mps2)
    )
    q_stationarity = np.exp(-0.5 * np.square(stationarity / config.stationary_radius_m))
    confidence = np.clip(q_velocity * q_acceleration * q_stationarity, 0.0, 1.0).max(
        axis=-1
    )
    return contact, core, confidence


def extract_contact_events(
    sole_points_w: np.ndarray,
    sole_rotation_w: np.ndarray,
    config: ContactExtractionConfig = ContactExtractionConfig(),
    *,
    contact_points_w: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract two-foot contact intervals, flight events, and O(1) lookup tables.

    Args:
        sole_points_w: Sole-center world positions with shape ``(T, 2, 3)``.
        sole_rotation_w: Sole/ankle world rotation matrices ``(T, 2, 3, 3)``.
        contact_points_w: Optional heel/toe/etc. world points ``(T,2,K,3)``.
            The sole center remains the saved nominal trajectory; contact is
            seeded when any one physical sole point is stably stationary.
    """
    config.validate()
    points = np.asarray(sole_points_w, dtype=np.float64)
    rotations = np.asarray(sole_rotation_w, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (2, 3) or points.shape[0] < 3:
        raise ValueError(f"sole_points_w must be (T>=3,2,3), got {points.shape}")
    if rotations.shape != (*points.shape[:2], 3, 3):
        raise ValueError(f"sole_rotation_w shape mismatch: {rotations.shape}")
    if not np.isfinite(points).all() or not np.isfinite(rotations).all():
        raise ValueError("sole trajectory contains NaN or Inf")

    if contact_points_w is None:
        detector_points = points[:, :, None, :]
    else:
        detector_points = np.asarray(contact_points_w, dtype=np.float64)
        if (
            detector_points.ndim != 4
            or detector_points.shape[:2] != points.shape[:2]
            or detector_points.shape[-1] != 3
            or detector_points.shape[2] < 1
        ):
            raise ValueError(
                f"contact_points_w must be (T,2,K>=1,3), got {detector_points.shape}"
            )
        if not np.isfinite(detector_points).all():
            raise ValueError("contact point trajectory contains NaN or Inf")

    smoothed = _smooth_positions(points, config.target_fps, config.smoothing_window_s)
    detector_smoothed = _smooth_positions(
        detector_points, config.target_fps, config.smoothing_window_s
    )
    detector_velocity = np.gradient(
        detector_smoothed, 1.0 / config.target_fps, axis=0, edge_order=2
    )
    detector_acceleration_vector = np.gradient(
        detector_velocity, 1.0 / config.target_fps, axis=0, edge_order=2
    )
    detector_speed = np.linalg.norm(detector_velocity, axis=-1)
    detector_acceleration = np.linalg.norm(detector_acceleration_vector, axis=-1)
    stationarity = _stationarity_radius(
        detector_smoothed, config.target_fps, config.stationarity_window_s
    )
    center_velocity = np.gradient(
        smoothed, 1.0 / config.target_fps, axis=0, edge_order=2
    )
    center_speed = np.linalg.norm(center_velocity, axis=-1)
    angular_speed = _angular_speed(rotations, config.target_fps)

    frames = points.shape[0]
    contact_mask = np.zeros((frames, 2), dtype=np.bool_)
    stable_core = np.zeros_like(contact_mask)
    confidence = np.zeros((frames, 2), dtype=np.float64)
    for foot in range(2):
        contact_mask[:, foot], stable_core[:, foot], confidence[:, foot] = (
            _contact_mask_for_foot(
                detector_speed[:, foot],
                detector_acceleration[:, foot],
                stationarity[:, foot],
                config,
            )
        )

    interval_foot: list[int] = []
    interval_start: list[int] = []
    interval_end: list[int] = []
    interval_core_start: list[int] = []
    interval_core_end: list[int] = []
    interval_point: list[np.ndarray] = []
    interval_confidence: list[float] = []
    intervals_by_foot: list[list[int]] = [[], []]
    point_frames = _duration_frames(config.contact_point_window_s, config.target_fps)
    for foot in range(2):
        for start, end in _runs(contact_mask[:, foot]):
            interval_id = len(interval_foot)
            intervals_by_foot[foot].append(interval_id)
            cores = [
                run
                for run in _runs(stable_core[:, foot])
                if run[1] > start and run[0] < end
            ]
            if cores:
                core_start = max(start, cores[0][0])
                core_end = min(end, cores[-1][1])
                # A cleaned interval may contain several stable-core islands.
                # Score only actual core frames, not the low-quality gaps in
                # their enclosing [core_start, core_end) span.
                interval_core = stable_core[start:end, foot]
                quality_values = confidence[start:end, foot][interval_core]
            else:
                core_start, core_end = start, end
                quality_values = confidence[start:end, foot]
            point_end = min(end, start + point_frames)
            interval_foot.append(foot)
            interval_start.append(start)
            interval_end.append(end)
            interval_core_start.append(core_start)
            interval_core_end.append(core_end)
            interval_point.append(np.median(smoothed[start:point_end, foot], axis=0))
            interval_confidence.append(float(np.mean(quality_values)))

    flight_foot: list[int] = []
    flight_liftoff: list[int] = []
    flight_touchdown: list[int] = []
    flight_duration_frames: list[int] = []
    flight_duration_s: list[float] = []
    flight_liftoff_pos: list[np.ndarray] = []
    flight_touchdown_pos: list[np.ndarray] = []
    flight_boundary_confidence: list[float] = []
    flight_internal_candidates: list[int] = []
    flight_confidence: list[float] = []
    event_ids_by_foot: list[list[int]] = [[], []]
    candidate_min_frames = 2
    boundary_margin = _duration_frames(config.contact_off_s, config.target_fps)
    relaxed_candidate = (
        (detector_speed < config.velocity_off_mps)
        & (stationarity < 2.0 * config.stationary_radius_m)
    ).any(axis=-1)
    for foot in range(2):
        foot_intervals = intervals_by_foot[foot]
        for previous_id, next_id in zip(
            foot_intervals[:-1], foot_intervals[1:], strict=True
        ):
            liftoff = interval_end[previous_id]
            touchdown = interval_start[next_id]
            if touchdown <= liftoff:
                continue
            event_id = len(flight_foot)
            event_ids_by_foot[foot].append(event_id)
            flight_foot.append(foot)
            flight_liftoff.append(liftoff)
            flight_touchdown.append(touchdown)
            flight_duration_frames.append(touchdown - liftoff)
            flight_duration_s.append((touchdown - liftoff) / config.target_fps)
            flight_liftoff_pos.append(smoothed[liftoff, foot])
            flight_touchdown_pos.append(interval_point[next_id])
            boundary_confidence = float(
                np.sqrt(interval_confidence[previous_id] * interval_confidence[next_id])
            )
            # A valid flight should not repeatedly become almost stationary in
            # world space before its touchdown.  Such internal episodes are
            # evidence that strict contact cores were missed (common in some
            # highly dynamic retargets), so do not expose a deceptively high
            # event confidence merely because both distant endpoints are good.
            interior_start = min(touchdown, liftoff + boundary_margin)
            interior_end = max(interior_start, touchdown - boundary_margin)
            candidate_runs = _runs(relaxed_candidate[interior_start:interior_end, foot])
            candidate_count = sum(
                end - start >= candidate_min_frames for start, end in candidate_runs
            )
            flight_boundary_confidence.append(boundary_confidence)
            flight_internal_candidates.append(candidate_count)
            flight_confidence.append(
                boundary_confidence * float(np.exp(-0.5 * candidate_count))
            )

    event_id_per_frame = np.full((frames, 2), -1, dtype=np.int32)
    next_event_id_per_frame = np.full((frames, 2), -1, dtype=np.int32)
    next_touchdown_frame = np.full((frames, 2), -1, dtype=np.int32)
    next_touchdown_position = np.full((frames, 2, 3), np.nan, dtype=np.float32)
    for foot in range(2):
        lookup_start = 0
        for event_id in event_ids_by_foot[foot]:
            liftoff = flight_liftoff[event_id]
            touchdown = flight_touchdown[event_id]
            # Flight frames are [liftoff, touchdown); touchdown is the first
            # contact frame.  ``flight_event_id_per_frame`` is the *active*
            # event only while the reference cursor is inside that interval.
            # ``next_flight_event_id_per_frame`` is active-or-next: the current
            # flight until its touchdown, otherwise the upcoming unstarted
            # event.  A query at frame 103 of event [100, 125) therefore
            # returns that same event, not the following stride.
            event_id_per_frame[liftoff:touchdown, foot] = event_id
            next_event_id_per_frame[lookup_start:touchdown, foot] = event_id
            next_touchdown_frame[lookup_start:touchdown, foot] = touchdown
            next_touchdown_position[lookup_start:touchdown, foot] = (
                flight_touchdown_pos[event_id]
            )
            lookup_start = touchdown

    def array(values, dtype, tail=()):
        if values:
            return np.asarray(values, dtype=dtype)
        return np.empty((0, *tail), dtype=dtype)

    return {
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.int16),
        "fps": np.asarray(config.target_fps, dtype=np.float32),
        "num_frames": np.asarray(frames, dtype=np.int32),
        "sole_points_w": smoothed.astype(np.float32),
        "contact_mask": contact_mask.astype(np.uint8),
        "stable_core_mask": stable_core.astype(np.uint8),
        "contact_confidence": confidence.astype(np.float32),
        "linear_speed": detector_speed.min(axis=-1).astype(np.float32),
        "linear_acceleration": detector_acceleration.min(axis=-1).astype(np.float32),
        "stationarity_radius": stationarity.min(axis=-1).astype(np.float32),
        "sole_center_speed": center_speed.astype(np.float32),
        "angular_speed": angular_speed.astype(np.float32),
        "contact_interval_foot": array(interval_foot, np.int8),
        "contact_interval_start": array(interval_start, np.int32),
        "contact_interval_end": array(interval_end, np.int32),
        "contact_interval_core_start": array(interval_core_start, np.int32),
        "contact_interval_core_end": array(interval_core_end, np.int32),
        "contact_interval_point_w": array(interval_point, np.float32, (3,)),
        "contact_interval_confidence": array(interval_confidence, np.float32),
        "flight_event_foot": array(flight_foot, np.int8),
        "flight_event_liftoff_frame": array(flight_liftoff, np.int32),
        "flight_event_touchdown_frame": array(flight_touchdown, np.int32),
        "flight_event_duration_frames": array(flight_duration_frames, np.int32),
        "flight_event_duration_s": array(flight_duration_s, np.float32),
        "flight_event_liftoff_pos_w": array(flight_liftoff_pos, np.float32, (3,)),
        "flight_event_touchdown_pos_w": array(flight_touchdown_pos, np.float32, (3,)),
        "flight_event_boundary_confidence": array(
            flight_boundary_confidence, np.float32
        ),
        "flight_event_internal_contact_candidates": array(
            flight_internal_candidates, np.int16
        ),
        "flight_event_confidence": array(flight_confidence, np.float32),
        "flight_event_id_per_frame": event_id_per_frame,
        "next_flight_event_id_per_frame": next_event_id_per_frame,
        "next_touchdown_frame": next_touchdown_frame,
        "next_touchdown_position_w": next_touchdown_position,
    }


def validate_contact_event_arrays(
    arrays: dict[str, np.ndarray], *, expected_frames: int | None = None
) -> None:
    """Validate a loaded/generated sidecar without trusting pickle objects."""
    required = {
        "format_version",
        "fps",
        "num_frames",
        "sole_points_w",
        "contact_mask",
        "stable_core_mask",
        "contact_confidence",
        "linear_speed",
        "linear_acceleration",
        "stationarity_radius",
        "sole_center_speed",
        "angular_speed",
        "contact_interval_foot",
        "contact_interval_start",
        "contact_interval_end",
        "contact_interval_core_start",
        "contact_interval_core_end",
        "contact_interval_point_w",
        "contact_interval_confidence",
        "flight_event_foot",
        "flight_event_liftoff_frame",
        "flight_event_touchdown_frame",
        "flight_event_duration_frames",
        "flight_event_duration_s",
        "flight_event_boundary_confidence",
        "flight_event_internal_contact_candidates",
        "flight_event_confidence",
        "flight_event_liftoff_pos_w",
        "flight_event_touchdown_pos_w",
        "flight_event_id_per_frame",
        "next_flight_event_id_per_frame",
        "next_touchdown_frame",
        "next_touchdown_position_w",
    }
    missing = sorted(required - arrays.keys())
    if missing:
        raise ValueError(f"contact sidecar missing arrays: {missing}")
    if int(arrays["format_version"]) != FORMAT_VERSION:
        raise ValueError(f"unsupported contact format: {int(arrays['format_version'])}")
    frames = int(arrays["num_frames"])
    if expected_frames is not None and frames != int(expected_frames):
        raise ValueError(
            f"contact/motion frame mismatch: {frames} != {expected_frames}"
        )
    expected_shapes = {
        "sole_points_w": (frames, 2, 3),
        "contact_mask": (frames, 2),
        "stable_core_mask": (frames, 2),
        "contact_confidence": (frames, 2),
        "linear_speed": (frames, 2),
        "linear_acceleration": (frames, 2),
        "stationarity_radius": (frames, 2),
        "sole_center_speed": (frames, 2),
        "angular_speed": (frames, 2),
        "flight_event_id_per_frame": (frames, 2),
        "next_flight_event_id_per_frame": (frames, 2),
        "next_touchdown_frame": (frames, 2),
        "next_touchdown_position_w": (frames, 2, 3),
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} shape {arrays[name].shape} != {shape}")
    if float(arrays["fps"]) <= 0.0:
        raise ValueError("fps must be positive")
    if not np.isfinite(arrays["sole_points_w"]).all():
        raise ValueError("sole_points_w contains NaN or Inf")
    for name in ("contact_mask", "stable_core_mask"):
        if not np.isin(arrays[name], (0, 1)).all():
            raise ValueError(f"{name} must be binary")

    interval_count = len(arrays["contact_interval_foot"])
    for name in (
        "contact_interval_start",
        "contact_interval_end",
        "contact_interval_core_start",
        "contact_interval_core_end",
        "contact_interval_point_w",
        "contact_interval_confidence",
    ):
        if len(arrays[name]) != interval_count:
            raise ValueError(f"{name} interval count mismatch")
    contact = arrays["contact_mask"].astype(np.bool_)
    for interval_id in range(interval_count):
        foot = int(arrays["contact_interval_foot"][interval_id])
        start = int(arrays["contact_interval_start"][interval_id])
        end = int(arrays["contact_interval_end"][interval_id])
        core_start = int(arrays["contact_interval_core_start"][interval_id])
        core_end = int(arrays["contact_interval_core_end"][interval_id])
        if foot not in (0, 1) or not (0 <= start < end <= frames):
            raise ValueError(f"invalid contact interval {interval_id}")
        if not (start <= core_start < core_end <= end):
            raise ValueError(f"invalid contact core interval {interval_id}")
        if not contact[start:end, foot].all():
            raise ValueError(f"contact interval {interval_id} contradicts contact_mask")
    event_count = len(arrays["flight_event_foot"])
    for name in (
        "flight_event_liftoff_frame",
        "flight_event_touchdown_frame",
        "flight_event_duration_frames",
        "flight_event_duration_s",
        "flight_event_boundary_confidence",
        "flight_event_internal_contact_candidates",
        "flight_event_confidence",
        "flight_event_touchdown_pos_w",
    ):
        if len(arrays[name]) != event_count:
            raise ValueError(f"{name} event count mismatch")
    liftoff = arrays["flight_event_liftoff_frame"]
    touchdown = arrays["flight_event_touchdown_frame"]
    if (
        np.any(liftoff < 0)
        or np.any(touchdown >= frames)
        or np.any(touchdown <= liftoff)
    ):
        raise ValueError("invalid flight event frame boundaries")
    duration_frames = arrays["flight_event_duration_frames"]
    if not np.array_equal(duration_frames, touchdown - liftoff):
        raise ValueError("flight event duration_frames is inconsistent with boundaries")
    expected_seconds = duration_frames / float(arrays["fps"])
    if not np.allclose(
        arrays["flight_event_duration_s"], expected_seconds, atol=1.0e-6
    ):
        raise ValueError("flight event duration_s is inconsistent with fps")
    event_foot = arrays["flight_event_foot"]
    if not np.isin(event_foot, (0, 1)).all():
        raise ValueError("flight event foot must be left=0 or right=1")

    expected_current = np.full((frames, 2), -1, dtype=np.int32)
    expected_next = np.full((frames, 2), -1, dtype=np.int32)
    expected_touchdown = np.full((frames, 2), -1, dtype=np.int32)
    expected_position = np.full((frames, 2, 3), np.nan, dtype=np.float32)
    for foot in range(2):
        ids = np.flatnonzero(event_foot == foot)
        previous_touchdown = 0
        previous_liftoff = -1
        for event_id in ids:
            lo = int(liftoff[event_id])
            td = int(touchdown[event_id])
            if lo <= previous_liftoff:
                raise ValueError(f"flight events are not monotonic for foot {foot}")
            if contact[lo:td, foot].any() or not contact[td, foot]:
                raise ValueError(f"flight event {event_id} contradicts contact_mask")
            expected_current[lo:td, foot] = event_id
            expected_next[previous_touchdown:td, foot] = event_id
            expected_touchdown[previous_touchdown:td, foot] = td
            expected_position[previous_touchdown:td, foot] = arrays[
                "flight_event_touchdown_pos_w"
            ][event_id]
            previous_touchdown = td
            previous_liftoff = lo
    if not np.array_equal(arrays["flight_event_id_per_frame"], expected_current):
        raise ValueError("flight_event_id_per_frame is inconsistent with events")
    if not np.array_equal(arrays["next_flight_event_id_per_frame"], expected_next):
        raise ValueError("next_flight_event_id_per_frame is inconsistent with events")
    if not np.array_equal(arrays["next_touchdown_frame"], expected_touchdown):
        raise ValueError("next_touchdown_frame is inconsistent with events")
    if not np.allclose(
        arrays["next_touchdown_position_w"], expected_position, equal_nan=True
    ):
        raise ValueError("next_touchdown_position_w is inconsistent with events")


class ReferenceContactEvents:
    """Safe, lazy per-motion sidecar view used by analysis and future runtime code."""

    def __init__(self, path: str | Path, *, expected_frames: int | None = None):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            self.arrays = {name: archive[name] for name in archive.files}
        validate_contact_event_arrays(self.arrays, expected_frames=expected_frames)

    def swing_curve(self, event_id: int) -> np.ndarray:
        foot = int(self.arrays["flight_event_foot"][event_id])
        start = int(self.arrays["flight_event_liftoff_frame"][event_id])
        end = int(self.arrays["flight_event_touchdown_frame"][event_id])
        return self.arrays["sole_points_w"][start : end + 1, foot]

    def event_at_frame(self, foot: int, frame: int) -> int:
        return int(self.arrays["flight_event_id_per_frame"][frame, foot])

    def next_event_at_frame(self, foot: int, frame: int) -> int:
        return int(self.arrays["next_flight_event_id_per_frame"][frame, foot])


class ReferenceContactEventCatalog:
    """Manifest-backed mapping from a MotionLib catalog key to its sidecar."""

    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path).resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if int(payload.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(
                f"unsupported contact manifest format: {payload.get('format_version')}"
            )
        records = payload.get("records")
        if not isinstance(records, dict):
            raise ValueError("contact manifest records must be a mapping")
        self.records: dict[str, dict] = records
        output_root = Path(payload["output_root"]).expanduser()
        if not output_root.is_absolute():
            output_root = self.manifest_path.parent / output_root
        elif not output_root.is_dir():
            relocated = self.manifest_path.parent / output_root.name
            if relocated.is_dir():
                output_root = relocated
        self.output_root = output_root.resolve()

    def __contains__(self, catalog_key: str) -> bool:
        return catalog_key in self.records

    def load(
        self, catalog_key: str, *, expected_frames: int | None = None
    ) -> ReferenceContactEvents:
        try:
            record = self.records[catalog_key]
        except KeyError as exc:
            raise KeyError(f"no reference-contact sidecar for {catalog_key!r}") from exc
        sidecar = Path(
            record.get("sidecar_path", self.output_root / f"{catalog_key}.npz")
        )
        if not sidecar.is_absolute():
            sidecar = self.manifest_path.parent / sidecar
        elif not sidecar.is_file():
            # Preserve relocatability when the whole catalog was moved after
            # extraction and the manifest still contains its original path.
            relocated = self.output_root / f"{catalog_key}.npz"
            if relocated.is_file():
                sidecar = relocated
        return ReferenceContactEvents(sidecar, expected_frames=expected_frames)


class ReferenceContactEventTensorBatch:
    """Concatenated GPU-side sidecars for MotionLib's currently loaded subset.

    Motion IDs used by :class:`TrackingCommand` are batch-local.  The offsets in
    this object use that same ordering, so event lookup and curve interpolation
    require no Python or disk access in the simulator loop.
    """

    def __init__(
        self,
        catalog: ReferenceContactEventCatalog,
        catalog_keys: list[str],
        *,
        expected_frames: list[int],
        device: str | torch.device,
    ):
        if len(catalog_keys) != len(expected_frames):
            raise ValueError("catalog_keys and expected_frames must have equal length")
        sole_points: list[np.ndarray] = []
        contact_masks: list[np.ndarray] = []
        contact_confidences: list[np.ndarray] = []
        active_events: list[np.ndarray] = []
        next_events: list[np.ndarray] = []
        event_foot: list[np.ndarray] = []
        event_liftoff: list[np.ndarray] = []
        event_touchdown: list[np.ndarray] = []
        event_duration_s: list[np.ndarray] = []
        event_confidence: list[np.ndarray] = []
        event_stride_length: list[np.ndarray] = []
        event_double_flight: list[np.ndarray] = []
        event_near_double_touchdown: list[np.ndarray] = []
        event_large_turn: list[np.ndarray] = []
        frame_offsets = [0]
        event_offsets = [0]
        for key, frames in zip(catalog_keys, expected_frames, strict=True):
            events = catalog.load(str(key), expected_frames=int(frames)).arrays
            sole_points.append(events["sole_points_w"].astype(np.float32, copy=False))
            contact_masks.append(events["contact_mask"].astype(np.bool_, copy=False))
            contact_confidences.append(
                events["contact_confidence"].astype(np.float32, copy=False)
            )
            active_events.append(
                events["flight_event_id_per_frame"].astype(np.int64, copy=False)
            )
            next_events.append(
                events["next_flight_event_id_per_frame"].astype(np.int64, copy=False)
            )
            event_foot.append(events["flight_event_foot"].astype(np.int64, copy=False))
            event_liftoff.append(
                events["flight_event_liftoff_frame"].astype(np.int64, copy=False)
            )
            event_touchdown.append(
                events["flight_event_touchdown_frame"].astype(np.int64, copy=False)
            )
            event_duration_s.append(
                events["flight_event_duration_s"].astype(np.float32, copy=False)
            )
            event_confidence.append(
                events["flight_event_confidence"].astype(np.float32, copy=False)
            )
            feet = events["flight_event_foot"].astype(np.int64, copy=False)
            liftoff = events["flight_event_liftoff_frame"].astype(np.int64, copy=False)
            touchdown = events["flight_event_touchdown_frame"].astype(
                np.int64, copy=False
            )
            sole = events["sole_points_w"].astype(np.float32, copy=False)
            count = len(feet)
            stride = np.zeros(count, dtype=np.float32)
            double_flight = np.zeros(count, dtype=np.bool_)
            near_double_touchdown = np.zeros(count, dtype=np.bool_)
            large_turn = np.zeros(count, dtype=np.bool_)
            for event_index in range(count):
                foot = int(feet[event_index])
                lo = int(liftoff[event_index])
                td = int(touchdown[event_index])
                curve = sole[lo : td + 1, foot, :2]
                displacement = curve[-1] - curve[0]
                stride[event_index] = float(np.linalg.norm(displacement))
                opposite = feet != foot
                double_flight[event_index] = bool(
                    np.any(opposite & (liftoff < td) & (touchdown > lo))
                )
                # 80 ms at the formal 50 Hz sidecar rate.
                near_double_touchdown[event_index] = bool(
                    np.any(opposite & (np.abs(touchdown - td) <= 4))
                )
                if len(curve) >= 3:
                    mid = len(curve) // 2
                    first = curve[mid] - curve[0]
                    second = curve[-1] - curve[mid]
                    first_norm = float(np.linalg.norm(first))
                    second_norm = float(np.linalg.norm(second))
                    if first_norm >= 0.05 and second_norm >= 0.05:
                        cosine = float(
                            np.clip(
                                np.dot(first, second)
                                / max(first_norm * second_norm, 1.0e-8),
                                -1.0,
                                1.0,
                            )
                        )
                        large_turn[event_index] = np.arccos(cosine) >= np.deg2rad(30.0)
            event_stride_length.append(stride)
            event_double_flight.append(double_flight)
            event_near_double_touchdown.append(near_double_touchdown)
            event_large_turn.append(large_turn)
            frame_offsets.append(frame_offsets[-1] + int(frames))
            event_offsets.append(event_offsets[-1] + len(event_foot[-1]))

        def tensor(values, *, dtype):
            return torch.as_tensor(
                np.concatenate(values, axis=0), device=device, dtype=dtype
            )

        self.catalog_keys = tuple(str(key) for key in catalog_keys)
        self.frame_offsets = torch.as_tensor(
            frame_offsets, device=device, dtype=torch.long
        )
        self.event_offsets = torch.as_tensor(
            event_offsets, device=device, dtype=torch.long
        )
        self.sole_points_w = tensor(sole_points, dtype=torch.float32)
        # Raw per-frame labels are retained independently of the flight-event
        # lookup tables.  A segment boundary can censor an event, but it must
        # not erase the raw contact label used for timing supervision.
        self.contact_mask = tensor(contact_masks, dtype=torch.bool)
        self.contact_confidence = tensor(contact_confidences, dtype=torch.float32)
        self.active_event_local = tensor(active_events, dtype=torch.long)
        self.next_event_local = tensor(next_events, dtype=torch.long)
        self.event_foot = tensor(event_foot, dtype=torch.long)
        self.event_liftoff = tensor(event_liftoff, dtype=torch.long)
        self.event_touchdown = tensor(event_touchdown, dtype=torch.long)
        self.event_duration_s = tensor(event_duration_s, dtype=torch.float32)
        self.event_confidence = tensor(event_confidence, dtype=torch.float32)
        self.event_stride_length = tensor(event_stride_length, dtype=torch.float32)
        self.event_double_flight = tensor(event_double_flight, dtype=torch.bool)
        self.event_near_double_touchdown = tensor(
            event_near_double_touchdown, dtype=torch.bool
        )
        self.event_large_turn = tensor(event_large_turn, dtype=torch.bool)

    def next_event_ids(
        self, motion_ids: torch.Tensor, frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return active-or-next global event IDs for ``(N,2)`` foot lanes.

        Despite the historical ``next_*`` name, a cursor inside
        ``[liftoff, touchdown)`` returns that *current* flight event.
        """
        global_ids, valid, _ = self.latch_event_ids(
            motion_ids,
            frames,
            consumed_local=None,
        )
        return global_ids, valid

    def latch_event_ids(
        self,
        motion_ids: torch.Tensor,
        frames: torch.Tensor,
        consumed_local: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Active-or-next lookup with an optional per-foot monotonic cursor.

        While the reference cursor is inside ``[liftoff, touchdown)``, the
        *active* event always wins.  ``consumed_local`` only advances the
        upcoming stance lookup so a finished event is not re-armed after the
        reference has already left it.  Skipping over an active flight is
        what produced stride-scale false targets.
        """
        motion_ids = motion_ids.to(device=self.frame_offsets.device, dtype=torch.long)
        frames = frames.to(device=self.frame_offsets.device, dtype=torch.long)
        lengths = self.frame_offsets[motion_ids + 1] - self.frame_offsets[motion_ids]
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        index = self.frame_offsets[motion_ids] + frames
        active = self.active_event_local[index]
        nxt = self.next_event_local[index]
        local = torch.where(active >= 0, active, nxt)
        if consumed_local is not None:
            consumed = consumed_local.to(device=local.device, dtype=torch.long)
            # Only bump while the reference is in stance.  An active flight
            # must be re-latched even if actual already touched down early.
            in_stance = active < 0
            already = in_stance & (local >= 0) & (consumed >= 0) & (local <= consumed)
            local = torch.where(already, consumed + 1, local)
        valid = local >= 0
        if self.event_foot.numel() == 0:
            return torch.zeros_like(local), torch.zeros_like(valid), local
        motion_event_count = (
            self.event_offsets[motion_ids + 1] - self.event_offsets[motion_ids]
        )
        valid = valid & (local < motion_event_count[:, None])
        global_ids = self.event_offsets[motion_ids, None] + local.clamp_min(0)
        global_ids = global_ids.clamp_max(max(int(self.event_foot.numel()) - 1, 0))
        feet = torch.arange(2, device=global_ids.device).view(1, 2)
        valid = valid & (self.event_foot[global_ids] == feet)
        return global_ids, valid, local

    def interpolate_curve(
        self, event_ids: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        """Linearly sample complete sidecar swing curves using event-local time."""
        ids = event_ids.to(
            device=self.frame_offsets.device, dtype=torch.long
        ).contiguous()
        u = u.to(
            device=self.sole_points_w.device, dtype=self.sole_points_w.dtype
        ).clamp(0.0, 1.0)
        lo = self.event_liftoff[ids]
        td = self.event_touchdown[ids]
        position = lo.to(u.dtype) + u * (td - lo).to(u.dtype)
        frame0 = torch.floor(position).to(torch.long)
        frame1 = torch.minimum(frame0 + 1, td)
        alpha = position - frame0.to(position.dtype)
        # Recover the batch-local motion from the global event offset.  right=True
        # maps an exact first-event offset to its owning motion.
        motion = torch.searchsorted(self.event_offsets[1:], ids, right=True)
        base = self.frame_offsets[motion]
        foot = self.event_foot[ids]
        p0 = self.sole_points_w[base + frame0, foot]
        p1 = self.sole_points_w[base + frame1, foot]
        return p0 + alpha[..., None] * (p1 - p0)

    def interpolate_curve_xy(
        self, event_ids: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        return self.interpolate_curve(event_ids, u)[..., :2]
