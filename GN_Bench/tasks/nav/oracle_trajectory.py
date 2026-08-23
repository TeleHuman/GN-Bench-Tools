"""Shared A* reference-trajectory construction for navigation oracles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

DEFAULT_DAGGER_FUTURE_ACTIONS = 32
DEFAULT_DAGGER_RESAMPLE_STEP_M = 0.15
DEFAULT_DAGGER_STOP_RADIUS_M = 1.5
DEFAULT_DAGGER_HEADING_LOOKAHEAD_M = 0.5
DEFAULT_DAGGER_YAW_SMOOTH_WINDOW = 9


class TrajectoryPlanningError(RuntimeError):
    """Raised when an A* reference trajectory cannot be constructed."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class SmoothedAStarTrajectory:
    """Fixed-horizon world trajectory produced from a smoothed A* path."""

    positions: list[np.ndarray]
    rotations: list[np.ndarray]
    path_pixels: list[tuple[int, int]]
    world_polyline: list[np.ndarray]
    reason: str
    metadata: dict[str, Any]


def build_smoothed_astar_trajectory(
    *,
    sim,
    start_position,
    start_rotation,
    goal_position,
    horizon: int = DEFAULT_DAGGER_FUTURE_ACTIONS,
    step_m: float = DEFAULT_DAGGER_RESAMPLE_STEP_M,
    stop_radius_m: float = DEFAULT_DAGGER_STOP_RADIUS_M,
    stop_aware: bool = True,
    heading_lookahead_m: float = DEFAULT_DAGGER_HEADING_LOOKAHEAD_M,
    yaw_smooth_window: int = DEFAULT_DAGGER_YAW_SMOOTH_WINDOW,
) -> SmoothedAStarTrajectory:
    """Plan, smooth, resample, and orient a fixed-horizon A* trajectory."""

    horizon = int(horizon)
    step_m = float(step_m)
    stop_radius_m = max(0.0, float(stop_radius_m))
    heading_lookahead_m = max(0.0, float(heading_lookahead_m))
    yaw_smooth_window = int(yaw_smooth_window)
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    if step_m <= 0.0:
        raise ValueError("step_m must be positive")
    if goal_position is None or len(goal_position) < 2:
        raise TrajectoryPlanningError("missing_goal_position")

    start_position = _as_xyz(start_position)
    start_rotation = np.asarray(start_rotation, dtype=np.float32).reshape(-1)
    goal_xy = np.asarray(goal_position[:2], dtype=np.float32)

    path_pixels = _plan_smoothed_path_pixels(
        sim=sim,
        start_world_xy=start_position[:2],
        goal_world_xy=goal_xy,
    )
    if not path_pixels:
        raise TrajectoryPlanningError("astar_empty_path")

    z = float(start_position[2])
    smoothed_positions = _pixels_to_world_positions(
        sim=sim,
        path_pixels=path_pixels,
        z=z,
    )
    world_polyline = [start_position.copy(), *smoothed_positions]
    positions = _resample_world_path(
        world_polyline,
        num_points=horizon + 1,
        step_m=step_m,
    )

    path_length = _path_length(world_polyline)
    stop_offset = -1
    stop_aware_modified = False
    stop_distance_along_path = None
    if stop_aware and stop_radius_m > 0.0:
        stop_distance_along_path = max(0.0, path_length - stop_radius_m)
        stop_offset = int(math.ceil(stop_distance_along_path / step_m))
        if stop_offset <= horizon:
            positions = _freeze_positions_from_index(positions, stop_offset)
            stop_aware_modified = True

    rotations = _rotations_from_path_positions(
        positions,
        start_rotation=start_rotation,
        heading_lookahead_m=heading_lookahead_m,
        yaw_smooth_window=yaw_smooth_window,
    )
    required_length = float(horizon) * step_m
    if stop_aware_modified:
        reason = "ok_stop_aware_astar_resampled"
    elif path_length + 1e-6 < required_length:
        reason = "ok_astar_resampled_padded_at_goal"
    else:
        reason = "ok_astar_world_resampled"

    polyline_step = _distance_stats(world_polyline)
    future_step = _distance_stats(positions)
    metadata = {
        "oracle_type": "astar_world_resampled",
        "astar_resample_step_m": step_m,
        "stop_aware": bool(stop_aware),
        "stop_radius_m": stop_radius_m,
        "stop_offset": stop_offset,
        "stop_aware_modified": stop_aware_modified,
        "stop_distance_along_path_m": stop_distance_along_path,
        "astar_smoothed_keypoints": len(path_pixels),
        "astar_world_polyline_points": len(world_polyline),
        "astar_sampled_points": len(positions),
        "astar_polyline_step_m_mean": polyline_step["mean"],
        "astar_polyline_step_m_median": polyline_step["median"],
        "astar_path_length_m": path_length,
        "future_step_m_mean": future_step["mean"],
        "future_step_m_median": future_step["median"],
        "heading_lookahead_m": heading_lookahead_m,
        "yaw_smooth_window": yaw_smooth_window,
    }
    return SmoothedAStarTrajectory(
        positions=positions,
        rotations=rotations,
        path_pixels=path_pixels,
        world_polyline=world_polyline,
        reason=reason,
        metadata=metadata,
    )


def deduplicate_path_positions(
    positions: Sequence[np.ndarray], *, tolerance: float = 1e-6
) -> list[np.ndarray]:
    """Remove consecutive duplicate positions from a sampled trajectory."""

    unique: list[np.ndarray] = []
    for position in positions:
        point = _as_xyz(position)
        if unique and float(np.linalg.norm(point[:2] - unique[-1][:2])) <= tolerance:
            continue
        unique.append(point)
    return unique


def _plan_smoothed_path_pixels(*, sim, start_world_xy, goal_world_xy):
    start_world = np.array(
        [start_world_xy[0], start_world_xy[1], 0.0], dtype=np.float32
    )
    goal_world = np.array(
        [goal_world_xy[0], goal_world_xy[1], 0.0], dtype=np.float32
    )
    start_px = sim.transform_from_world_to_pixel(start_world)
    goal_px = sim.transform_from_world_to_pixel(goal_world)
    try:
        raw_path = sim._astar_with_fallback_margin(start_px, goal_px)
        if hasattr(sim, "_smooth_path"):
            raw_path = sim._smooth_path(raw_path)
    except Exception as exc:
        raise TrajectoryPlanningError(f"astar_failed:{exc}") from exc
    return list(raw_path or [])


def _pixels_to_world_positions(*, sim, path_pixels, z: float) -> list[np.ndarray]:
    positions = []
    for pixel in path_pixels:
        wx, wy = sim.transform_from_pixel_to_world(pixel)[:2]
        positions.append(np.array([wx, wy, z], dtype=np.float32))
    return positions


def _resample_world_path(
    points: Sequence[np.ndarray], *, num_points: int, step_m: float
) -> list[np.ndarray]:
    if num_points <= 0:
        return []

    cleaned = deduplicate_path_positions(points)
    if not cleaned:
        return [np.zeros(3, dtype=np.float32) for _ in range(num_points)]
    if len(cleaned) == 1:
        return [cleaned[-1].copy() for _ in range(num_points)]

    points_np = np.stack(cleaned, axis=0)
    segment_lengths = np.linalg.norm(points_np[1:, :2] - points_np[:-1, :2], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])
    if total_length <= 1e-6:
        return [points_np[-1].copy() for _ in range(num_points)]

    sampled = []
    segment_index = 0
    for index in range(num_points):
        target = min(float(index) * step_m, total_length)
        while (
            segment_index + 1 < len(cumulative) - 1
            and cumulative[segment_index + 1] < target
        ):
            segment_index += 1
        seg_start = cumulative[segment_index]
        seg_end = cumulative[segment_index + 1]
        alpha = 0.0 if seg_end <= seg_start else (target - seg_start) / (seg_end - seg_start)
        point = (
            points_np[segment_index] * (1.0 - alpha)
            + points_np[segment_index + 1] * alpha
        )
        sampled.append(point.astype(np.float32))
    return sampled


def _freeze_positions_from_index(
    positions: Sequence[np.ndarray], stop_offset: int
) -> list[np.ndarray]:
    frozen = [_as_xyz(position) for position in positions]
    if not frozen:
        return frozen
    offset = max(0, min(int(stop_offset), len(frozen) - 1))
    stop_position = frozen[offset].copy()
    for index in range(offset, len(frozen)):
        frozen[index] = stop_position.copy()
    return frozen


def _rotations_from_path_positions(
    positions: Sequence[np.ndarray],
    *,
    start_rotation: np.ndarray,
    heading_lookahead_m: float,
    yaw_smooth_window: int,
) -> list[np.ndarray]:
    if not positions:
        return []

    start_forward = R.from_quat(start_rotation).apply(
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    start_yaw = float(math.atan2(start_forward[1], start_forward[0]))
    points = [_as_xyz(position) for position in positions]
    yaws = _path_yaws(points, start_yaw, heading_lookahead_m)
    yaws = _smooth_yaws(yaws, yaw_smooth_window)
    return [
        R.from_euler("z", float(yaw), degrees=False).as_quat().astype(np.float32)
        for yaw in yaws
    ]


def _path_yaws(
    points: Sequence[np.ndarray], start_yaw: float, heading_lookahead_m: float
) -> np.ndarray:
    if len(points) == 1:
        return np.asarray([start_yaw], dtype=np.float64)

    points_xy = np.asarray([point[:2] for point in points], dtype=np.float64)
    segment_lengths = np.linalg.norm(points_xy[1:] - points_xy[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    last_yaw = float(start_yaw)
    yaws = [last_yaw]
    for index in range(1, len(points)):
        if heading_lookahead_m > 1e-6:
            target_s = min(
                float(cumulative[-1]),
                float(cumulative[index]) + heading_lookahead_m,
            )
            if target_s > float(cumulative[index]) + 1e-8:
                target_xy = _point_at_s(points_xy, cumulative, target_s)
                delta = target_xy - points_xy[index]
            else:
                delta = points_xy[index] - points_xy[index - 1]
        elif index + 1 < len(points):
            delta = points_xy[index + 1] - points_xy[index]
        else:
            delta = points_xy[index] - points_xy[index - 1]
        if float(np.linalg.norm(delta)) > 1e-6:
            last_yaw = float(math.atan2(float(delta[1]), float(delta[0])))
        yaws.append(last_yaw)
    return np.asarray(yaws, dtype=np.float64)


def _point_at_s(points_xy: np.ndarray, cumulative: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, float(cumulative[-1])))
    index = int(np.searchsorted(cumulative, s, side="right") - 1)
    index = max(0, min(index, len(cumulative) - 2))
    denom = max(float(cumulative[index + 1] - cumulative[index]), 1e-12)
    alpha = (s - float(cumulative[index])) / denom
    return points_xy[index] * (1.0 - alpha) + points_xy[index + 1] * alpha


def _smooth_yaws(yaws: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1 or len(yaws) < 3:
        return yaws
    if window % 2 == 0:
        window += 1
    if len(yaws) < window:
        return yaws

    unwrapped = np.unwrap(np.asarray(yaws, dtype=np.float64))
    pad = window // 2
    kernel = np.concatenate(
        [np.arange(1, pad + 2), np.arange(pad, 0, -1)]
    ).astype(np.float64)
    kernel /= np.sum(kernel)
    smoothed = np.convolve(
        np.pad(unwrapped, (pad, pad), mode="edge"),
        kernel,
        mode="valid",
    )
    smoothed[0] = unwrapped[0]
    return smoothed


def _distance_stats(positions: Sequence[np.ndarray]) -> dict[str, float]:
    if len(positions) < 2:
        return {"mean": 0.0, "median": 0.0}
    points = np.asarray(positions, dtype=np.float32)
    distances = np.linalg.norm(points[1:, :2] - points[:-1, :2], axis=1)
    if distances.size == 0:
        return {"mean": 0.0, "median": 0.0}
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
    }


def _path_length(positions: Sequence[np.ndarray]) -> float:
    if len(positions) < 2:
        return 0.0
    points = np.asarray(positions, dtype=np.float32)
    distances = np.linalg.norm(points[1:, :2] - points[:-1, :2], axis=1)
    return float(np.sum(distances))


def _as_xyz(position) -> np.ndarray:
    point = np.asarray(position, dtype=np.float32).reshape(-1)
    if point.size < 3:
        point = np.pad(point, (0, 3 - point.size), mode="constant")
    return point[:3].astype(np.float32, copy=True)
