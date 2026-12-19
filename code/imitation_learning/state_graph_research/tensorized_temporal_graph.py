"""Tensorized temporal-resource state graph for PSITA-TW.

The graph topology is compiled once for an instance.  Autoregressive decoding
then updates only dense state tensors on the selected device; it never rebuilds
nodes or edges and never loops over candidates in Python.

Node features intentionally follow the minimal feature contract:

* quad: current marginal gain, normalized guidance start, normalized guidance end;
* interceptor: current remaining ammunition count;
* interceptor-time: normalized interval start/end and current occupancy;
* sensor-time: normalized interval start/end and current remaining channels;
* target: remaining interception count, remaining value, survival probability.

Every interceptor and every sensor owns an independent sequence of time nodes.
The flattened GPU indices are accompanied by owner tensors, so equal local
interval indices belonging to different resources remain different nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_set_ranker import (
    _continuous_channel_cache,
    _weapon_transfer_intervals,
)


EPS = 1e-8

QUAD_FEATURES = (
    "normalized_current_marginal_gain",
    "normalized_guidance_start_time",
    "normalized_guidance_end_time",
)
INTERCEPTOR_FEATURES = ("current_remaining_ammunition_count",)
INTERCEPTOR_TIME_FEATURES = (
    "normalized_interval_start_time",
    "normalized_interval_end_time",
    "current_occupied_binary",
)
SENSOR_TIME_FEATURES = (
    "normalized_interval_start_time",
    "normalized_interval_end_time",
    "current_remaining_channel_count",
)
TARGET_FEATURES = (
    "current_remaining_interception_count",
    "current_remaining_target_value",
    "current_survival_probability",
)
REDESIGNED_QUAD_FEATURES = (
    "normalized_current_target_value",
    "interception_probability",
)
REDESIGNED_INTERCEPTOR_FEATURES = ("normalized_remaining_ammunition",)
REDESIGNED_INTERCEPTOR_TIME_FEATURES = ("current_occupied_binary",)
COLLAPSED_INTERCEPTOR_TIME_FEATURES = (
    "current_occupied_binary",
    "normalized_remaining_ammunition",
)
REDESIGNED_SENSOR_TIME_FEATURES = ("normalized_remaining_channel_count",)


def _as_1d(value: Any, length: int, *, fill: float = 0.0) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size == length:
        return array
    if array.size == 0:
        return np.full(length, fill, dtype=np.float32)
    return np.resize(array, length).astype(np.float32, copy=False)


def _time_normalizer(
    starts: np.ndarray,
    ends: np.ndarray,
    preferred_start: float | None = None,
    preferred_end: float | None = None,
) -> tuple[float, float]:
    finite = np.concatenate(
        [starts[np.isfinite(starts)], ends[np.isfinite(ends)]]
    )
    if (
        preferred_start is not None
        and preferred_end is not None
        and np.isfinite(preferred_start)
        and np.isfinite(preferred_end)
        and preferred_end > preferred_start
    ):
        origin = float(preferred_start)
        horizon = float(preferred_end)
    elif finite.size:
        origin = float(np.min(finite))
        horizon = float(np.max(finite))
    else:
        origin, horizon = 0.0, 1.0
    if horizon <= origin:
        horizon = origin + 1.0
    return origin, horizon


def _normalize_time(values: np.ndarray, origin: float, horizon: float) -> np.ndarray:
    return np.clip(
        (np.asarray(values, dtype=np.float32) - float(origin))
        / max(float(horizon - origin), EPS),
        0.0,
        1.0,
    ).astype(np.float32, copy=False)


def _padded_indices(rows: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    width = max(1, max((int(np.asarray(row).size) for row in rows), default=0))
    index = np.zeros((len(rows), width), dtype=np.int64)
    valid = np.zeros((len(rows), width), dtype=bool)
    for row_index, values in enumerate(rows):
        values = np.asarray(values, dtype=np.int64).reshape(-1)
        if values.size:
            index[row_index, : values.size] = values
            valid[row_index, : values.size] = True
    return index, valid


class TensorizedTemporalTopology(nn.Module):
    """Static instance topology and all precompiled incidence indices."""

    def __init__(
        self,
        case: MutableMapping[str, Any],
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        tuples = np.asarray(case["tuple"], dtype=np.int64).reshape(-1, 4) - 1
        quad_count = int(tuples.shape[0])
        sensor_count = int(np.asarray(case["radar_cap"]).size)
        interceptor_count = int(np.asarray(case["weapon_cap"]).size)
        target_count = int(np.asarray(case["target_value"]).size)

        sensor_raw = tuples[:, 0] if quad_count else np.zeros(0, dtype=np.int64)
        interceptor_raw = tuples[:, 1] if quad_count else np.zeros(0, dtype=np.int64)
        launch_raw = tuples[:, 2] if quad_count else np.zeros(0, dtype=np.int64)
        target_raw = tuples[:, 3] if quad_count else np.zeros(0, dtype=np.int64)
        sensor = np.clip(sensor_raw, 0, max(0, sensor_count - 1))
        interceptor = np.clip(interceptor_raw, 0, max(0, interceptor_count - 1))
        target = np.clip(target_raw, 0, max(0, target_count - 1))

        guidance_start = _as_1d(case.get("tb", ()), quad_count)
        guidance_end = _as_1d(case.get("te", ()), quad_count)
        decision_time = case.get("decision_generation_time")
        prediction_time = case.get("prediction_valid_time")
        guidance_origin, guidance_horizon = _time_normalizer(
            guidance_start,
            guidance_end,
            None if decision_time is None else float(decision_time),
            None if prediction_time is None else float(prediction_time),
        )
        guidance_start_norm = _normalize_time(
            guidance_start, guidance_origin, guidance_horizon
        )
        guidance_end_norm = _normalize_time(
            guidance_end, guidance_origin, guidance_horizon
        )

        channel = _continuous_channel_cache(case)
        sensor_segment_offsets = np.zeros(sensor_count + 1, dtype=np.int64)
        sensor_segment_owner: list[int] = []
        sensor_segment_start: list[float] = []
        sensor_segment_end: list[float] = []
        sensor_initial_left: list[float] = []
        for sensor_index in range(sensor_count):
            points = np.asarray(channel["breakpoints"][sensor_index], dtype=np.float32)
            remaining = np.asarray(
                channel["initial_remaining"][sensor_index], dtype=np.float32
            )
            segment_count = int(remaining.size)
            sensor_segment_offsets[sensor_index + 1] = (
                sensor_segment_offsets[sensor_index] + segment_count
            )
            if segment_count:
                sensor_segment_owner.extend([sensor_index] * segment_count)
                sensor_segment_start.extend(points[:-1].tolist())
                sensor_segment_end.extend(points[1:].tolist())
                sensor_initial_left.extend(remaining.tolist())

        sensor_span_start = np.asarray(channel["segment_start"], dtype=np.int64)
        sensor_span_stop = np.asarray(channel["segment_stop"], dtype=np.int64)
        sensor_span_valid = (
            (sensor_raw >= 0)
            & (sensor_raw < sensor_count)
            & (sensor_span_start >= 0)
            & (sensor_span_stop > sensor_span_start)
        )
        sensor_global_start = np.zeros(quad_count, dtype=np.int64)
        sensor_global_stop = np.zeros(quad_count, dtype=np.int64)
        if quad_count:
            sensor_global_start[sensor_span_valid] = (
                sensor_segment_offsets[sensor[sensor_span_valid]]
                + sensor_span_start[sensor_span_valid]
            )
            sensor_global_stop[sensor_span_valid] = (
                sensor_segment_offsets[sensor[sensor_span_valid]]
                + sensor_span_stop[sensor_span_valid]
            )
        sensor_pattern_key = np.column_stack(
            [
                sensor_raw,
                sensor_global_start,
                sensor_global_stop,
                np.asarray(channel["demand"], dtype=np.int64),
            ]
        )
        sensor_pattern, quad_sensor_pattern = np.unique(
            sensor_pattern_key, axis=0, return_inverse=True
        )
        sensor_pattern_rows = [
            np.arange(int(row[1]), int(row[2]), dtype=np.int64)
            if 0 <= int(row[0]) < sensor_count and int(row[2]) > int(row[1])
            else np.zeros(0, dtype=np.int64)
            for row in sensor_pattern
        ]
        sensor_pattern_segment, sensor_pattern_segment_valid = _padded_indices(
            sensor_pattern_rows
        )

        transfer_start, transfer_end = _weapon_transfer_intervals(case)
        transfer_start = np.asarray(transfer_start, dtype=np.float32).reshape(-1)
        transfer_end = np.asarray(transfer_end, dtype=np.float32).reshape(-1)
        transfer_origin, transfer_horizon = _time_normalizer(
            transfer_start, transfer_end
        )
        interceptor_segment_offsets = np.zeros(interceptor_count + 1, dtype=np.int64)
        interceptor_segment_owner: list[int] = []
        interceptor_segment_start: list[float] = []
        interceptor_segment_end: list[float] = []
        local_interceptor_points: list[np.ndarray] = []
        for interceptor_index in range(interceptor_count):
            local = np.flatnonzero(
                (interceptor_raw == interceptor_index)
                & np.isfinite(transfer_start)
                & np.isfinite(transfer_end)
                & (transfer_end > transfer_start)
            )
            if local.size:
                points = np.unique(
                    np.concatenate([transfer_start[local], transfer_end[local]])
                ).astype(np.float32)
            else:
                points = np.zeros(0, dtype=np.float32)
            local_interceptor_points.append(points)
            segment_count = max(0, int(points.size) - 1)
            interceptor_segment_offsets[interceptor_index + 1] = (
                interceptor_segment_offsets[interceptor_index] + segment_count
            )
            if segment_count:
                interceptor_segment_owner.extend([interceptor_index] * segment_count)
                interceptor_segment_start.extend(points[:-1].tolist())
                interceptor_segment_end.extend(points[1:].tolist())

        interceptor_span_valid = (
            (interceptor_raw >= 0)
            & (interceptor_raw < interceptor_count)
            & np.isfinite(transfer_start)
            & np.isfinite(transfer_end)
            & (transfer_end > transfer_start)
        )
        interceptor_global_start = np.zeros(quad_count, dtype=np.int64)
        interceptor_global_stop = np.zeros(quad_count, dtype=np.int64)
        for interceptor_index in range(interceptor_count):
            local = np.flatnonzero(
                interceptor_span_valid & (interceptor_raw == interceptor_index)
            )
            if not local.size:
                continue
            points = local_interceptor_points[interceptor_index]
            interceptor_global_start[local] = (
                interceptor_segment_offsets[interceptor_index]
                + np.searchsorted(points, transfer_start[local], side="left")
            )
            interceptor_global_stop[local] = (
                interceptor_segment_offsets[interceptor_index]
                + np.searchsorted(points, transfer_end[local], side="left")
            )
        interceptor_pattern_key = np.column_stack(
            [interceptor_raw, interceptor_global_start, interceptor_global_stop]
        )
        interceptor_pattern, quad_interceptor_pattern = np.unique(
            interceptor_pattern_key, axis=0, return_inverse=True
        )
        interceptor_pattern_rows = [
            np.arange(int(row[1]), int(row[2]), dtype=np.int64)
            if 0 <= int(row[0]) < interceptor_count and int(row[2]) > int(row[1])
            else np.zeros(0, dtype=np.int64)
            for row in interceptor_pattern
        ]
        interceptor_pattern_segment, interceptor_pattern_segment_valid = (
            _padded_indices(interceptor_pattern_rows)
        )

        identity_key = np.column_stack([interceptor_raw, target_raw, launch_raw])
        _, identity = np.unique(identity_key, axis=0, return_inverse=True)
        identity_count = int(np.max(identity, initial=-1)) + 1

        sensor_cap = np.asarray(case["radar_cap"], dtype=np.float32).reshape(-1)
        demand = np.asarray(channel["demand"], dtype=np.float32).reshape(-1)
        static_valid = (
            (sensor_raw >= 0)
            & (sensor_raw < sensor_count)
            & (interceptor_raw >= 0)
            & (interceptor_raw < interceptor_count)
            & (target_raw >= 0)
            & (target_raw < target_count)
            & (launch_raw >= 0)
            & np.isfinite(guidance_start)
            & np.isfinite(guidance_end)
            & (guidance_end > guidance_start)
            & sensor_span_valid
            & (demand >= 1.0)
            & (demand <= sensor_cap[sensor])
        )
        weapon_tb = case.get("weapon_tb")
        weapon_te = case.get("weapon_te")
        if weapon_tb is not None and weapon_te is not None:
            lower = float(case.get("decision_generation_time", guidance_origin))
            upper = float(case.get("prediction_valid_time", guidance_horizon))
            static_valid &= _as_1d(weapon_tb, quad_count) >= lower
            static_valid &= _as_1d(weapon_te, quad_count) <= upper
        radar_window = case.get("radar_window")
        if radar_window is not None:
            windows = np.asarray(radar_window, dtype=np.float32)
            if windows.ndim == 2 and windows.shape[1] >= 2 and windows.shape[0]:
                static_valid &= windows[sensor, 0] <= guidance_start
                static_valid &= windows[sensor, 1] >= guidance_end

        def register(name: str, value: Any, dtype: torch.dtype) -> None:
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype))

        register("quad_sensor", sensor, torch.long)
        register("quad_interceptor", interceptor, torch.long)
        register("quad_target", target, torch.long)
        register("quad_identity", identity, torch.long)
        register("quad_probability", _as_1d(case.get("pq", ()), quad_count), torch.float32)
        register("quad_guidance_start", guidance_start_norm, torch.float32)
        register("quad_guidance_end", guidance_end_norm, torch.float32)
        register("quad_channel_demand", demand, torch.float32)
        register("quad_static_valid", static_valid, torch.bool)
        register("quad_sensor_pattern", quad_sensor_pattern, torch.long)
        register("sensor_pattern_segment", sensor_pattern_segment, torch.long)
        register(
            "sensor_pattern_segment_valid", sensor_pattern_segment_valid, torch.bool
        )
        register("quad_interceptor_pattern", quad_interceptor_pattern, torch.long)
        register(
            "interceptor_pattern_segment", interceptor_pattern_segment, torch.long
        )
        register(
            "interceptor_pattern_segment_valid",
            interceptor_pattern_segment_valid,
            torch.bool,
        )

        sensor_segment_start_array = np.asarray(sensor_segment_start, dtype=np.float32)
        sensor_segment_end_array = np.asarray(sensor_segment_end, dtype=np.float32)
        register("sensor_segment_owner", sensor_segment_owner, torch.long)
        register(
            "sensor_segment_start",
            _normalize_time(
                sensor_segment_start_array, guidance_origin, guidance_horizon
            ),
            torch.float32,
        )
        register(
            "sensor_segment_end",
            _normalize_time(sensor_segment_end_array, guidance_origin, guidance_horizon),
            torch.float32,
        )
        register("sensor_initial_left", sensor_initial_left, torch.float32)

        interceptor_segment_start_array = np.asarray(
            interceptor_segment_start, dtype=np.float32
        )
        interceptor_segment_end_array = np.asarray(
            interceptor_segment_end, dtype=np.float32
        )
        register("interceptor_segment_owner", interceptor_segment_owner, torch.long)
        register(
            "interceptor_segment_start",
            _normalize_time(
                interceptor_segment_start_array, transfer_origin, transfer_horizon
            ),
            torch.float32,
        )
        register(
            "interceptor_segment_end",
            _normalize_time(
                interceptor_segment_end_array, transfer_origin, transfer_horizon
            ),
            torch.float32,
        )
        register(
            "interceptor_initial_left",
            np.asarray(case["weapon_cap"], dtype=np.float32).reshape(-1),
            torch.float32,
        )
        register(
            "target_initial_left",
            np.asarray(case["strike_cap"], dtype=np.float32).reshape(-1),
            torch.float32,
        )
        register(
            "target_value",
            np.asarray(case["target_value"], dtype=np.float32).reshape(-1),
            torch.float32,
        )

        self.sensor_count = sensor_count
        self.interceptor_count = interceptor_count
        self.target_count = target_count
        self.identity_count = max(1, identity_count)
        self.guidance_time_origin = guidance_origin
        self.guidance_time_horizon = guidance_horizon
        self.interceptor_time_origin = transfer_origin
        self.interceptor_time_horizon = transfer_horizon
        self.to(device)

    @property
    def quad_count(self) -> int:
        return int(self.quad_sensor.numel())

    @property
    def sensor_segment_count(self) -> int:
        return int(self.sensor_segment_owner.numel())

    @property
    def interceptor_segment_count(self) -> int:
        return int(self.interceptor_segment_owner.numel())

    @property
    def sensor_pattern_count(self) -> int:
        return int(self.sensor_pattern_segment.shape[0])

    @property
    def interceptor_pattern_count(self) -> int:
        return int(self.interceptor_pattern_segment.shape[0])

    @property
    def device(self) -> torch.device:
        return self.quad_sensor.device

    @property
    def feature_schema(self) -> dict[str, tuple[str, ...]]:
        return {
            "quad": QUAD_FEATURES,
            "interceptor": INTERCEPTOR_FEATURES,
            "interceptor_time": INTERCEPTOR_TIME_FEATURES,
            "sensor_time": SENSOR_TIME_FEATURES,
            "target": TARGET_FEATURES,
        }


@dataclass
class TensorizedTemporalState:
    """A batch of partial solutions stored entirely as device tensors."""

    topology: TensorizedTemporalTopology
    interceptor_left: torch.Tensor
    target_left: torch.Tensor
    target_survival: torch.Tensor
    sensor_segment_left: torch.Tensor
    interceptor_segment_occupied: torch.Tensor
    selected: torch.Tensor
    identity_used: torch.Tensor

    @classmethod
    def initial(
        cls,
        topology: TensorizedTemporalTopology,
        batch_size: int = 1,
    ) -> "TensorizedTemporalState":
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        repeat = lambda tensor: tensor.unsqueeze(0).expand(batch_size, -1).clone()
        device = topology.device
        return cls(
            topology=topology,
            interceptor_left=repeat(topology.interceptor_initial_left),
            target_left=repeat(topology.target_initial_left),
            target_survival=torch.ones(
                (batch_size, topology.target_count),
                dtype=torch.float32,
                device=device,
            ),
            sensor_segment_left=repeat(topology.sensor_initial_left),
            interceptor_segment_occupied=torch.zeros(
                (batch_size, topology.interceptor_segment_count),
                dtype=torch.float32,
                device=device,
            ),
            selected=torch.zeros(
                (batch_size, topology.quad_count),
                dtype=torch.bool,
                device=device,
            ),
            identity_used=torch.zeros(
                (batch_size, topology.identity_count),
                dtype=torch.bool,
                device=device,
            ),
        )

    @classmethod
    def from_selected(
        cls,
        topology: TensorizedTemporalTopology,
        selected_indices: Sequence[int] | torch.Tensor,
        *,
        validate: bool = True,
    ) -> "TensorizedTemporalState":
        """Build one residual state from a feasible selected set in one pass.

        This is used for BQ-style order-equivalent teacher states.  All state
        fields are obtained with bincount/scatter operations; no arbitrary
        ordering of the teacher quads is introduced.
        """
        state = cls.initial(topology, batch_size=1)
        selected = torch.as_tensor(
            selected_indices, dtype=torch.long, device=topology.device
        ).reshape(-1)
        if not selected.numel():
            return state
        if bool(((selected < 0) | (selected >= topology.quad_count)).any().item()):
            raise ValueError("selected_indices contains an out-of-range quad")
        selected = torch.unique(selected)
        state.selected[0, selected] = True

        interceptors = topology.quad_interceptor[selected]
        targets = topology.quad_target[selected]
        state.interceptor_left[0] -= torch.bincount(
            interceptors, minlength=topology.interceptor_count
        ).to(torch.float32)
        state.target_left[0] -= torch.bincount(
            targets, minlength=topology.target_count
        ).to(torch.float32)

        log_survival = state.target_survival.new_zeros(topology.target_count)
        log_survival.index_add_(
            0,
            targets,
            torch.log1p(-topology.quad_probability[selected].clamp(max=1.0 - EPS)),
        )
        state.target_survival[0] = torch.exp(log_survival)

        sensor_pattern = topology.quad_sensor_pattern[selected]
        sensor_index = topology.sensor_pattern_segment[sensor_pattern]
        sensor_valid = topology.sensor_pattern_segment_valid[sensor_pattern]
        sensor_delta = (
            topology.quad_channel_demand[selected].unsqueeze(1)
            * sensor_valid.to(torch.float32)
        )
        if topology.sensor_segment_count:
            state.sensor_segment_left[0].scatter_add_(
                0, sensor_index.reshape(-1), -sensor_delta.reshape(-1)
            )

        interceptor_pattern = topology.quad_interceptor_pattern[selected]
        interceptor_index = topology.interceptor_pattern_segment[
            interceptor_pattern
        ]
        interceptor_valid = topology.interceptor_pattern_segment_valid[
            interceptor_pattern
        ]
        if topology.interceptor_segment_count:
            state.interceptor_segment_occupied[0].scatter_add_(
                0,
                interceptor_index.reshape(-1),
                interceptor_valid.to(torch.float32).reshape(-1),
            )
        state.identity_used[0, topology.quad_identity[selected]] = True

        if validate:
            tolerance = 1e-6
            invalid = (
                bool((state.interceptor_left < -tolerance).any().item())
                or bool((state.target_left < -tolerance).any().item())
                or bool((state.sensor_segment_left < -tolerance).any().item())
                or bool((state.interceptor_segment_occupied > 1.0 + tolerance).any().item())
                or int(torch.unique(topology.quad_identity[selected]).numel())
                != int(selected.numel())
            )
            if invalid:
                raise ValueError("selected_indices is not a jointly feasible set")
        return state

    @property
    def batch_size(self) -> int:
        return int(self.interceptor_left.shape[0])

    def clone(self) -> "TensorizedTemporalState":
        return TensorizedTemporalState(
            topology=self.topology,
            interceptor_left=self.interceptor_left.clone(),
            target_left=self.target_left.clone(),
            target_survival=self.target_survival.clone(),
            sensor_segment_left=self.sensor_segment_left.clone(),
            interceptor_segment_occupied=self.interceptor_segment_occupied.clone(),
            selected=self.selected.clone(),
            identity_used=self.identity_used.clone(),
        )

    def index_select(
        self, indices: Sequence[int] | torch.Tensor
    ) -> "TensorizedTemporalState":
        """Select batch rows while keeping every residual-state tensor aligned."""
        index = torch.as_tensor(
            indices, dtype=torch.long, device=self.topology.device
        ).reshape(-1)
        return TensorizedTemporalState(
            topology=self.topology,
            interceptor_left=self.interceptor_left.index_select(0, index),
            target_left=self.target_left.index_select(0, index),
            target_survival=self.target_survival.index_select(0, index),
            sensor_segment_left=self.sensor_segment_left.index_select(0, index),
            interceptor_segment_occupied=self.interceptor_segment_occupied.index_select(
                0, index
            ),
            selected=self.selected.index_select(0, index),
            identity_used=self.identity_used.index_select(0, index),
        )

    def feasible_mask(self) -> torch.Tensor:
        """Exact batched mask using only gather/reduction tensor operations."""
        topology = self.topology
        interceptor_ok = self.interceptor_left[:, topology.quad_interceptor] > 0
        target_ok = self.target_left[:, topology.quad_target] > 0
        identity_ok = ~self.identity_used[:, topology.quad_identity]

        if topology.sensor_segment_count:
            channel = self.sensor_segment_left[:, topology.sensor_pattern_segment]
            channel = channel.masked_fill(
                ~topology.sensor_pattern_segment_valid.unsqueeze(0), torch.inf
            )
            pattern_minimum = channel.amin(dim=2)
            channel_ok = (
                pattern_minimum[:, topology.quad_sensor_pattern] + EPS
                >= topology.quad_channel_demand
            )
        else:
            channel_ok = torch.zeros_like(self.selected)

        if topology.interceptor_segment_count:
            occupied = self.interceptor_segment_occupied[
                :, topology.interceptor_pattern_segment
            ]
            pattern_overlap = (
                (occupied > 0)
                & topology.interceptor_pattern_segment_valid.unsqueeze(0)
            ).any(dim=2)
            interval_ok = ~pattern_overlap[:, topology.quad_interceptor_pattern]
        else:
            interval_ok = torch.ones_like(self.selected)

        return (
            topology.quad_static_valid.unsqueeze(0)
            & interceptor_ok
            & target_ok
            & identity_ok
            & channel_ok
            & interval_ok
            & (~self.selected)
        )

    def feature_tensors(
        self,
        feature_variant: str = "baseline_temporal",
        include_resource_nodes: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Materialize the requested node features without CPU transfers."""
        topology = self.topology
        survival_for_quad = self.target_survival[:, topology.quad_target]
        current_target_values = (
            topology.target_value.unsqueeze(0) * self.target_survival
        )
        target_value_scale = current_target_values.max(dim=1, keepdim=True).values.clamp_min(EPS)
        normalized_target_values = current_target_values / target_value_scale
        current_target_value = current_target_values[:, topology.quad_target]
        marginal = (
            current_target_value
            * topology.quad_probability.unsqueeze(0)
        )
        if feature_variant == "normalized_resource_no_interval":
            quad = torch.stack(
                [
                    normalized_target_values[:, topology.quad_target],
                    topology.quad_probability.unsqueeze(0).expand(
                        self.batch_size, -1
                    ),
                ],
                dim=2,
            )
            interceptor = (
                self.interceptor_left
                / topology.interceptor_initial_left.unsqueeze(0).clamp_min(EPS)
            ).unsqueeze(2)
            if topology.interceptor_segment_count:
                occupied = (self.interceptor_segment_occupied > 0).to(torch.float32)
                if include_resource_nodes:
                    interceptor_time = occupied.unsqueeze(2)
                else:
                    normalized_ammunition = (
                        self.interceptor_left
                        / topology.interceptor_initial_left.unsqueeze(0).clamp_min(EPS)
                    )[:, topology.interceptor_segment_owner]
                    interceptor_time = torch.stack(
                        [occupied, normalized_ammunition], dim=2
                    )
            else:
                interceptor_time_features = (
                    REDESIGNED_INTERCEPTOR_TIME_FEATURES
                    if include_resource_nodes
                    else COLLAPSED_INTERCEPTOR_TIME_FEATURES
                )
                interceptor_time = self.interceptor_left.new_zeros(
                    (
                        self.batch_size,
                        0,
                        len(interceptor_time_features),
                    )
                )
            if topology.sensor_segment_count:
                sensor_time = (
                    self.sensor_segment_left
                    / topology.sensor_initial_left.unsqueeze(0).clamp_min(EPS)
                ).unsqueeze(2)
            else:
                sensor_time = self.interceptor_left.new_zeros(
                    (self.batch_size, 0, len(REDESIGNED_SENSOR_TIME_FEATURES))
                )
        elif feature_variant == "baseline_temporal":
            positive = (marginal > 0) & topology.quad_static_valid.unsqueeze(0)
            denominator = (
                (marginal * positive).sum(dim=1, keepdim=True)
                / positive.sum(dim=1, keepdim=True).clamp_min(1)
            ).clamp_min(EPS)
            quad = torch.stack(
                [
                    marginal / denominator,
                    topology.quad_guidance_start.unsqueeze(0).expand(
                        self.batch_size, -1
                    ),
                    topology.quad_guidance_end.unsqueeze(0).expand(
                        self.batch_size, -1
                    ),
                ],
                dim=2,
            )
            interceptor = self.interceptor_left.unsqueeze(2)
            if topology.interceptor_segment_count:
                interceptor_time = torch.stack(
                    [
                        topology.interceptor_segment_start.unsqueeze(0).expand(
                            self.batch_size, -1
                        ),
                        topology.interceptor_segment_end.unsqueeze(0).expand(
                            self.batch_size, -1
                        ),
                        (self.interceptor_segment_occupied > 0).to(torch.float32),
                    ],
                    dim=2,
                )
            else:
                interceptor_time = self.interceptor_left.new_zeros(
                    (self.batch_size, 0, len(INTERCEPTOR_TIME_FEATURES))
                )
            if topology.sensor_segment_count:
                sensor_time = torch.stack(
                    [
                        topology.sensor_segment_start.unsqueeze(0).expand(
                            self.batch_size, -1
                        ),
                        topology.sensor_segment_end.unsqueeze(0).expand(
                            self.batch_size, -1
                        ),
                        self.sensor_segment_left,
                    ],
                    dim=2,
                )
            else:
                sensor_time = self.interceptor_left.new_zeros(
                    (self.batch_size, 0, len(SENSOR_TIME_FEATURES))
                )
        else:
            raise ValueError(f"Unknown feature variant: {feature_variant}")

        if feature_variant == "normalized_resource_no_interval":
            target_count_feature = (
                self.target_left
                / topology.target_initial_left.unsqueeze(0).clamp_min(EPS)
            )
            target_value_feature = normalized_target_values
        else:
            target_count_feature = self.target_left
            target_value_feature = current_target_values
        target = torch.stack(
            [target_count_feature, target_value_feature, self.target_survival], dim=2
        )
        return {
            "quad_x": quad,
            "interceptor_x": interceptor,
            "interceptor_time_x": interceptor_time,
            "sensor_time_x": sensor_time,
            "target_x": target,
        }

    def apply_actions(
        self,
        actions: torch.Tensor,
        active: torch.Tensor | None = None,
        feasible_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply one action per batch row with scatter updates on the device.

        Returns a Boolean vector identifying rows whose requested action was
        feasible and therefore applied.  Infeasible or inactive rows are no-ops.
        """
        topology = self.topology
        actions = torch.as_tensor(
            actions, dtype=torch.long, device=topology.device
        ).reshape(-1)
        if actions.numel() != self.batch_size:
            raise ValueError("actions must contain exactly one index per batch row")
        if active is None:
            active = torch.ones(
                self.batch_size, dtype=torch.bool, device=topology.device
            )
        else:
            active = torch.as_tensor(
                active, dtype=torch.bool, device=topology.device
            ).reshape(-1)
        in_range = (actions >= 0) & (actions < topology.quad_count)
        safe = actions.clamp(0, max(0, topology.quad_count - 1))
        rows = torch.arange(self.batch_size, device=topology.device)
        if feasible_mask is None:
            feasible_mask = self.feasible_mask()
        elif feasible_mask.shape != self.selected.shape:
            raise ValueError("feasible_mask must have shape [batch_size, quad_count]")
        feasible = feasible_mask[rows, safe]
        applied = active & in_range & feasible
        weight = applied.to(torch.float32).unsqueeze(1)

        interceptor = topology.quad_interceptor[safe].unsqueeze(1)
        target = topology.quad_target[safe].unsqueeze(1)
        identity = topology.quad_identity[safe].unsqueeze(1)
        self.interceptor_left.scatter_add_(1, interceptor, -weight)
        self.target_left.scatter_add_(1, target, -weight)

        old_survival = self.target_survival.gather(1, target)
        failure = 1.0 - topology.quad_probability[safe].unsqueeze(1) * weight
        self.target_survival.scatter_(1, target, old_survival * failure)

        sensor_pattern = topology.quad_sensor_pattern[safe]
        sensor_index = topology.sensor_pattern_segment[sensor_pattern]
        sensor_valid = (
            topology.sensor_pattern_segment_valid[sensor_pattern]
            & applied.unsqueeze(1)
        )
        sensor_delta = (
            topology.quad_channel_demand[safe].unsqueeze(1)
            * sensor_valid.to(torch.float32)
        )
        if topology.sensor_segment_count:
            self.sensor_segment_left.scatter_add_(
                1, sensor_index, -sensor_delta
            )

        interceptor_pattern = topology.quad_interceptor_pattern[safe]
        interceptor_index = topology.interceptor_pattern_segment[interceptor_pattern]
        interceptor_valid = (
            topology.interceptor_pattern_segment_valid[interceptor_pattern]
            & applied.unsqueeze(1)
        )
        if topology.interceptor_segment_count:
            self.interceptor_segment_occupied.scatter_add_(
                1, interceptor_index, interceptor_valid.to(torch.float32)
            )

        previous_selected = self.selected.gather(1, safe.unsqueeze(1))
        self.selected.scatter_(
            1, safe.unsqueeze(1), previous_selected | applied.unsqueeze(1)
        )
        previous_identity = self.identity_used.gather(1, identity)
        self.identity_used.scatter_(
            1, identity, previous_identity | applied.unsqueeze(1)
        )
        return applied

    def objective(self) -> torch.Tensor:
        return (
            (1.0 - self.target_survival)
            * self.topology.target_value.unsqueeze(0)
        ).sum(dim=1)


def _group_mean(
    values: torch.Tensor,
    group: torch.Tensor,
    group_count: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, _, hidden = values.shape
    if group_count <= 0:
        return values.new_zeros((batch, 0, hidden))
    if mask is None:
        weight = values.new_ones(values.shape[:2])
    else:
        weight = mask.to(values.dtype)
    output = values.new_zeros((batch, group_count, hidden))
    count = values.new_zeros((batch, group_count, 1))
    output.index_add_(1, group, values * weight.unsqueeze(2))
    count.index_add_(1, group, weight.unsqueeze(2))
    return output / count.clamp_min(1.0)


def _pattern_to_time_mean(
    quad_values: torch.Tensor,
    quad_pattern: torch.Tensor,
    pattern_segment: torch.Tensor,
    pattern_segment_valid: torch.Tensor,
    segment_count: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Average feasible quad messages at every incident time segment."""
    batch, _, hidden = quad_values.shape
    pattern_count = int(pattern_segment.shape[0])
    if segment_count <= 0:
        return quad_values.new_zeros((batch, 0, hidden))
    if pattern_count <= 0:
        return quad_values.new_zeros((batch, segment_count, hidden))

    weight = mask.to(quad_values.dtype)
    pattern_sum = quad_values.new_zeros((batch, pattern_count, hidden))
    pattern_weight = quad_values.new_zeros((batch, pattern_count, 1))
    pattern_sum.index_add_(1, quad_pattern, quad_values * weight.unsqueeze(2))
    pattern_weight.index_add_(1, quad_pattern, weight.unsqueeze(2))

    pattern_index = torch.arange(
        pattern_count, device=quad_values.device, dtype=torch.long
    ).unsqueeze(1).expand_as(pattern_segment)
    edge_pattern = pattern_index[pattern_segment_valid]
    edge_segment = pattern_segment[pattern_segment_valid]
    output = quad_values.new_zeros((batch, segment_count, hidden))
    count = quad_values.new_zeros((batch, segment_count, 1))
    output.index_add_(1, edge_segment, pattern_sum[:, edge_pattern])
    count.index_add_(1, edge_segment, pattern_weight[:, edge_pattern])
    return output / count.clamp_min(1.0)


class _BatchedPriorAttention(nn.Module):
    """Tensorized group attention with a positive, state-dependent prior.

    The learned residual is initialized to zero.  Consequently, the initial
    aggregation is exactly the normalized prior-weighted mean, while training
    can learn source--destination compatibility corrections without discarding
    the useful engineering prior.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.source = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.xavier_uniform_(self.source.weight)
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.zeros_(self.score.weight)

    def forward(
        self,
        values: torch.Tensor,
        group: torch.Tensor,
        query: torch.Tensor,
        prior: torch.Tensor,
        group_count: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, item_count, hidden = values.shape
        if group_count <= 0:
            return values.new_zeros((batch, 0, hidden))
        if item_count == 0:
            return values.new_zeros((batch, group_count, hidden))
        valid = (
            values.new_ones((batch, item_count), dtype=torch.bool)
            if mask is None
            else mask.to(dtype=torch.bool, device=values.device)
        )
        residual = self.score(
            torch.tanh(self.source(values) + self.query(query[:, group]))
        ).squeeze(2)
        log_prior = torch.log(
            prior.to(device=values.device, dtype=residual.dtype).clamp_min(1e-8)
        )
        logits = residual + log_prior
        expanded_group = group.unsqueeze(0).expand(batch, -1)
        negative_infinity = torch.full_like(logits, -torch.inf)
        safe_logits = torch.where(valid, logits, negative_infinity)
        group_max = logits.new_full((batch, group_count), -torch.inf)
        group_max.scatter_reduce_(
            1, expanded_group, safe_logits, reduce="amax", include_self=True
        )
        selected_max = group_max.gather(1, expanded_group)
        shifted = torch.where(valid, logits - selected_max, torch.zeros_like(logits))
        weight = torch.where(valid, torch.exp(shifted), torch.zeros_like(logits))
        denominator = weight.new_zeros((batch, group_count))
        denominator.index_add_(1, group, weight)
        alpha = (
            weight / denominator.gather(1, expanded_group).clamp_min(1e-8)
        ).to(values.dtype)
        output = values.new_zeros((batch, group_count, hidden))
        output.index_add_(1, group, values * alpha.unsqueeze(2))
        return output


def _padded_node_mean(
    node_values: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    batch = int(node_values.shape[0])
    quad_count = int(index.shape[0])
    hidden = int(node_values.shape[2]) if node_values.ndim == 3 else 0
    if node_values.shape[1] == 0:
        return node_values.new_zeros((batch, quad_count, hidden))
    gathered = node_values[:, index]
    weight = valid.to(node_values.dtype).unsqueeze(0).unsqueeze(3)
    return (gathered * weight).sum(dim=2) / weight.sum(dim=2).clamp_min(1.0)


class _FeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class TensorizedTemporalHGNN(nn.Module):
    """Lightweight resource-incidence HGNN with fully batched inference."""

    def __init__(
        self,
        hidden_dim: int = 96,
        layers: int = 2,
        dropout: float = 0.0,
        aggregation_mode: str = "mean",
        include_time_nodes: bool = True,
        include_resource_nodes: bool = True,
        enable_message_passing: bool = True,
        feature_variant: str = "baseline_temporal",
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        self.hidden_dim = hidden_dim
        self.layers = int(layers)
        self.include_time_nodes = bool(include_time_nodes)
        self.include_resource_nodes = bool(include_resource_nodes)
        self.enable_message_passing = bool(enable_message_passing)
        self.feature_variant = str(feature_variant)
        if not self.include_resource_nodes:
            if not self.include_time_nodes:
                raise ValueError("resource-node ablation requires time nodes")
            if self.feature_variant != "normalized_resource_no_interval":
                raise ValueError(
                    "resource-node ablation requires normalized_resource_no_interval"
                )
        if self.feature_variant == "baseline_temporal":
            quad_features = QUAD_FEATURES
            interceptor_features = INTERCEPTOR_FEATURES
            interceptor_time_features = INTERCEPTOR_TIME_FEATURES
            sensor_time_features = SENSOR_TIME_FEATURES
        elif self.feature_variant == "normalized_resource_no_interval":
            quad_features = REDESIGNED_QUAD_FEATURES
            interceptor_features = REDESIGNED_INTERCEPTOR_FEATURES
            interceptor_time_features = (
                REDESIGNED_INTERCEPTOR_TIME_FEATURES
                if self.include_resource_nodes
                else COLLAPSED_INTERCEPTOR_TIME_FEATURES
            )
            sensor_time_features = REDESIGNED_SENSOR_TIME_FEATURES
        else:
            raise ValueError(f"Unknown feature variant: {feature_variant}")
        self.aggregation_mode = str(aggregation_mode).lower()
        if self.aggregation_mode not in (
            "mean",
            "learned_attention",
            "utility_pressure_attention",
        ):
            raise ValueError(f"Unknown aggregation mode: {aggregation_mode}")
        self.quad_encoder = _FeatureEncoder(len(quad_features), hidden_dim)
        self.interceptor_encoder = (
            _FeatureEncoder(len(interceptor_features), hidden_dim)
            if self.include_resource_nodes
            else None
        )
        self.interceptor_time_encoder = (
            _FeatureEncoder(len(interceptor_time_features), hidden_dim)
            if self.include_time_nodes
            else None
        )
        self.sensor_time_encoder = (
            _FeatureEncoder(len(sensor_time_features), hidden_dim)
            if self.include_time_nodes
            else None
        )
        self.target_encoder = _FeatureEncoder(len(TARGET_FEATURES), hidden_dim)
        self.sensor_seed = (
            nn.Parameter(torch.zeros(1, 1, hidden_dim))
            if self.include_resource_nodes
            else None
        )

        def update(input_blocks: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(input_blocks * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )

        resource_update_blocks = 3 if self.include_time_nodes else 2
        quad_context_blocks = (
            (7 if self.include_time_nodes else 5)
            if self.include_resource_nodes
            else 5
        )
        self.interceptor_update = nn.ModuleList(
            [update(resource_update_blocks) for _ in range(self.layers)]
            if self.include_resource_nodes and self.enable_message_passing
            else []
        )
        self.sensor_update = nn.ModuleList(
            [update(resource_update_blocks) for _ in range(self.layers)]
            if self.include_resource_nodes and self.enable_message_passing
            else []
        )
        self.interceptor_time_update = nn.ModuleList(
            [update(2) for _ in range(self.layers)]
            if (
                self.enable_message_passing
                and self.include_time_nodes
                and not self.include_resource_nodes
            )
            else []
        )
        self.sensor_time_update = nn.ModuleList(
            [update(2) for _ in range(self.layers)]
            if (
                self.enable_message_passing
                and self.include_time_nodes
                and not self.include_resource_nodes
            )
            else []
        )
        self.target_update = nn.ModuleList(
            [update(2) for _ in range(self.layers)]
            if self.enable_message_passing
            else []
        )
        self.quad_update = nn.ModuleList(
            [update(quad_context_blocks) for _ in range(self.layers)]
            if self.enable_message_passing
            else []
        )
        if self.enable_message_passing and self.aggregation_mode in (
            "learned_attention",
            "utility_pressure_attention",
        ):
            self.quad_attention = nn.ModuleDict(
                {
                    name: nn.ModuleList(
                        [_BatchedPriorAttention(hidden_dim) for _ in range(self.layers)]
                    )
                    for name in (
                        ("interceptor", "sensor", "target")
                        if self.include_resource_nodes
                        else ("target",)
                    )
                }
            )
            self.time_attention = (
                nn.ModuleDict(
                    {
                        name: nn.ModuleList(
                            [
                                _BatchedPriorAttention(hidden_dim)
                                for _ in range(self.layers)
                            ]
                        )
                        for name in ("interceptor", "sensor")
                    }
                )
                if self.include_time_nodes and self.include_resource_nodes
                else nn.ModuleDict()
            )
        else:
            self.quad_attention = nn.ModuleDict()
            self.time_attention = nn.ModuleDict()
        if self.enable_message_passing:
            self.score = nn.Sequential(
                nn.Linear(quad_context_blocks * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            local_context_blocks = quad_context_blocks - 1
            no_mp_width = max(hidden_dim, int(round(3.5 * hidden_dim)))
            self.score = nn.Sequential(
                nn.Linear(local_context_blocks * hidden_dim, no_mp_width),
                nn.SiLU(),
                nn.Linear(no_mp_width, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(
        self,
        state: TensorizedTemporalState,
        feasible_mask: torch.Tensor | None = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        topology = state.topology
        features = state.feature_tensors(
            self.feature_variant,
            include_resource_nodes=self.include_resource_nodes,
        )
        quad = self.quad_encoder(features["quad_x"])
        target = self.target_encoder(features["target_x"])
        if self.include_resource_nodes:
            assert self.interceptor_encoder is not None
            assert self.sensor_seed is not None
            interceptor = self.interceptor_encoder(features["interceptor_x"])
            sensor = self.sensor_seed.expand(
                state.batch_size, topology.sensor_count, -1
            )
        else:
            interceptor = None
            sensor = None
        if self.include_time_nodes:
            assert self.interceptor_time_encoder is not None
            assert self.sensor_time_encoder is not None
            interceptor_time = self.interceptor_time_encoder(
                features["interceptor_time_x"]
            )
            sensor_time = self.sensor_time_encoder(features["sensor_time_x"])
            interceptor_pattern_time = _padded_node_mean(
                interceptor_time,
                topology.interceptor_pattern_segment,
                topology.interceptor_pattern_segment_valid,
            )
            sensor_pattern_time = _padded_node_mean(
                sensor_time,
                topology.sensor_pattern_segment,
                topology.sensor_pattern_segment_valid,
            )
            local_interceptor_time = interceptor_pattern_time[
                :, topology.quad_interceptor_pattern
            ]
            local_sensor_time = sensor_pattern_time[:, topology.quad_sensor_pattern]
        else:
            interceptor_time = None
            sensor_time = None
            local_interceptor_time = None
            local_sensor_time = None
        if feasible_mask is None:
            feasible_mask = state.feasible_mask()
        remaining = feasible_mask & topology.quad_static_valid.unsqueeze(0)
        time_state_index = 2 if self.feature_variant == "baseline_temporal" else 0
        if self.feature_variant == "baseline_temporal":
            utility_prior = features["quad_x"][:, :, 0].clamp_min(1e-8)
        else:
            utility_prior = (
                features["quad_x"][:, :, 0] * features["quad_x"][:, :, 1]
            ).clamp_min(1e-8)
        if self.include_time_nodes:
            interceptor_pressure_prior = (
                1.0
                + features["interceptor_time_x"][:, :, time_state_index].clamp(
                    0.0, 1.0
                )
            )
            sensor_pressure_prior = (
                1.0
                + features["sensor_time_x"][:, :, time_state_index].clamp_min(0.0)
            ).reciprocal()
        else:
            interceptor_pressure_prior = None
            sensor_pressure_prior = None
        # ``learned_attention`` retains a purely learned graph-attention
        # mechanism.  The utility/pressure factors belong to this project's
        # supervised HGNN variant and are deliberately disabled for the
        # mechanism-faithful Cybernetics GNN+PPO adapter.
        if self.aggregation_mode == "learned_attention":
            utility_prior = torch.ones_like(utility_prior)
            if self.include_time_nodes:
                assert interceptor_pressure_prior is not None
                assert sensor_pressure_prior is not None
                interceptor_pressure_prior = torch.ones_like(
                    interceptor_pressure_prior
                )
                sensor_pressure_prior = torch.ones_like(sensor_pressure_prior)

        if not self.enable_message_passing:
            output_parts = [quad]
            if self.include_resource_nodes:
                assert interceptor is not None
                assert sensor is not None
                output_parts.extend(
                    [
                        interceptor[:, topology.quad_interceptor],
                        sensor[:, topology.quad_sensor],
                    ]
                )
            output_parts.append(target[:, topology.quad_target])
            if self.include_time_nodes:
                assert local_interceptor_time is not None
                assert local_sensor_time is not None
                output_parts.extend([local_interceptor_time, local_sensor_time])
            logits = self.score(torch.cat(output_parts, dim=2)).squeeze(2)
            if return_embeddings:
                embeddings = {"quad": quad, "target": target}
                if self.include_resource_nodes:
                    embeddings["interceptor"] = interceptor
                    embeddings["sensor"] = sensor
                if self.include_time_nodes:
                    embeddings["interceptor_time"] = interceptor_time
                    embeddings["sensor_time"] = sensor_time
                return logits, embeddings
            return logits

        for layer in range(self.layers):
            if self.aggregation_mode in ("learned_attention", "utility_pressure_attention"):
                if self.include_time_nodes and self.include_resource_nodes:
                    assert interceptor is not None
                    assert sensor is not None
                    assert interceptor_time is not None
                    assert sensor_time is not None
                    assert interceptor_pressure_prior is not None
                    assert sensor_pressure_prior is not None
                    interceptor_time_by_owner = self.time_attention["interceptor"][
                        layer
                    ](
                        interceptor_time,
                        topology.interceptor_segment_owner,
                        interceptor,
                        interceptor_pressure_prior,
                        topology.interceptor_count,
                    )
                    sensor_time_by_owner = self.time_attention["sensor"][layer](
                        sensor_time,
                        topology.sensor_segment_owner,
                        sensor,
                        sensor_pressure_prior,
                        topology.sensor_count,
                    )
                if self.include_resource_nodes:
                    assert interceptor is not None
                    assert sensor is not None
                    by_interceptor = self.quad_attention["interceptor"][layer](
                        quad,
                        topology.quad_interceptor,
                        interceptor,
                        utility_prior,
                        topology.interceptor_count,
                        remaining,
                    )
                    by_sensor = self.quad_attention["sensor"][layer](
                        quad,
                        topology.quad_sensor,
                        sensor,
                        utility_prior,
                        topology.sensor_count,
                        remaining,
                    )
                by_target = self.quad_attention["target"][layer](
                    quad,
                    topology.quad_target,
                    target,
                    utility_prior,
                    topology.target_count,
                    remaining,
                )
            else:
                if self.include_time_nodes and self.include_resource_nodes:
                    assert interceptor_time is not None
                    assert sensor_time is not None
                    interceptor_time_by_owner = _group_mean(
                        interceptor_time,
                        topology.interceptor_segment_owner,
                        topology.interceptor_count,
                    )
                    sensor_time_by_owner = _group_mean(
                        sensor_time,
                        topology.sensor_segment_owner,
                        topology.sensor_count,
                    )
                if self.include_resource_nodes:
                    by_interceptor = _group_mean(
                        quad,
                        topology.quad_interceptor,
                        topology.interceptor_count,
                        remaining,
                    )
                    by_sensor = _group_mean(
                        quad,
                        topology.quad_sensor,
                        topology.sensor_count,
                        remaining,
                    )
                by_target = _group_mean(
                    quad,
                    topology.quad_target,
                    topology.target_count,
                    remaining,
                )
            if not self.include_resource_nodes:
                assert interceptor_time is not None
                assert sensor_time is not None
                by_interceptor_time = _pattern_to_time_mean(
                    quad,
                    topology.quad_interceptor_pattern,
                    topology.interceptor_pattern_segment,
                    topology.interceptor_pattern_segment_valid,
                    topology.interceptor_segment_count,
                    remaining,
                )
                by_sensor_time = _pattern_to_time_mean(
                    quad,
                    topology.quad_sensor_pattern,
                    topology.sensor_pattern_segment,
                    topology.sensor_pattern_segment_valid,
                    topology.sensor_segment_count,
                    remaining,
                )
                interceptor_time = interceptor_time + self.interceptor_time_update[
                    layer
                ](torch.cat([interceptor_time, by_interceptor_time], dim=2))
                sensor_time = sensor_time + self.sensor_time_update[layer](
                    torch.cat([sensor_time, by_sensor_time], dim=2)
                )
                interceptor_pattern_time = _padded_node_mean(
                    interceptor_time,
                    topology.interceptor_pattern_segment,
                    topology.interceptor_pattern_segment_valid,
                )
                sensor_pattern_time = _padded_node_mean(
                    sensor_time,
                    topology.sensor_pattern_segment,
                    topology.sensor_pattern_segment_valid,
                )
                local_interceptor_time = interceptor_pattern_time[
                    :, topology.quad_interceptor_pattern
                ]
                local_sensor_time = sensor_pattern_time[
                    :, topology.quad_sensor_pattern
                ]
            if self.include_resource_nodes:
                assert interceptor is not None
                assert sensor is not None
                interceptor_parts = [interceptor]
                sensor_parts = [sensor]
                if self.include_time_nodes:
                    interceptor_parts.append(interceptor_time_by_owner)
                    sensor_parts.append(sensor_time_by_owner)
                interceptor_parts.append(by_interceptor)
                sensor_parts.append(by_sensor)
                interceptor = interceptor + self.interceptor_update[layer](
                    torch.cat(interceptor_parts, dim=2)
                )
                sensor = sensor + self.sensor_update[layer](
                    torch.cat(sensor_parts, dim=2)
                )
            target = target + self.target_update[layer](
                torch.cat([target, by_target], dim=2)
            )
            quad_parts = [quad]
            if self.include_resource_nodes:
                assert interceptor is not None
                assert sensor is not None
                quad_parts.extend(
                    [
                        interceptor[:, topology.quad_interceptor],
                        sensor[:, topology.quad_sensor],
                    ]
                )
            quad_parts.append(target[:, topology.quad_target])
            if self.include_time_nodes:
                assert local_interceptor_time is not None
                assert local_sensor_time is not None
                quad_parts.extend([local_interceptor_time, local_sensor_time])
            quad_parts.append(by_target[:, topology.quad_target])
            quad_context = torch.cat(quad_parts, dim=2)
            quad = quad + self.quad_update[layer](quad_context)

        if self.aggregation_mode in ("learned_attention", "utility_pressure_attention"):
            final_by_target = self.quad_attention["target"][-1](
                quad,
                topology.quad_target,
                target,
                utility_prior,
                topology.target_count,
                remaining,
            )
        else:
            final_by_target = _group_mean(
                quad,
                topology.quad_target,
                topology.target_count,
                remaining,
            )
        output_parts = [quad]
        if self.include_resource_nodes:
            assert interceptor is not None
            assert sensor is not None
            output_parts.extend(
                [
                    interceptor[:, topology.quad_interceptor],
                    sensor[:, topology.quad_sensor],
                ]
            )
        output_parts.append(target[:, topology.quad_target])
        if self.include_time_nodes:
            assert local_interceptor_time is not None
            assert local_sensor_time is not None
            output_parts.extend([local_interceptor_time, local_sensor_time])
        output_parts.append(final_by_target[:, topology.quad_target])
        output_context = torch.cat(output_parts, dim=2)
        logits = self.score(output_context).squeeze(2)
        if return_embeddings:
            embeddings = {"quad": quad, "target": target}
            if self.include_resource_nodes:
                assert interceptor is not None
                assert sensor is not None
                embeddings["interceptor"] = interceptor
                embeddings["sensor"] = sensor
            if self.include_time_nodes:
                embeddings["interceptor_time"] = interceptor_time
                embeddings["sensor_time"] = sensor_time
            return logits, embeddings
        return logits


@torch.inference_mode()
def tensorized_greedy_decode(
    model: TensorizedTemporalHGNN,
    topology: TensorizedTemporalTopology,
    *,
    batch_size: int = 1,
    max_steps: int | None = None,
    use_amp: bool = True,
) -> TensorizedTemporalState:
    """Run batched autoregressive construction without CPU state rebuilding."""
    state = TensorizedTemporalState.initial(topology, batch_size=batch_size)
    if max_steps is None:
        max_steps = int(
            min(
                float(topology.interceptor_initial_left.sum().item()),
                float(topology.target_initial_left.sum().item()),
            )
        )
    active = torch.ones(batch_size, dtype=torch.bool, device=topology.device)
    model.eval()
    amp_enabled = bool(use_amp and topology.device.type == "cuda")
    for _ in range(max(0, int(max_steps))):
        feasible = state.feasible_mask()
        active = active & feasible.any(dim=1)
        if not bool(active.any().item()):
            break
        with torch.autocast(
            device_type=topology.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(state, feasible_mask=feasible)
        actions = logits.float().masked_fill(~feasible, -torch.inf).argmax(dim=1)
        state.apply_actions(actions, active=active, feasible_mask=feasible)
    return state


@torch.inference_mode()
def tensorized_beam_decode(
    model: TensorizedTemporalHGNN,
    topology: TensorizedTemporalTopology,
    *,
    beam_width: int = 8,
    max_steps: int | None = None,
    use_amp: bool = True,
) -> tuple[TensorizedTemporalState, dict[str, int | str | bool]]:
    """GPU-batched beam search with ``K`` actions expanded from ``K`` beams.

    Neural cumulative log probability retains the top partial solutions.  The
    returned terminal beam is the retained solution with the largest true
    objective.  Network inference, candidate ranking, parent gathering, and
    residual-state updates all remain device tensor operations.
    """
    beam_width = int(beam_width)
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    if beam_width == 1:
        state = tensorized_greedy_decode(
            model,
            topology,
            batch_size=1,
            max_steps=max_steps,
            use_amp=use_amp,
        )
        return state, {
            "steps": int(state.selected.sum(dim=1).max().item()),
            "expanded_candidates": int(state.selected.sum().item()),
            "max_active_beams": 1,
            "beam_width": 1,
            "score": "greedy_logit",
            "tensor_parallel": True,
        }

    state = TensorizedTemporalState.initial(topology, batch_size=1)
    beam_scores = torch.zeros(1, dtype=torch.float32, device=topology.device)
    if max_steps is None:
        max_steps = int(
            min(
                float(topology.interceptor_initial_left.sum().item()),
                float(topology.target_initial_left.sum().item()),
            )
        )
    model.eval()
    amp_enabled = bool(use_amp and topology.device.type == "cuda")
    best_state: TensorizedTemporalState | None = None
    best_objective = -math.inf
    best_path_score = -math.inf
    steps = 0
    expanded_candidates = 0
    max_active_beams = 1

    for step in range(max(0, int(max_steps))):
        feasible = state.feasible_mask()
        expandable = feasible.any(dim=1)

        terminal = ~expandable
        if bool(terminal.any().item()):
            objectives = state.objective().masked_fill(~terminal, -torch.inf)
            terminal_index = int(objectives.argmax().item())
            terminal_objective = float(objectives[terminal_index].item())
            terminal_score = float(beam_scores[terminal_index].item())
            if (
                terminal_objective > best_objective
                or (
                    math.isclose(terminal_objective, best_objective)
                    and terminal_score > best_path_score
                )
            ):
                best_state = state.index_select([terminal_index])
                best_objective = terminal_objective
                best_path_score = terminal_score

        if not bool(expandable.any().item()):
            break
        if not bool(expandable.all().item()):
            active_index = torch.nonzero(expandable, as_tuple=False).reshape(-1)
            state = state.index_select(active_index)
            beam_scores = beam_scores.index_select(0, active_index)
            feasible = feasible.index_select(0, active_index)

        with torch.autocast(
            device_type=topology.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(state, feasible_mask=feasible)
        masked_logits = logits.float().masked_fill(~feasible, -torch.inf)
        branch_count = min(beam_width, int(topology.quad_count))
        top_logits, top_actions = torch.topk(
            masked_logits, k=branch_count, dim=1
        )
        log_normalizer = torch.logsumexp(masked_logits, dim=1, keepdim=True)
        candidate_scores = (
            beam_scores.unsqueeze(1) + top_logits - log_normalizer
        )
        valid_candidates = torch.isfinite(top_logits)
        valid_count = int(valid_candidates.sum().item())
        if valid_count <= 0:
            break
        expanded_candidates += valid_count

        flattened_scores = candidate_scores.masked_fill(
            ~valid_candidates, -torch.inf
        ).reshape(-1)
        keep_count = min(beam_width, valid_count)
        next_scores, flattened_index = torch.topk(
            flattened_scores, k=keep_count
        )
        parent_index = torch.div(
            flattened_index, branch_count, rounding_mode="floor"
        )
        next_actions = top_actions.reshape(-1).index_select(
            0, flattened_index
        )
        parent_feasible = feasible.index_select(0, parent_index)
        state = state.index_select(parent_index)
        applied = state.apply_actions(
            next_actions, feasible_mask=parent_feasible
        )
        if not bool(applied.all().item()):
            raise RuntimeError("tensorized beam search selected an infeasible action")
        beam_scores = next_scores
        steps = step + 1
        max_active_beams = max(max_active_beams, int(state.batch_size))

    if state.batch_size:
        objectives = state.objective()
        active_index = int(objectives.argmax().item())
        active_objective = float(objectives[active_index].item())
        active_score = float(beam_scores[active_index].item())
        if (
            active_objective > best_objective
            or (
                math.isclose(active_objective, best_objective)
                and active_score > best_path_score
            )
        ):
            best_state = state.index_select([active_index])
            best_objective = active_objective
            best_path_score = active_score
    if best_state is None:
        raise RuntimeError("tensorized beam search produced no solution")
    return best_state, {
        "steps": int(steps),
        "expanded_candidates": int(expanded_candidates),
        "max_active_beams": int(max_active_beams),
        "beam_width": int(beam_width),
        "score": "cumulative_log_probability",
        "tensor_parallel": True,
    }

