"""Load MATLAB v7.3 S-WTA instances and build the target-pattern context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(slots=True)
class PatternContext:
    weapon_num: int
    target_num: int
    time_num: int
    radar_num: int
    target_value: np.ndarray
    strike_limit: np.ndarray
    resource_capacity: np.ndarray
    target_offsets: np.ndarray
    quad_target: np.ndarray
    quad_radar: np.ndarray
    quad_weapon: np.ndarray
    quad_launch: np.ndarray
    quad_probability: np.ndarray
    quad_begin: np.ndarray
    quad_end: np.ndarray
    quad_attack: np.ndarray
    quad_segment_start: np.ndarray
    quad_segment_stop: np.ndarray
    check_points: np.ndarray
    radar_segment_offsets: np.ndarray
    radar_offset: int
    launch_offset: int
    attack_offset: int
    launch_slots: int
    target_channel_demand: np.ndarray
    weapon_launch_gap: np.ndarray

    @property
    def quad_count(self) -> int:
        return int(self.quad_probability.size)

    @property
    def resource_count(self) -> int:
        return int(self.resource_capacity.size)

    def target_slice(self, target: int) -> slice:
        return slice(int(self.target_offsets[target]), int(self.target_offsets[target + 1]))

    def local_pattern_resources(
        self, target: int, local_pattern: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not local_pattern:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        start = int(self.target_offsets[target])
        indices: list[int] = []
        values: list[float] = []
        for local in local_pattern:
            q = start + int(local)
            weapon = int(self.quad_weapon[q])
            indices.append(weapon)
            values.append(1.0)
            segment_start = int(self.quad_segment_start[q])
            segment_stop = int(self.quad_segment_stop[q])
            if segment_stop > segment_start:
                segment_indices = self.radar_offset + np.arange(
                    segment_start, segment_stop, dtype=np.int64
                )
                indices.extend(segment_indices.tolist())
                values.extend(
                    [float(self.target_channel_demand[target])] * segment_indices.size
                )
            gap = int(self.weapon_launch_gap[weapon])
            if gap > 0:
                launch = int(self.quad_launch[q])
                launch_indices = self.launch_offset + weapon * self.launch_slots + np.arange(
                    launch, launch + gap, dtype=np.int64
                )
                indices.extend(launch_indices.tolist())
                values.extend([1.0] * launch_indices.size)
            indices.append(self.attack_offset + int(self.quad_attack[q]))
            values.append(1.0)
        idx = np.asarray(indices, dtype=np.int64)
        val = np.asarray(values, dtype=np.float64)
        unique, inverse = np.unique(idx, return_inverse=True)
        summed = np.zeros(unique.size, dtype=np.float64)
        np.add.at(summed, inverse, val)
        return unique, summed

    def pattern_value(self, target: int, local_pattern: tuple[int, ...]) -> float:
        if not local_pattern:
            return 0.0
        start = int(self.target_offsets[target])
        p = self.quad_probability[start + np.asarray(local_pattern, dtype=np.int64)]
        return float(self.target_value[target] * (1.0 - np.prod(1.0 - p)))

    def pattern_locally_feasible(
        self, target: int, local_pattern: tuple[int, ...], *, tolerance: float = 1e-10
    ) -> bool:
        """Return whether one target pattern respects every resource capacity.

        A selected pattern variable is one in every integer master solution.
        Therefore a pattern that overloads even one resource on its own can be
        fixed to zero without excluding an integer-feasible solution.  The GPU
        pricer applies the same test in vectorized form to unseen patterns.
        """

        resource_index, resource_value = self.local_pattern_resources(
            target, local_pattern
        )
        if resource_index.size == 0:
            return True
        return bool(
            np.all(
                resource_value
                <= self.resource_capacity[resource_index] + float(tolerance)
            )
        )


def _matlab_array(dataset: h5py.Dataset) -> np.ndarray:
    value = np.asarray(dataset)
    if value.ndim > 1:
        value = value.transpose(tuple(range(value.ndim - 1, -1, -1)))
    return value


def _scalar(group: h5py.Group, name: str, default: float | None = None) -> float:
    if name not in group:
        if default is None:
            raise KeyError(name)
        return float(default)
    return float(np.asarray(group[name]).reshape(-1)[0])


def _vector(group: h5py.Group, name: str) -> np.ndarray:
    return np.asarray(_matlab_array(group[name]), dtype=np.float64).reshape(-1)


def _optional_vector(
    group: h5py.Group, name: str, size: int, default: float
) -> np.ndarray:
    if name not in group:
        return np.full(size, default, dtype=np.float64)
    value = _vector(group, name)
    if value.size == 1:
        value = np.repeat(value, size)
    if value.size != size:
        raise ValueError(f"{name} has {value.size} values; expected {size}")
    return value


def _cell_arrays(handle: h5py.File, dataset: h5py.Dataset) -> list[np.ndarray]:
    refs = np.asarray(dataset).reshape(-1, order="F")
    return [np.asarray(_matlab_array(handle[ref]), dtype=np.float64) for ref in refs]


def load_pattern_context(
    path: str | Path,
    *,
    enforce_prediction_window: bool = True,
    decision_time: float = 10.0,
    prediction_valid_time: float = 100.0,
    radar_guidance_margin: float = 0.5,
) -> PatternContext:
    """Reproduce build_pattern_context_bp for the v7.3 benchmark snapshots."""

    path = Path(path).resolve()
    with h5py.File(path, "r") as handle:
        group = handle["inst"]
        weapon_probability = np.asarray(
            _matlab_array(group["weapon_pr_matrix"]), dtype=np.float64
        )
        if weapon_probability.ndim == 2:
            weapon_probability = weapon_probability[:, :, None]
        weapon_num, target_num, time_num = weapon_probability.shape
        radar_num = int(round(_scalar(group, "radar_num")))

        weapon_begin = (
            np.asarray(_matlab_array(group["weapon_tw_matrix"]), dtype=np.float64)
            if "weapon_tw_matrix" in group
            else None
        )
        weapon_end = (
            np.asarray(_matlab_array(group["weapon_et_matrix"]), dtype=np.float64)
            if "weapon_et_matrix" in group
            else None
        )
        has_weapon_time = weapon_begin is not None and weapon_end is not None
        if enforce_prediction_window and has_weapon_time:
            valid_weapon_time = (
                (weapon_begin >= decision_time)
                & (weapon_end <= prediction_valid_time)
                & (weapon_end > weapon_begin)
            )
        else:
            valid_weapon_time = np.ones_like(weapon_probability, dtype=bool)

        radar_probability = _cell_arrays(handle, group["radar_pr_cell"])
        radar_begin = _cell_arrays(handle, group["radar_tbegin_cell"])
        radar_end = _cell_arrays(handle, group["radar_tend_cell"])
        if len(radar_probability) != radar_num:
            raise ValueError("radar cell count does not match radar_num")

        target_value = _vector(group, "V_matrix")
        strike_limit = np.rint(_vector(group, "strike_constraint")).astype(np.int64)
        ammo = _vector(group, "danyao_constraint")
        radar_capacity = _optional_vector(group, "radar_constraint", radar_num, 0.0)
        target_channel_demand = _optional_vector(
            group, "target_channel_demand", target_num, 1.0
        )
        weapon_launch_gap = np.rint(
            _optional_vector(group, "weapon_launch_min_gap", weapon_num, 0.0)
        ).astype(np.int64)
        radar_window = (
            np.asarray(_matlab_array(group["radar_window"]), dtype=np.float64)
            if "radar_window" in group
            else None
        )

    raw_by_target: list[list[tuple[int, int, int, float, float, float, int]]] = [
        [] for _ in range(target_num)
    ]
    endpoints_by_radar: list[list[float]] = [[] for _ in range(radar_num)]
    for radar in range(radar_num):
        rp = radar_probability[radar]
        rb = radar_begin[radar]
        re = radar_end[radar]
        for weapon in range(weapon_num):
            for target in range(target_num):
                for launch in range(time_num):
                    if not valid_weapon_time[weapon, target, launch]:
                        continue
                    radar_p = float(rp[weapon, target, launch])
                    weapon_p = float(weapon_probability[weapon, target, launch])
                    if enforce_prediction_window and has_weapon_time:
                        begin = float(weapon_begin[weapon, target, launch] - radar_guidance_margin)
                        end = float(weapon_end[weapon, target, launch] + radar_guidance_margin)
                    else:
                        begin = float(rb[weapon, target, launch])
                        end = float(re[weapon, target, launch])
                    if radar_p <= 0.0 or weapon_p <= 0.0 or begin < 0.0 or end <= begin:
                        continue
                    if radar_window is not None:
                        if begin < radar_window[radar, 0] or end > radar_window[radar, 1]:
                            continue
                    attack_code = (weapon * target_num + target) * time_num + launch
                    raw_by_target[target].append(
                        (
                            radar,
                            weapon,
                            launch,
                            min(max(radar_p * weapon_p, 0.0), 1.0),
                            begin,
                            end,
                            attack_code,
                        )
                    )
                    endpoints_by_radar[radar].extend((begin, end))

    radar_segment_offsets = [0]
    radar_check_points: list[np.ndarray] = []
    for endpoints in endpoints_by_radar:
        points = np.unique(np.asarray(endpoints, dtype=np.float64))
        check = (
            (points[:-1] + points[1:]) * 0.5
            if points.size > 1
            else np.empty(0, dtype=np.float64)
        )
        radar_check_points.append(check)
        radar_segment_offsets.append(radar_segment_offsets[-1] + int(check.size))
    check_points = (
        np.concatenate(radar_check_points)
        if radar_check_points
        else np.empty(0, dtype=np.float64)
    )
    radar_segment_offsets_array = np.asarray(radar_segment_offsets, dtype=np.int64)
    radar_segment_count = int(radar_segment_offsets_array[-1])
    launch_slots = (
        time_num + int(weapon_launch_gap.max()) - 1
        if np.any(weapon_launch_gap > 0)
        else 0
    )

    attacks = sorted({q[6] for target_quads in raw_by_target for q in target_quads})
    attack_to_id = {code: index for index, code in enumerate(attacks)}
    radar_offset = weapon_num
    launch_offset = radar_offset + radar_segment_count
    attack_offset = launch_offset + weapon_num * launch_slots
    radar_capacity_rows = np.concatenate(
        [
            np.full(
                int(radar_segment_offsets_array[radar + 1] - radar_segment_offsets_array[radar]),
                radar_capacity[radar],
                dtype=np.float64,
            )
            for radar in range(radar_num)
        ]
    )
    resource_capacity = np.concatenate(
        [
            ammo,
            radar_capacity_rows,
            np.ones(weapon_num * launch_slots, dtype=np.float64),
            np.ones(len(attacks), dtype=np.float64),
        ]
    )

    target_offsets = [0]
    q_target: list[int] = []
    q_radar: list[int] = []
    q_weapon: list[int] = []
    q_launch: list[int] = []
    q_probability: list[float] = []
    q_begin: list[float] = []
    q_end: list[float] = []
    q_attack: list[int] = []
    q_segment_start: list[int] = []
    q_segment_stop: list[int] = []

    for target, target_quads in enumerate(raw_by_target):
        for radar, weapon, launch, probability, begin, end, attack_code in target_quads:
            radar_points = radar_check_points[radar]
            radar_base = int(radar_segment_offsets_array[radar])
            if radar_points.size:
                segment_start = radar_base + int(
                    np.searchsorted(radar_points, begin, side="left")
                )
                segment_stop = radar_base + int(
                    np.searchsorted(radar_points, end, side="left")
                )
            else:
                segment_start = radar_base
                segment_stop = radar_base
            attack = attack_to_id[attack_code]

            q_target.append(target)
            q_radar.append(radar)
            q_weapon.append(weapon)
            q_launch.append(launch)
            q_probability.append(probability)
            q_begin.append(begin)
            q_end.append(end)
            q_attack.append(attack)
            q_segment_start.append(segment_start)
            q_segment_stop.append(segment_stop)
        target_offsets.append(len(q_probability))

    return PatternContext(
        weapon_num=weapon_num,
        target_num=target_num,
        time_num=time_num,
        radar_num=radar_num,
        target_value=target_value,
        strike_limit=strike_limit,
        resource_capacity=resource_capacity,
        target_offsets=np.asarray(target_offsets, dtype=np.int64),
        quad_target=np.asarray(q_target, dtype=np.int32),
        quad_radar=np.asarray(q_radar, dtype=np.int16),
        quad_weapon=np.asarray(q_weapon, dtype=np.int16),
        quad_launch=np.asarray(q_launch, dtype=np.int16),
        quad_probability=np.asarray(q_probability, dtype=np.float64),
        quad_begin=np.asarray(q_begin, dtype=np.float64),
        quad_end=np.asarray(q_end, dtype=np.float64),
        quad_attack=np.asarray(q_attack, dtype=np.int32),
        quad_segment_start=np.asarray(q_segment_start, dtype=np.int32),
        quad_segment_stop=np.asarray(q_segment_stop, dtype=np.int32),
        check_points=np.asarray(check_points, dtype=np.float64),
        radar_segment_offsets=radar_segment_offsets_array,
        radar_offset=radar_offset,
        launch_offset=launch_offset,
        attack_offset=attack_offset,
        launch_slots=launch_slots,
        target_channel_demand=target_channel_demand,
        weapon_launch_gap=weapon_launch_gap,
    )
