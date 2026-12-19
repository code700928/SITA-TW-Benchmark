"""Capacity-relaxed auxiliary optimization for seeding the root RMP.

The construction follows the support-seeding idea used by Bertsimas and
Paskov: solve a continuous problem with relaxed capacities, then turn the
nonzero support into a small, diverse set of target patterns.  The original
branch-and-price model and exact GPU pricing remain unchanged.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from instance import PatternContext


@dataclass(slots=True)
class AuxiliaryRmpResult:
    patterns: list[list[tuple[int, ...]]]
    candidate_count: int
    pattern_count: int
    solve_seconds: float
    fw_iterations: int
    objectives: list[float]
    alphas: tuple[float, ...]


def _candidate_burden(context: PatternContext) -> np.ndarray:
    """Return a cheap capacity-normalized resource burden for every quad."""

    capacity = np.maximum(context.resource_capacity, 1e-9)
    burden = 1.0 / capacity[context.quad_weapon]

    radar_count = int(context.radar_segment_offsets[-1])
    if radar_count:
        inverse = 1.0 / capacity[context.radar_offset : context.launch_offset]
        prefix = np.pad(np.cumsum(inverse), (1, 0))
        burden += (
            prefix[context.quad_segment_stop]
            - prefix[context.quad_segment_start]
        ) * context.target_channel_demand[context.quad_target]

    if context.launch_slots:
        inverse = (
            1.0 / capacity[context.launch_offset : context.attack_offset]
        ).reshape(context.weapon_num, context.launch_slots)
        prefix = np.pad(np.cumsum(inverse, axis=1), ((0, 0), (1, 0)))
        gap = context.weapon_launch_gap[context.quad_weapon]
        burden += (
            prefix[context.quad_weapon, context.quad_launch + gap]
            - prefix[context.quad_weapon, context.quad_launch]
        )

    burden += 1.0 / capacity[context.attack_offset + context.quad_attack]
    return burden


def _select_candidates(
    context: PatternContext, per_target: int
) -> np.ndarray:
    """Keep high-value, resource-efficient and resource-diverse quads."""

    burden = _candidate_burden(context)
    selected: list[int] = []
    for target in range(context.target_num):
        target_slice = context.target_slice(target)
        start, stop = target_slice.start, target_slice.stop
        count = stop - start
        if count <= per_target:
            selected.extend(range(start, stop))
            continue

        local = np.arange(count, dtype=np.int64)
        probability = context.quad_probability[target_slice]
        raw = context.target_value[target] * probability
        efficient = raw / (1.0 + burden[target_slice])
        keep: set[int] = set()

        # The two rankings protect both high-payoff and low-resource columns.
        half = max(1, per_target // 2)
        keep.update(np.argsort(-raw, kind="stable")[:half].tolist())
        keep.update(np.argsort(-efficient, kind="stable")[:half].tolist())

        # Add the best representative of each weapon and radar when possible.
        diversity_order = np.argsort(-efficient, kind="stable")
        seen_weapon: set[int] = set()
        seen_radar: set[int] = set()
        for idx in diversity_order:
            idx = int(idx)
            q = start + idx
            weapon = int(context.quad_weapon[q])
            radar = int(context.quad_radar[q])
            if weapon not in seen_weapon or radar not in seen_radar:
                keep.add(idx)
                seen_weapon.add(weapon)
                seen_radar.add(radar)
            if len(keep) >= per_target:
                break

        if len(keep) > per_target:
            ranked = sorted(
                keep,
                key=lambda idx: (-float(efficient[idx]), -float(raw[idx]), idx),
            )[:per_target]
        else:
            ranked = list(keep)
            if len(ranked) < per_target:
                for idx in diversity_order:
                    idx = int(idx)
                    if idx not in keep:
                        ranked.append(idx)
                    if len(ranked) >= per_target:
                        break
        selected.extend(start + int(idx) for idx in sorted(ranked))
    return np.asarray(selected, dtype=np.int64)


def _build_relaxed_matrix(
    context: PatternContext, candidates: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for col, global_quad in enumerate(candidates):
        target = int(context.quad_target[global_quad])
        local = int(global_quad - context.target_offsets[target])
        index, value = context.local_pattern_resources(target, (local,))
        rows.append(index)
        cols.append(np.full(index.size, col, dtype=np.int64))
        values.append(value)

    resource_matrix = sparse.coo_matrix(
        (
            np.concatenate(values) if values else np.empty(0),
            (
                np.concatenate(rows) if rows else np.empty(0, dtype=np.int64),
                np.concatenate(cols) if cols else np.empty(0, dtype=np.int64),
            ),
        ),
        shape=(context.resource_count, candidates.size),
    ).tocsr()
    target_matrix = sparse.coo_matrix(
        (
            np.ones(candidates.size, dtype=np.float64),
            (context.quad_target[candidates], np.arange(candidates.size)),
        ),
        shape=(context.target_num, candidates.size),
    ).tocsr()
    matrix = sparse.vstack((resource_matrix, target_matrix), format="csr")
    return matrix, np.concatenate(
        (context.resource_capacity, context.strike_limit.astype(np.float64))
    )


def _objective(
    context: PatternContext,
    candidates: np.ndarray,
    log_failure: np.ndarray,
    x: np.ndarray,
) -> float:
    aggregate = np.bincount(
        context.quad_target[candidates],
        weights=log_failure * x,
        minlength=context.target_num,
    )
    return float(np.sum(context.target_value * (1.0 - np.exp(aggregate))))


def _solve_relaxed_support(
    context: PatternContext,
    candidates: np.ndarray,
    matrix: sparse.csr_matrix,
    base_rhs: np.ndarray,
    alpha: float,
    gp: Any,
    max_iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, float, int]:
    """Solve the smooth concave relaxation by warm-started Frank-Wolfe."""

    model = gp.Model("auxiliary_rmp_support")
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Method = 1
    variables = model.addMVar(candidates.size, lb=0.0, ub=1.0, name="x")
    rhs = np.asarray(base_rhs, dtype=np.float64).copy()
    rhs[: context.resource_count] *= alpha
    rhs[context.resource_count :] *= alpha
    model.addMConstr(matrix, variables, "<", rhs)
    model.ModelSense = gp.GRB.MAXIMIZE

    probability = np.clip(context.quad_probability[candidates], 0.0, 1.0 - 1e-12)
    log_failure = np.log1p(-probability)
    target_of = context.quad_target[candidates]
    x = np.zeros(candidates.size, dtype=np.float64)

    iterations = 0
    for iteration in range(max_iterations):
        aggregate = np.bincount(
            target_of,
            weights=log_failure * x,
            minlength=context.target_num,
        )
        gradient = (
            -context.target_value[target_of]
            * np.exp(aggregate[target_of])
            * log_failure
        )
        variables.Obj = gradient
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            break
        extreme = np.asarray(variables.X, dtype=np.float64)
        direction = extreme - x
        gap = float(np.dot(gradient, direction))
        iterations = iteration + 1
        if gap <= tolerance * max(1.0, abs(_objective(context, candidates, log_failure, x))):
            break

        delta = np.bincount(
            target_of,
            weights=log_failure * direction,
            minlength=context.target_num,
        )

        def derivative(step: float) -> float:
            return float(
                np.sum(
                    -context.target_value
                    * np.exp(aggregate + step * delta)
                    * delta
                )
            )

        if derivative(1.0) >= 0.0:
            step = 1.0
        else:
            low, high = 0.0, 1.0
            for _ in range(40):
                middle = 0.5 * (low + high)
                if derivative(middle) > 0.0:
                    low = middle
                else:
                    high = middle
            step = 0.5 * (low + high)
        x += step * direction

    return x, _objective(context, candidates, log_failure, x), iterations


def _patterns_from_support(
    context: PatternContext,
    candidates: np.ndarray,
    supports: list[np.ndarray],
    patterns_per_target: int,
    support_threshold: float,
) -> list[list[tuple[int, ...]]]:
    result: list[list[tuple[int, ...]]] = []
    candidate_target = context.quad_target[candidates]

    for target in range(context.target_num):
        positions = np.flatnonzero(candidate_target == target)
        if positions.size == 0:
            result.append([])
            continue
        target_start = int(context.target_offsets[target])
        local = candidates[positions] - target_start
        cap = min(int(context.strike_limit[target]), int(local.size))
        probability = context.quad_probability[candidates[positions]]
        attacks = context.quad_attack[candidates[positions]]
        pattern_scores: dict[tuple[int, ...], float] = {}

        def consider(pattern: tuple[int, ...], score: float) -> None:
            pattern = tuple(sorted(int(value) for value in pattern))
            if not pattern or len(pattern) > cap:
                return
            if not context.pattern_locally_feasible(target, pattern):
                return
            pattern_scores[pattern] = max(pattern_scores.get(pattern, -math.inf), score)

        for support in supports:
            weights = support[positions]
            active = np.flatnonzero(weights > support_threshold)
            if active.size == 0:
                active = np.argsort(-weights, kind="stable")[: min(4, weights.size)]
            ranked = active[
                np.argsort(-weights[active], kind="stable")[: min(24, active.size)]
            ]
            for idx in ranked[:patterns_per_target]:
                idx = int(idx)
                consider((int(local[idx]),), float(weights[idx]) + 0.01 * float(probability[idx]))
            if cap >= 2:
                for left_pos, left in enumerate(ranked):
                    left = int(left)
                    for right_raw in ranked[left_pos + 1 :]:
                        right = int(right_raw)
                        if int(attacks[left]) == int(attacks[right]):
                            continue
                        pattern = (int(local[left]), int(local[right]))
                        score = (
                            float(weights[left] + weights[right])
                            + 0.01 * context.pattern_value(target, tuple(sorted(pattern)))
                        )
                        consider(pattern, score)

        # Probability-only candidates provide a deterministic fallback when a
        # relaxed solution gives one target zero support.
        for idx in np.argsort(-probability, kind="stable")[:patterns_per_target]:
            consider((int(local[idx]),), 1e-6 * float(probability[idx]))

        ordered = sorted(
            pattern_scores,
            key=lambda pattern: (
                -pattern_scores[pattern],
                -context.pattern_value(target, pattern),
                pattern,
            ),
        )
        result.append(ordered[:patterns_per_target])
    return result


def generate_auxiliary_initial_patterns(
    context: PatternContext,
    gp: Any,
    *,
    alphas: tuple[float, ...] = (1.5, 2.0),
    candidates_per_target: int = 96,
    patterns_per_target: int = 4,
    max_fw_iterations: int = 20,
    fw_tolerance: float = 1e-5,
    support_threshold: float = 1e-5,
) -> AuxiliaryRmpResult:
    """Generate an auxiliary optimization support pool for the initial RMP."""

    started = time.perf_counter()
    if gp is None:
        raise RuntimeError("auxiliary initial RMP requires gurobipy")
    if not alphas or any(alpha < 1.0 for alpha in alphas):
        raise ValueError("auxiliary relaxation alphas must all be at least 1")
    if candidates_per_target < 1 or patterns_per_target < 1:
        raise ValueError("auxiliary candidate and pattern limits must be positive")

    candidates = _select_candidates(context, candidates_per_target)
    matrix, rhs = _build_relaxed_matrix(context, candidates)
    supports: list[np.ndarray] = []
    objectives: list[float] = []
    total_iterations = 0
    for alpha in alphas:
        support, objective, iterations = _solve_relaxed_support(
            context,
            candidates,
            matrix,
            rhs,
            float(alpha),
            gp,
            max_fw_iterations,
            fw_tolerance,
        )
        supports.append(support)
        objectives.append(objective)
        total_iterations += iterations

    patterns = _patterns_from_support(
        context,
        candidates,
        supports,
        patterns_per_target,
        support_threshold,
    )
    return AuxiliaryRmpResult(
        patterns=patterns,
        candidate_count=int(candidates.size),
        pattern_count=int(sum(len(group) for group in patterns)),
        solve_seconds=time.perf_counter() - started,
        fw_iterations=total_iterations,
        objectives=objectives,
        alphas=tuple(float(alpha) for alpha in alphas),
    )
