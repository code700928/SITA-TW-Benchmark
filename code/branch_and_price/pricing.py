"""Exact target-pattern pricing with materialized and chunked GPU backends."""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from instance import PatternContext


@dataclass(slots=True)
class TargetBranch:
    forced: frozenset[int] = frozenset()
    forbidden: frozenset[int] = frozenset()


@dataclass(slots=True)
class TargetPrice:
    patterns: list[tuple[int, ...]]
    reduced_costs: list[float]
    complete: bool
    evaluations: int
    # A conservative upper bound on the largest reduced cost among all legal
    # patterns not present in ``existing`` when this pricing call started.
    # ``-inf`` denotes that no legal unseen pattern exists.
    actual_max_unseen_rc: float = -math.inf


@dataclass(slots=True)
class PricingBatch:
    targets: list[TargetPrice]
    wall_seconds: float
    pattern_evaluations: int

    @property
    def residual_upper_bounds(self) -> np.ndarray:
        """Per-target residual reduced-cost upper bounds in FP64."""
        return np.asarray(
            [price.actual_max_unseen_rc for price in self.targets],
            dtype=np.float64,
        )


@dataclass(slots=True)
class _TargetUniverse:
    indices: torch.Tensor
    values: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.values.numel())


@dataclass(slots=True)
class _ChunkedTargetUniverse:
    local_count: int
    cap: int
    pattern_upper: int


class GpuExactPricer:
    """Enumerate manageable size-0..3 target universes on the GPU.

    The enumeration is complete, so absence of an unseen positive reduced-cost
    pattern is a valid pricing certificate. Large cap-two/three universes use
    exhaustive bounded GPU chunks; only caps above three use the normal CPU DFS.
    """

    def __init__(
        self,
        context: PatternContext,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float64,
        max_materialized_patterns_per_target: int = 2_000_000,
        chunk_patterns: int = 262_144,
        use_problem_specific_cuts: bool = False,
        use_mathematical_cap2_pricing: bool = False,
        mathematical_cap2_candidate_limit: int = 64,
        mathematical_cap2_exact_heap: bool = False,
        use_additive_pair_screen: bool = False,
        paper_pricing_mode: str = "none",
        paper_identity_dominance: bool = False,
        paper_pricing_max_nodes: int = 512,
        paper_box_cardinality_bound: bool = False,
    ) -> None:
        self.context = context
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.dtype = dtype
        self.max_materialized_patterns_per_target = int(
            max_materialized_patterns_per_target
        )
        if self.max_materialized_patterns_per_target < 1:
            raise ValueError("max_materialized_patterns_per_target must be positive")
        self.chunk_patterns = int(chunk_patterns)
        if self.chunk_patterns < 1:
            raise ValueError("chunk_patterns must be positive")
        self.use_problem_specific_cuts = bool(use_problem_specific_cuts)
        self.use_mathematical_cap2_pricing = bool(use_mathematical_cap2_pricing)
        self.mathematical_cap2_candidate_limit = int(mathematical_cap2_candidate_limit)
        self.mathematical_cap2_exact_heap = bool(mathematical_cap2_exact_heap)
        self.use_additive_pair_screen = bool(use_additive_pair_screen)
        self.paper_pricer = None
        if paper_pricing_mode != "none":
            from paper_pricing import PaperPricer
            self.paper_pricer = PaperPricer(
                context, mode=paper_pricing_mode,
                dominance=paper_identity_dominance,
                local_cuts=self.use_problem_specific_cuts,
                max_nodes=paper_pricing_max_nodes,
                box_cardinality=paper_box_cardinality_bound,
            )
        if self.mathematical_cap2_candidate_limit < 2:
            raise ValueError("mathematical_cap2_candidate_limit must be at least two")
        self.mathematical_pricing_calls = 0
        self.mathematical_pricing_targets = 0
        self.mathematical_pair_evaluations = 0
        self.mathematical_pricing_hits = 0
        self.mathematical_pricing_fallbacks = 0
        self.cpu_fallback = CpuExactPricer(
            context, use_problem_specific_cuts=self.use_problem_specific_cuts
        )
        self._quad_probability = torch.as_tensor(
            context.quad_probability, device=self.device, dtype=dtype
        )
        self._quad_attack = torch.as_tensor(
            context.quad_attack, device=self.device, dtype=torch.int64
        )
        self._quad_target = torch.as_tensor(
            context.quad_target, device=self.device, dtype=torch.int64
        )
        self._quad_weapon = torch.as_tensor(
            context.quad_weapon, device=self.device, dtype=torch.int64
        )
        self._quad_radar = torch.as_tensor(
            context.quad_radar, device=self.device, dtype=torch.int64
        )
        self._quad_launch = torch.as_tensor(
            context.quad_launch, device=self.device, dtype=torch.int64
        )
        self._segment_start = torch.as_tensor(
            context.quad_segment_start, device=self.device, dtype=torch.int64
        )
        self._segment_stop = torch.as_tensor(
            context.quad_segment_stop, device=self.device, dtype=torch.int64
        )
        self._target_demand = torch.as_tensor(
            context.target_channel_demand, device=self.device, dtype=dtype
        )
        self._resource_capacity = torch.as_tensor(
            context.resource_capacity, device=self.device, dtype=dtype
        )
        self._weapon_launch_gap = torch.as_tensor(
            context.weapon_launch_gap, device=self.device, dtype=torch.int64
        )
        self._universes: list[_TargetUniverse | _ChunkedTargetUniverse | None] = []
        self.build_seconds = 0.0
        self.pattern_count = 0
        self.local_overload_patterns_filtered = 0
        self.chunked_pattern_upper = 0
        self.chunked_target_count = 0
        self._build_universes()

    @property
    def full_pricing_work_estimate(self) -> int:
        """Static pattern-count proxy for one complete target-pricing pass."""

        total = 0
        for target, universe in enumerate(self._universes):
            if isinstance(universe, _TargetUniverse):
                total += universe.count
            elif isinstance(universe, _ChunkedTargetUniverse):
                total += universe.pattern_upper
            else:
                target_slice = self.context.target_slice(target)
                count = target_slice.stop - target_slice.start
                cap = min(count, int(self.context.strike_limit[target]))
                total += sum(math.comb(count, size) for size in range(cap + 1))
        return int(total)

    def _local_overload_legal(
        self, target: int, patterns: torch.Tensor
    ) -> torch.Tensor:
        """Vectorized zero-RHS CG-cut test for size-zero-to-three patterns."""

        count = int(patterns.shape[0])
        size = int(patterns.shape[1])
        legal = torch.ones(count, device=self.device, dtype=torch.bool)
        if not self.use_problem_specific_cuts or size == 0 or count == 0:
            return legal

        target_slice = self.context.target_slice(target)
        global_patterns = patterns + int(target_slice.start)
        weapon = self._quad_weapon[global_patterns]
        radar = self._quad_radar[global_patterns]
        launch = self._quad_launch[global_patterns]
        attack = self._quad_attack[global_patterns]
        segment_start = self._segment_start[global_patterns]
        segment_stop = self._segment_stop[global_patterns]
        demand = float(self.context.target_channel_demand[target])
        tolerance = 1e-10

        first_weapon = weapon[:, 0]
        legal &= self._resource_capacity[first_weapon] + tolerance >= 1.0
        first_has_radar = segment_start[:, 0] < segment_stop[:, 0]
        first_radar_row = self.context.radar_offset + segment_start[:, 0]
        legal &= ~(
            first_has_radar
            & (self._resource_capacity[first_radar_row] + tolerance < demand)
        )
        if size < 2:
            return legal

        for left in range(size):
            for right in range(left + 1, size):
                same_weapon = weapon[:, left] == weapon[:, right]
                ammo_capacity = self._resource_capacity[weapon[:, left]]
                legal &= ~(same_weapon & (ammo_capacity + tolerance < 2.0))

                same_attack = attack[:, left] == attack[:, right]
                legal &= ~same_attack

                same_radar = radar[:, left] == radar[:, right]
                overlap = torch.maximum(
                    segment_start[:, left], segment_start[:, right]
                ) < torch.minimum(segment_stop[:, left], segment_stop[:, right])
                radar_row = self.context.radar_offset + segment_start[:, left]
                radar_capacity = self._resource_capacity[radar_row]
                legal &= ~(
                    same_radar
                    & overlap
                    & (radar_capacity + tolerance < 2.0 * demand)
                )

                gap = self._weapon_launch_gap[weapon[:, left]]
                launch_overlap = torch.maximum(
                    launch[:, left], launch[:, right]
                ) < torch.minimum(
                    launch[:, left] + gap, launch[:, right] + gap
                )
                legal &= ~(same_weapon & (gap > 0) & launch_overlap)

        if size == 3:
            all_same_weapon = (weapon[:, 0] == weapon[:, 1]) & (
                weapon[:, 0] == weapon[:, 2]
            )
            ammo_capacity = self._resource_capacity[weapon[:, 0]]
            legal &= ~(all_same_weapon & (ammo_capacity + tolerance < 3.0))

            all_same_radar = (radar[:, 0] == radar[:, 1]) & (
                radar[:, 0] == radar[:, 2]
            )
            common_start = torch.maximum(
                torch.maximum(segment_start[:, 0], segment_start[:, 1]),
                segment_start[:, 2],
            )
            common_stop = torch.minimum(
                torch.minimum(segment_stop[:, 0], segment_stop[:, 1]),
                segment_stop[:, 2],
            )
            radar_row = self.context.radar_offset + segment_start[:, 0]
            radar_capacity = self._resource_capacity[radar_row]
            legal &= ~(
                all_same_radar
                & (common_start < common_stop)
                & (radar_capacity + tolerance < 3.0 * demand)
            )
        return legal

    def _build_universes(self) -> None:
        started = time.perf_counter()
        for target in range(self.context.target_num):
            cap = int(self.context.strike_limit[target])
            target_slice = self.context.target_slice(target)
            n = target_slice.stop - target_slice.start
            effective_cap = min(cap, n)
            pattern_upper = sum(
                math.comb(n, size) for size in range(effective_cap + 1)
            )
            if cap > 3:
                self._universes.append(None)
                continue
            if pattern_upper > self.max_materialized_patterns_per_target:
                self._universes.append(
                    _ChunkedTargetUniverse(
                        local_count=n,
                        cap=effective_cap,
                        pattern_upper=pattern_upper,
                    )
                )
                self.chunked_pattern_upper += pattern_upper
                self.chunked_target_count += 1
                continue
            cap = min(cap, n)
            local = torch.arange(n, device=self.device, dtype=torch.int64)
            probability = self._quad_probability[target_slice]
            attack = self._quad_attack[target_slice]
            index_parts: list[torch.Tensor] = []
            value_parts: list[torch.Tensor] = []
            for size in range(cap + 1):
                if size == 0:
                    combo = torch.empty((1, 0), device=self.device, dtype=torch.int64)
                elif size == 1:
                    combo = local[:, None]
                else:
                    combo = torch.combinations(local, r=size)
                    combo_attack = attack[combo]
                    if size == 2:
                        legal = combo_attack[:, 0] != combo_attack[:, 1]
                    else:
                        legal = (
                            (combo_attack[:, 0] != combo_attack[:, 1])
                            & (combo_attack[:, 0] != combo_attack[:, 2])
                            & (combo_attack[:, 1] != combo_attack[:, 2])
                        )
                    combo = combo[legal]
                if self.use_problem_specific_cuts and combo.shape[0]:
                    overload_legal = self._local_overload_legal(target, combo)
                    self.local_overload_patterns_filtered += int(
                        combo.shape[0] - torch.count_nonzero(overload_legal).item()
                    )
                    combo = combo[overload_legal]
                padded = torch.full(
                    (combo.shape[0], 3), -1, device=self.device, dtype=torch.int32
                )
                if size:
                    padded[:, :size] = combo.to(torch.int32)
                    values = self.context.target_value[target] * (
                        1.0 - torch.prod(1.0 - probability[combo], dim=1)
                    )
                else:
                    values = torch.zeros(1, device=self.device, dtype=self.dtype)
                index_parts.append(padded)
                value_parts.append(values)
            universe = _TargetUniverse(
                indices=torch.cat(index_parts, dim=0),
                values=torch.cat(value_parts, dim=0),
            )
            self._universes.append(universe)
            self.pattern_count += universe.count
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.build_seconds = time.perf_counter() - started

    def _quad_costs_gpu(self, dual_resource: np.ndarray) -> torch.Tensor:
        context = self.context
        dual = torch.as_tensor(dual_resource, device=self.device, dtype=self.dtype)
        cost = dual[self._quad_weapon]
        radar_segment_count = int(context.radar_segment_offsets[-1])
        if radar_segment_count:
            radar_dual = dual[context.radar_offset : context.launch_offset]
            prefix = torch.nn.functional.pad(torch.cumsum(radar_dual, dim=0), (1, 0))
            radar_cost = (
                prefix[self._segment_stop] - prefix[self._segment_start]
            )
            cost = cost + radar_cost * self._target_demand[self._quad_target]
        if context.launch_slots:
            launch_end = context.attack_offset
            launch_dual = dual[context.launch_offset:launch_end].reshape(
                context.weapon_num, context.launch_slots
            )
            launch_prefix = torch.nn.functional.pad(
                torch.cumsum(launch_dual, dim=1), (1, 0)
            )
            gap = torch.as_tensor(
                context.weapon_launch_gap, device=self.device, dtype=torch.int64
            )[self._quad_weapon]
            cost = cost + (
                launch_prefix[self._quad_weapon, self._quad_launch + gap]
                - launch_prefix[self._quad_weapon, self._quad_launch]
            )
        cost = cost + dual[context.attack_offset + self._quad_attack]
        return cost

    def _quad_costs_cpu(self, dual_resource: np.ndarray) -> np.ndarray:
        context = self.context
        dual = np.asarray(dual_resource, dtype=np.float64)
        cost = dual[context.quad_weapon.astype(np.int64)].copy()
        radar_segment_count = int(context.radar_segment_offsets[-1])
        if radar_segment_count:
            radar_dual = dual[context.radar_offset : context.launch_offset]
            prefix = np.pad(np.cumsum(radar_dual), (1, 0))
            cost += (
                prefix[context.quad_segment_stop]
                - prefix[context.quad_segment_start]
            ) * context.target_channel_demand[context.quad_target]
        if context.launch_slots:
            launch_dual = dual[context.launch_offset : context.attack_offset].reshape(
                context.weapon_num, context.launch_slots
            )
            prefix = np.pad(np.cumsum(launch_dual, axis=1), ((0, 0), (1, 0)))
            gap = context.weapon_launch_gap[context.quad_weapon]
            cost += (
                prefix[context.quad_weapon, context.quad_launch + gap]
                - prefix[context.quad_weapon, context.quad_launch]
            )
        cost += dual[context.attack_offset + context.quad_attack]
        return cost

    def _mathematical_price_cap_two(
        self,
        target: int,
        quad_cost_cpu: np.ndarray,
        dual_target: float,
        branch: TargetBranch,
        existing: set[tuple[int, ...]],
        *,
        max_columns: int,
        tolerance: float,
    ) -> TargetPrice:
        """Bound-screen a cap-two target, with exact fallback when needed.

        Let ``a_q = v*p_q-c_q``.  For any pair ``(q,r)``, diminishing
        returns gives

            rc(q,r) <= a_q + a_r - dual_target.

        The additive bound either certifies the exact best pattern or limits a
        heuristic pass to a small top-ranked subset.  An inconclusive pass is
        explicitly marked incomplete so the caller can use the GPU pricer.
        """

        context = self.context
        target_slice = context.target_slice(target)
        n = target_slice.stop - target_slice.start
        cap = min(n, int(context.strike_limit[target]))
        forced = tuple(sorted(int(value) for value in branch.forced))
        forbidden = {int(value) for value in branch.forbidden}
        if (
            cap > 2
            or len(forced) > cap
            or set(forced) & forbidden
            or any(value < 0 or value >= n for value in forced)
        ):
            return TargetPrice([], [], False, 0, math.inf)

        probability = context.quad_probability[target_slice]
        attack = context.quad_attack[target_slice]
        if len({int(attack[local]) for local in forced}) != len(forced):
            return TargetPrice([], [], True, 1, -math.inf)
        cost = np.asarray(quad_cost_cpu[target_slice], dtype=np.float64)
        forced_attacks = {int(attack[local]) for local in forced}
        allowed = np.asarray(
            [
                local
                for local in range(n)
                if local not in forbidden
                and local not in forced
                and int(attack[local]) not in forced_attacks
            ],
            dtype=np.int64,
        )

        found: dict[tuple[int, ...], float] = {}
        best_rc = -math.inf
        evaluations = 0

        def consider(pattern: tuple[int, ...]) -> None:
            nonlocal best_rc, evaluations
            evaluations += 1
            pattern = tuple(sorted(pattern))
            if pattern in existing:
                return
            if (
                self.use_problem_specific_cuts
                and not context.pattern_locally_feasible(target, pattern)
            ):
                return
            global_pattern = target_slice.start + np.asarray(pattern, dtype=np.int64)
            rc = context.pattern_value(target, pattern) - dual_target
            if global_pattern.size:
                rc -= float(cost[np.asarray(pattern, dtype=np.int64)].sum())
            if rc > best_rc:
                best_rc = float(rc)
            if rc > tolerance:
                found[pattern] = float(rc)

        def finish(complete: bool) -> TargetPrice:
            ordered = sorted(
                ((score, pattern) for pattern, score in found.items()),
                reverse=True,
            )[:max_columns]
            self.mathematical_pair_evaluations += evaluations
            return TargetPrice(
                patterns=[pattern for _, pattern in ordered],
                reduced_costs=[score for score, _ in ordered],
                complete=complete,
                evaluations=evaluations,
                actual_max_unseen_rc=(
                    self._upper_float(best_rc) if complete else math.inf
                ),
            )

        def add_vectorized(
            patterns: list[tuple[int, ...]], scores: np.ndarray
        ) -> None:
            nonlocal best_rc
            if not patterns:
                return
            values = np.asarray(scores, dtype=np.float64)
            if values.size != len(patterns):
                raise ValueError("pattern/score size mismatch")
            if values.size:
                best_rc = max(best_rc, float(np.max(values)))
            positive = np.flatnonzero(values > tolerance)
            if positive.size > max_columns:
                local = np.argpartition(values[positive], -max_columns)[-max_columns:]
                positive = positive[local]
            for index in positive:
                found[patterns[int(index)]] = float(values[int(index)])

        # Every branch-legal pattern must contain all forced quads.
        consider(forced)
        remaining_cap = cap - len(forced)
        if remaining_cap <= 0 or allowed.size == 0:
            return finish(True)

        if forced:
            # With one forced item only one additional item can be selected.
            forced_array = np.asarray(forced, dtype=np.int64)
            forced_survival = float(np.prod(1.0 - probability[forced_array]))
            forced_cost = float(cost[forced_array].sum())
            scores = (
                context.target_value[target]
                * (1.0 - forced_survival * (1.0 - probability[allowed]))
                - forced_cost
                - cost[allowed]
                - dual_target
            )
            patterns = [tuple(sorted(forced + (int(local),))) for local in allowed]
            legal = np.asarray([pattern not in existing for pattern in patterns], dtype=bool)
            if self.use_problem_specific_cuts:
                legal &= np.asarray(
                    [context.pattern_locally_feasible(target, pattern) for pattern in patterns],
                    dtype=bool,
                )
            evaluations += int(allowed.size)
            add_vectorized(
                [pattern for pattern, keep in zip(patterns, legal) if keep], scores[legal]
            )
            return finish(True)

        # Empty and singleton patterns are inexpensive and also establish the
        # incumbent used to prune the pair heap.
        singleton_scores = (
            context.target_value[target] * probability[allowed]
            - cost[allowed]
            - dual_target
        )
        singleton_patterns = [(int(local),) for local in allowed]
        singleton_legal = np.asarray(
            [pattern not in existing for pattern in singleton_patterns], dtype=bool
        )
        if self.use_problem_specific_cuts:
            singleton_legal &= np.asarray(
                [
                    context.pattern_locally_feasible(target, pattern)
                    for pattern in singleton_patterns
                ],
                dtype=bool,
            )
        evaluations += int(allowed.size)
        add_vectorized(
            [
                pattern
                for pattern, keep in zip(singleton_patterns, singleton_legal)
                if keep
            ],
            singleton_scores[singleton_legal],
        )
        if cap <= 1 or allowed.size < 2:
            return finish(True)

        if self.mathematical_cap2_exact_heap:
            return self._mathematical_price_cap_two_heap(
                target,
                allowed,
                probability,
                attack,
                cost,
                dual_target,
                existing,
                found,
                best_rc,
                evaluations,
                max_columns=max_columns,
                tolerance=tolerance,
            )

        singleton_gain = context.target_value[target] * probability[allowed] - cost[allowed]
        order = np.argsort(-singleton_gain, kind="stable")
        ordered_gain = singleton_gain[order]
        pair_upper = self._upper_float(
            float(ordered_gain[0] + ordered_gain[1] - dual_target)
        )
        if pair_upper <= best_rc:
            return finish(True)

        keep = min(int(allowed.size), self.mathematical_cap2_candidate_limit)
        candidates = allowed[order[:keep]]
        left, right = np.triu_indices(keep, k=1)
        legal = attack[candidates[left]] != attack[candidates[right]]
        first = candidates[left[legal]]
        second = candidates[right[legal]]
        pair_patterns = [
            tuple(sorted((int(first_raw), int(second_raw))))
            for first_raw, second_raw in zip(first, second)
        ]
        pair_legal = np.asarray(
            [pattern not in existing for pattern in pair_patterns], dtype=bool
        )
        if self.use_problem_specific_cuts:
            pair_legal &= np.asarray(
                [
                    context.pattern_locally_feasible(target, pattern)
                    for pattern in pair_patterns
                ],
                dtype=bool,
            )
        first = first[pair_legal]
        second = second[pair_legal]
        pair_scores = (
            context.target_value[target]
            * (
                probability[first]
                + probability[second]
                - probability[first] * probability[second]
            )
            - cost[first]
            - cost[second]
            - dual_target
        )
        evaluations += len(pair_patterns)
        add_vectorized(
            [pattern for pattern, keep_pair in zip(pair_patterns, pair_legal) if keep_pair],
            pair_scores,
        )

        # If every allowed pair was inspected, or the global additive bound
        # is already attained, the result is an exact pricing certificate.
        complete = keep == int(allowed.size) or pair_upper <= best_rc
        return finish(complete)

    def _mathematical_price_cap_two_heap(
        self,
        target: int,
        allowed: np.ndarray,
        probability: np.ndarray,
        attack: np.ndarray,
        cost: np.ndarray,
        dual_target: float,
        existing: set[tuple[int, ...]],
        found: dict[tuple[int, ...], float],
        best_rc: float,
        evaluations: int,
        *,
        max_columns: int,
        tolerance: float,
    ) -> TargetPrice:
        """Exactly price cap-two targets with an additive upper-bound heap.

        For a pair ``(q, r)``, let ``g_q = v p_q - c_q``.  Diminishing
        returns gives

            RC(q, r) <= g_q + g_r - mu_j.

        The heap enumerates these upper bounds in descending order.  Once
        the largest unexpanded bound is no larger than the best legal unseen
        reduced cost, every remaining pair is certified.  Unlike the old
        top-k screen, this path never declares a partial result complete.
        """

        context = self.context
        value = float(context.target_value[target])
        order = np.argsort(
            value * probability[allowed] - cost[allowed], kind="stable"
        )[::-1]
        ordered = allowed[order]
        gain = value * probability[ordered] - cost[ordered]
        pair_heap: list[tuple[float, int, int]] = []

        def upper(i: int, j: int) -> float:
            raw = float(gain[i] + gain[j] - dual_target)
            return self._upper_float(raw)

        for i in range(max(0, ordered.size - 1)):
            heapq.heappush(pair_heap, (-upper(i, i + 1), i, i + 1))

        # Keep only the requested number of positive columns.  The best
        # unseen RC is tracked separately for the exact residual certificate.
        def trim_found() -> None:
            if len(found) <= max_columns:
                return
            keep = sorted(
                found.items(), key=lambda item: (-item[1], item[0])
            )[:max_columns]
            found.clear()
            found.update(keep)

        while pair_heap:
            neg_bound, i, j = heapq.heappop(pair_heap)
            bound = -float(neg_bound)
            if bound <= best_rc:
                break

            first = int(ordered[i])
            second = int(ordered[j])
            pattern = tuple(sorted((first, second)))
            evaluations += 1
            if int(attack[first]) != int(attack[second]):
                if pattern not in existing and (
                    not self.use_problem_specific_cuts
                    or context.pattern_locally_feasible(target, pattern)
                ):
                    pair_probability = (
                        probability[first]
                        + probability[second]
                        - probability[first] * probability[second]
                    )
                    rc = (
                        value * float(pair_probability)
                        - float(cost[first])
                        - float(cost[second])
                        - float(dual_target)
                    )
                    best_rc = max(best_rc, rc)
                    if rc > tolerance:
                        found[pattern] = float(rc)
                        trim_found()

            next_j = j + 1
            if next_j < ordered.size:
                heapq.heappush(
                    pair_heap, (-upper(i, next_j), i, next_j)
                )

        self.mathematical_pair_evaluations += evaluations
        ordered_found = sorted(
            ((score, pattern) for pattern, score in found.items()),
            reverse=True,
        )[:max_columns]
        return TargetPrice(
            patterns=[pattern for _, pattern in ordered_found],
            reduced_costs=[score for score, _ in ordered_found],
            complete=True,
            evaluations=evaluations,
            actual_max_unseen_rc=(
                self._upper_float(best_rc) if math.isfinite(best_rc) else -math.inf
            ),
        )

    @staticmethod
    def _upper_float(value: float) -> float:
        """Move a finite FP64 value one representable step upward."""
        if not math.isfinite(value):
            return float(value)
        return float(np.nextafter(np.float64(value), np.float64(math.inf)))

    def _cap_one_unseen_bound(
        self,
        target: int,
        dual_target: float,
        branch: TargetBranch,
        existing: set[tuple[int, ...]],
        quad_cost_cpu: np.ndarray,
        allowed_local: np.ndarray | None = None,
    ) -> tuple[float, tuple[int, ...] | None, float]:
        """Exhaustively true-recheck all cap-one patterns on CPU.

        Official TEVC scenes use strike cap one.  The GPU still ranks and
        returns columns, but this inexpensive vectorized pass gives an exact
        FP64 residual bound and a fallback best pattern if GPU tie ordering
        misses a positive candidate.
        """
        context = self.context
        target_slice = context.target_slice(target)
        n = target_slice.stop - target_slice.start
        cap = min(n, int(context.strike_limit[target]))
        best = -math.inf
        best_pattern: tuple[int, ...] | None = None
        best_rc = -math.inf

        def consider(pattern: tuple[int, ...], rc: float) -> None:
            nonlocal best, best_pattern, best_rc
            if (
                self.use_problem_specific_cuts
                and not self.context.pattern_locally_feasible(target, pattern)
            ):
                return
            if pattern in existing:
                return
            if rc > best_rc:
                best_rc = float(rc)
                best_pattern = pattern
                best = self._upper_float(float(rc))

        if cap <= 0:
            if not branch.forced:
                consider((), -float(dual_target))
            return best, best_pattern, best_rc
        if len(branch.forced) > 1 or branch.forced & branch.forbidden:
            return -math.inf, None, -math.inf

        if not branch.forced:
            # Match PatternContext.pattern_value's FP64 operation order for a
            # singleton rather than replacing it with an algebraic shortcut.
            probability = context.quad_probability[target_slice]
            values = float(context.target_value[target]) * (
                1.0 - (1.0 - probability)
            )
            scores = values - quad_cost_cpu[target_slice] - float(dual_target)
            allowed = np.ones(n, dtype=bool)
            if allowed_local is not None:
                allowed &= allowed_local
            if branch.forbidden:
                forbidden = np.fromiter(
                    (int(local) for local in branch.forbidden if 0 <= int(local) < n),
                    dtype=np.int64,
                )
                if forbidden.size:
                    allowed[forbidden] = False
            for pattern in existing:
                if len(pattern) == 1 and 0 <= int(pattern[0]) < n:
                    allowed[int(pattern[0])] = False
            consider((), -float(dual_target))
            candidates = np.flatnonzero(allowed)
            if candidates.size:
                local = int(candidates[int(np.argmax(scores[candidates]))])
                consider((local,), float(scores[local]))
            return best, best_pattern, best_rc

        local = int(next(iter(branch.forced)))
        if 0 <= local < n and local not in branch.forbidden:
            pattern = (local,)
            rc = context.pattern_value(target, pattern)
            rc -= float(quad_cost_cpu[target_slice.start + local])
            rc -= float(dual_target)
            consider(pattern, rc)
        return best, best_pattern, best_rc

    def _small_unseen_bound(
        self,
        target: int,
        universe: _TargetUniverse,
        dual_target: float,
        branch: TargetBranch,
        existing: set[tuple[int, ...]],
        quad_cost_cpu: np.ndarray,
    ) -> float:
        """Exact CPU FP64 bound for small cap-2/3 universes.

        This path is used by validation-sized instances.  Large universes use
        the GPU tail bound below to avoid a second full CPU enumeration.
        """
        indices = universe.indices.detach().cpu().numpy().astype(np.int64, copy=False)
        target_start = int(self.context.target_offsets[target])
        sentinel = self.context.quad_count
        global_indices = np.where(indices >= 0, indices + target_start, sentinel)
        probability = np.zeros_like(global_indices, dtype=np.float64)
        active = global_indices != sentinel
        if np.any(active):
            probability[active] = self.context.quad_probability[global_indices[active]]
        values = float(self.context.target_value[target]) * (
            1.0 - np.prod(1.0 - probability, axis=1)
        )
        cost_with_sentinel = np.concatenate(
            [quad_cost_cpu, np.zeros(1, dtype=np.float64)]
        )
        true_cost = cost_with_sentinel[global_indices].sum(axis=1)
        rc = values.copy()
        rc -= true_cost
        rc -= float(dual_target)
        legal = np.ones(rc.size, dtype=bool)
        if branch.forced:
            for forced in branch.forced:
                legal &= np.any(indices == int(forced), axis=1)
        if branch.forbidden:
            for forbidden in branch.forbidden:
                legal &= ~np.any(indices == int(forbidden), axis=1)
        if existing:
            # Validation universes are small enough that a direct tuple mask
            # is both simpler and an exact FP64 recheck.
            existing_mask = np.zeros(rc.size, dtype=bool)
            for row, padded in enumerate(indices):
                pattern = tuple(int(value) for value in padded if value >= 0)
                if pattern in existing:
                    existing_mask[row] = True
            legal &= ~existing_mask
        if not np.any(legal):
            return -math.inf
        return self._upper_float(float(np.max(rc[legal])))

    @staticmethod
    def _pattern_code(pattern: tuple[int, ...], base: int) -> int:
        code = 0
        for position, local in enumerate(pattern):
            code += (int(local) + 1) * base ** (2 - position)
        return code

    @staticmethod
    def _pattern_codes_gpu(patterns: torch.Tensor, base: int) -> torch.Tensor:
        codes = torch.zeros(patterns.shape[0], device=patterns.device, dtype=torch.int64)
        for position in range(patterns.shape[1]):
            codes += (patterns[:, position] + 1) * base ** (2 - position)
        return codes

    def _iter_chunked_patterns(
        self,
        target: int,
        universe: _ChunkedTargetUniverse,
        branch: TargetBranch,
        allowed_local: np.ndarray | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield every branch-legal, attack-distinct pattern in bounded chunks."""
        n = universe.local_count
        cap = universe.cap
        forced = tuple(sorted(int(value) for value in branch.forced))
        forbidden = {int(value) for value in branch.forbidden}
        if (
            len(forced) > cap
            or set(forced) & forbidden
            or any(value < 0 or value >= n for value in forced)
        ):
            return
        target_slice = self.context.target_slice(target)
        attack_cpu = self.context.quad_attack[target_slice]
        forced_attacks = [int(attack_cpu[local]) for local in forced]
        if len(forced_attacks) != len(set(forced_attacks)):
            return

        used_attacks = set(forced_attacks)
        allowed_cpu = np.asarray(
            [
                local
                for local in range(n)
                if local not in forbidden
                and local not in branch.forced
                and int(attack_cpu[local]) not in used_attacks
                and (allowed_local is None or bool(allowed_local[local]))
            ],
            dtype=np.int64,
        )
        allowed = torch.as_tensor(allowed_cpu, device=self.device, dtype=torch.int64)
        forced_tensor = torch.as_tensor(forced, device=self.device, dtype=torch.int64)
        attack = self._quad_attack[target_slice]
        remaining_cap = cap - len(forced)

        def merge(additions: torch.Tensor) -> torch.Tensor:
            if forced_tensor.numel() == 0:
                return additions
            prefix = forced_tensor.unsqueeze(0).expand(additions.shape[0], -1)
            merged = torch.cat((prefix, additions), dim=1)
            return torch.sort(merged, dim=1).values

        def legal_merge(additions: torch.Tensor) -> torch.Tensor:
            merged = merge(additions)
            if not self.use_problem_specific_cuts or merged.shape[0] == 0:
                return merged
            return merged[self._local_overload_legal(target, merged)]

        yield legal_merge(torch.empty((1, 0), device=self.device, dtype=torch.int64))
        if remaining_cap <= 0 or allowed.numel() == 0:
            return

        for start in range(0, allowed.numel(), self.chunk_patterns):
            additions = allowed[start : start + self.chunk_patterns].unsqueeze(1)
            yield legal_merge(additions)
        if remaining_cap <= 1 or allowed.numel() < 2:
            return

        # Build the strict upper triangle in bounded rectangular strips.
        # ``torch.triu_indices(n,n)`` materializes all O(n^2) index pairs
        # before chunking and can exhaust GPU memory on large MOP5 targets.
        allowed_count = int(allowed.numel())
        all_positions = torch.arange(
            allowed_count, device=self.device, dtype=torch.int64
        )
        first_block = max(1, self.chunk_patterns // max(1, allowed_count))
        for first_start in range(0, allowed_count - 1, first_block):
            first_stop = min(allowed_count - 1, first_start + first_block)
            first = torch.arange(
                first_start, first_stop, device=self.device, dtype=torch.int64
            )
            legal_order = first[:, None] < all_positions[None, :]
            first_grid = first[:, None].expand(-1, allowed_count)[legal_order]
            second_grid = all_positions[None, :].expand(first.numel(), -1)[legal_order]
            positions = torch.stack((first_grid, second_grid), dim=1)
            additions = allowed[positions]
            identity = attack[additions]
            legal = identity[:, 0] != identity[:, 1]
            if torch.any(legal):
                yield legal_merge(additions[legal])
        if remaining_cap <= 2 or allowed.numel() < 3:
            return

        # Retain a memory-safe cap-3 fallback for legacy instances.  The
        # final four-scenario experiment uses cap <= 2, but this prevents the
        # same all-pairs materialization if an older cap-3 file is loaded.
        for first_pos in range(0, allowed_count - 2):
            tail = all_positions[first_pos + 1 :]
            tail_count = int(tail.numel())
            second_block = max(1, self.chunk_patterns // max(1, tail_count))
            for second_start in range(0, tail_count - 1, second_block):
                second_stop = min(tail_count - 1, second_start + second_block)
                second = tail[second_start:second_stop]
                legal_order = second[:, None] < tail[None, :]
                second_grid = second[:, None].expand(-1, tail_count)[legal_order]
                third_grid = tail[None, :].expand(second.numel(), -1)[legal_order]
                first_grid = torch.full_like(second_grid, first_pos)
                positions = torch.stack((first_grid, second_grid, third_grid), dim=1)
                additions = allowed[positions]
                identity = attack[additions]
                legal_identity = (
                    (identity[:, 0] != identity[:, 1])
                    & (identity[:, 0] != identity[:, 2])
                    & (identity[:, 1] != identity[:, 2])
                )
                if torch.any(legal_identity):
                    yield legal_merge(additions[legal_identity])

    def _chunked_price_target(
        self,
        target: int,
        universe: _ChunkedTargetUniverse,
        dual_resource: np.ndarray,
        quad_cost_gpu: torch.Tensor,
        quad_cost_cpu: np.ndarray,
        quad_extra_cost: np.ndarray | None,
        dual_target: float,
        branch: TargetBranch,
        existing: set[tuple[int, ...]],
        *,
        max_columns: int,
        tolerance: float,
        allowed_local: np.ndarray | None = None,
        deadline: float | None = None,
    ) -> TargetPrice:
        """Exhaustively scan a cap-2/3 universe without materializing it."""
        target_slice = self.context.target_slice(target)
        n = universe.local_count
        base = n + 1
        existing_codes_cpu = np.asarray(
            sorted(self._pattern_code(tuple(pattern), base) for pattern in existing),
            dtype=np.int64,
        )
        existing_codes = torch.as_tensor(
            existing_codes_cpu, device=self.device, dtype=torch.int64
        )
        target_cost_gpu = quad_cost_gpu[target_slice]
        target_cost_cpu = quad_cost_cpu[target_slice]
        target_probability = self._quad_probability[target_slice]
        target_value = float(self.context.target_value[target])
        scale = (
            abs(target_value)
            + universe.cap
            * (float(np.max(np.abs(target_cost_cpu))) if target_cost_cpu.size else 0.0)
            + abs(float(dual_target))
            + 1.0
        )
        roundoff = 256.0 * np.finfo(np.float64).eps * scale
        heap: list[tuple[float, tuple[int, ...]]] = []
        evaluations = 0
        max_gpu_unseen = -math.inf
        max_true_seen = -math.inf
        max_skipped_upper = -math.inf
        local_gain = target_value * target_probability - target_cost_gpu

        for patterns in self._iter_chunked_patterns(
            target, universe, branch, allowed_local=allowed_local
        ):
            if deadline is not None and time.perf_counter() >= deadline:
                ordered = sorted(heap, reverse=True)
                return TargetPrice(
                    patterns=[pattern for _, pattern in ordered],
                    reduced_costs=[score for score, _ in ordered],
                    complete=False,
                    evaluations=evaluations,
                    actual_max_unseen_rc=math.inf,
                )
            if patterns.numel() == 0 and patterns.shape[0] == 0:
                continue
            codes = self._pattern_codes_gpu(patterns, base)
            if existing_codes.numel():
                positions = torch.searchsorted(existing_codes, codes)
                in_range = positions < existing_codes.numel()
                is_existing = torch.zeros_like(in_range)
                if torch.any(in_range):
                    is_existing[in_range] = (
                        existing_codes[positions[in_range]] == codes[in_range]
                    )
                patterns = patterns[~is_existing]
            if patterns.shape[0] == 0:
                continue

            if self.use_additive_pair_screen and patterns.shape[1] == 2:
                # Diminishing returns gives a valid upper bound before the
                # more expensive product of survival probabilities is formed.
                pair_upper = (
                    local_gain[patterns[:, 0]]
                    + local_gain[patterns[:, 1]]
                    - float(dual_target)
                )
                if pair_upper.numel():
                    max_skipped_upper = max(
                        max_skipped_upper,
                        float(
                            torch.max(
                                pair_upper[pair_upper <= float(tolerance)]
                            ).item()
                        )
                        if torch.any(pair_upper <= float(tolerance))
                        else -math.inf,
                    )
                keep = pair_upper > float(tolerance)
                patterns = patterns[keep]
                if patterns.shape[0] == 0:
                    continue

            evaluations += int(patterns.shape[0])

            survival = torch.ones(
                patterns.shape[0], device=self.device, dtype=self.dtype
            )
            pattern_cost = torch.zeros_like(survival)
            for position in range(patterns.shape[1]):
                local = patterns[:, position]
                survival = survival * (1.0 - target_probability[local])
                pattern_cost = pattern_cost + target_cost_gpu[local]
            scores = target_value * (1.0 - survival) - pattern_cost - float(dual_target)
            request = min(max_columns, int(scores.numel()))
            top_scores, top_positions = torch.topk(scores, k=request, largest=True)
            block_max = float(top_scores[0].item())
            max_gpu_unseen = max(max_gpu_unseen, block_max)
            top_patterns = patterns[top_positions].cpu().numpy()
            for padded in top_patterns:
                pattern = tuple(int(value) for value in padded)
                global_pattern = target_slice.start + np.asarray(pattern, dtype=np.int64)
                true_rc = self.context.pattern_value(target, pattern)
                true_rc -= float(target_cost_cpu[np.asarray(pattern, dtype=np.int64)].sum())
                true_rc -= float(dual_target)
                max_true_seen = max(max_true_seen, true_rc)
                if true_rc <= tolerance:
                    continue
                item = (float(true_rc), pattern)
                if len(heap) < max_columns:
                    heapq.heappush(heap, item)
                elif item[0] > heap[0][0]:
                    heapq.heapreplace(heap, item)

        max_screened = max(max_gpu_unseen, max_skipped_upper)
        if not math.isfinite(max_screened):
            residual_upper = -math.inf
        else:
            residual_upper = self._upper_float(
                max(
                    max_true_seen,
                    max_screened + roundoff,
                )
            )
        if not heap and residual_upper > tolerance:
            # This path is only reachable within the FP64 guard band.  The
            # exact DFS resolves the ambiguity without weakening convergence.
            return self.cpu_fallback.price_target(
                target,
                dual_resource,
                dual_target,
                branch,
                existing,
                quad_extra_cost=quad_extra_cost,
                max_columns=max_columns,
                tolerance=tolerance,
                allowed_local=allowed_local,
            )
        ordered = sorted(heap, reverse=True)
        return TargetPrice(
            patterns=[pattern for _, pattern in ordered],
            reduced_costs=[score for score, _ in ordered],
            complete=True,
            evaluations=evaluations,
            actual_max_unseen_rc=float(residual_upper),
        )

    @torch.inference_mode()
    def price_all(
        self,
        dual_resource: np.ndarray,
        dual_target: np.ndarray,
        branches: list[TargetBranch],
        existing: list[set[tuple[int, ...]]],
        *,
        quad_extra_cost: np.ndarray | None = None,
        target_indices: list[int] | np.ndarray | None = None,
        max_columns: int = 4,
        tolerance: float = 1e-8,
        quad_allowed: list[np.ndarray | None] | None = None,
        deadline: float | None = None,
    ) -> PricingBatch:
        started = time.perf_counter()
        quad_cost_gpu = self._quad_costs_gpu(dual_resource)
        quad_cost_cpu = self._quad_costs_cpu(dual_resource)
        if quad_extra_cost is not None:
            extra = np.asarray(quad_extra_cost, dtype=np.float64)
            if extra.shape != (self.context.quad_count,):
                raise ValueError("quad_extra_cost must contain one value per quad")
            quad_cost_cpu = quad_cost_cpu + extra
            quad_cost_gpu = quad_cost_gpu + torch.as_tensor(
                extra, device=self.device, dtype=self.dtype
            )
        sentinel = torch.zeros(1, device=self.device, dtype=self.dtype)
        cost_with_sentinel = torch.cat((quad_cost_gpu, sentinel))
        if target_indices is None:
            active_targets = list(range(self.context.target_num))
        else:
            active_targets = []
            seen_targets: set[int] = set()
            for raw_target in target_indices:
                target = int(raw_target)
                if not 0 <= target < self.context.target_num:
                    raise ValueError(f"target index out of range: {target}")
                if target not in seen_targets:
                    active_targets.append(target)
                    seen_targets.add(target)
        # Skipped targets deliberately carry an infinite residual bound and an
        # incomplete flag.  A partial pricing batch may generate columns, but
        # it can never be mistaken for a full optimality certificate.
        results: list[TargetPrice] = [
            TargetPrice(
                patterns=[],
                reduced_costs=[],
                complete=False,
                evaluations=0,
                actual_max_unseen_rc=math.inf,
            )
            for _ in range(self.context.target_num)
        ]
        total_evaluations = 0

        for target in active_targets:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            allowed_local = None
            if quad_allowed is not None:
                if len(quad_allowed) != self.context.target_num:
                    raise ValueError("quad_allowed must contain one entry per target")
                raw_allowed = quad_allowed[target]
                if raw_allowed is not None:
                    allowed_local = np.asarray(raw_allowed, dtype=bool)
                    target_size = int(
                        self.context.target_offsets[target + 1]
                        - self.context.target_offsets[target]
                    )
                    if allowed_local.shape != (target_size,):
                        raise ValueError(
                            f"quad_allowed[{target}] has invalid shape {allowed_local.shape}"
                        )
                    if branches[target].forced:
                        allowed_local = allowed_local.copy()
                        for forced in branches[target].forced:
                            if 0 <= int(forced) < target_size:
                                allowed_local[int(forced)] = True
            universe = self._universes[target]
            paper_attempt_evaluations = 0
            if self.paper_pricer is not None:
                result = self.paper_pricer.price(
                    target, quad_cost_cpu, float(dual_target[target]),
                    branches[target], existing[target], max_columns=max_columns,
                    tolerance=tolerance, allowed_local=allowed_local,
                )
                if result.complete or result.patterns:
                    self.paper_pricer.stats["accepted_calls"] += 1
                    results[target] = result
                    total_evaluations += result.evaluations
                    continue
                self.paper_pricer.stats["gpu_fallbacks"] += 1
                paper_attempt_evaluations = result.evaluations
                total_evaluations += paper_attempt_evaluations
                if deadline is not None and time.perf_counter() >= deadline:
                    break
            effective_cap = min(
                int(self.context.strike_limit[target]),
                int(
                    self.context.target_offsets[target + 1]
                    - self.context.target_offsets[target]
                ),
            )
            if (
                self.use_mathematical_cap2_pricing
                and effective_cap == 2
                and allowed_local is None
                and isinstance(universe, _ChunkedTargetUniverse)
            ):
                self.mathematical_pricing_calls += 1
                self.mathematical_pricing_targets += 1
                result = self._mathematical_price_cap_two(
                    target,
                    quad_cost_cpu,
                    float(dual_target[target]),
                    branches[target],
                    existing[target],
                    max_columns=max_columns,
                    tolerance=tolerance,
                )
                if result.complete or result.patterns:
                    self.mathematical_pricing_hits += 1
                    results[target] = result
                    total_evaluations += result.evaluations
                    continue
                self.mathematical_pricing_fallbacks += 1
                mathematical_attempt_evaluations = result.evaluations
            else:
                mathematical_attempt_evaluations = 0
            if isinstance(universe, _ChunkedTargetUniverse):
                result = self._chunked_price_target(
                    target,
                    universe,
                    dual_resource,
                    quad_cost_gpu,
                    quad_cost_cpu,
                    quad_extra_cost,
                    float(dual_target[target]),
                    branches[target],
                    existing[target],
                    max_columns=max_columns,
                    tolerance=tolerance,
                    allowed_local=allowed_local,
                    deadline=deadline,
                )
                result.evaluations += mathematical_attempt_evaluations
                results[target] = result
                total_evaluations += result.evaluations
                continue
            if universe is None:
                result = self.cpu_fallback.price_target(
                    target,
                    dual_resource,
                    float(dual_target[target]),
                    branches[target],
                    existing[target],
                    quad_extra_cost=quad_extra_cost,
                    max_columns=max_columns,
                    tolerance=tolerance,
                    allowed_local=allowed_local,
                )
                result.evaluations += mathematical_attempt_evaluations
                results[target] = result
                total_evaluations += result.evaluations
                continue
            all_indices64 = universe.indices.to(torch.int64)
            branch = branches[target]
            legal = torch.ones(
                universe.count, device=self.device, dtype=torch.bool
            )
            if allowed_local is not None:
                if allowed_local.size:
                    allowed_tensor = torch.as_tensor(
                        allowed_local, device=self.device, dtype=torch.bool
                    )
                    valid_quad = all_indices64 >= 0
                    safe_indices = torch.where(
                        valid_quad, all_indices64, torch.zeros_like(all_indices64)
                    )
                    legal &= torch.all(
                        (~valid_quad) | allowed_tensor[safe_indices], dim=1
                    )
                # A zero-quad target still owns its empty pattern.  The empty
                # pattern has no local index to filter and must remain legal.
            for forced in branch.forced:
                legal &= torch.any(all_indices64 == int(forced), dim=1)
            for forbidden in branch.forbidden:
                legal &= ~torch.any(all_indices64 == int(forbidden), dim=1)

            target_quad_count = int(
                self.context.target_offsets[target + 1]
                - self.context.target_offsets[target]
            )
            cap_one_bound = -math.inf
            cap_one_best_pattern: tuple[int, ...] | None = None
            cap_one_best_rc = -math.inf
            if effective_cap <= 1:
                (
                    cap_one_bound,
                    cap_one_best_pattern,
                    cap_one_best_rc,
                ) = self._cap_one_unseen_bound(
                    target,
                    float(dual_target[target]),
                    branch,
                    existing[target],
                    quad_cost_cpu,
                    allowed_local=allowed_local,
                )
                # For cap one, universe row 0 is the empty pattern and row
                # local+1 is the singleton.  Masking existing rows means the
                # GPU top-k is always over genuinely unseen patterns.
                existing_positions = [
                    0
                    if not pattern
                    else 1 + int(pattern[0])
                    for pattern in existing[target]
                    if (not pattern)
                    or (
                        len(pattern) == 1
                        and 0 <= int(pattern[0]) < target_quad_count
                    )
                ]
                if existing_positions:
                    position_tensor = torch.as_tensor(
                        existing_positions,
                        device=self.device,
                        dtype=torch.int64,
                    )
                    position_tensor = position_tensor[
                        position_tensor < universe.count
                    ]
                    if position_tensor.numel():
                        legal.index_fill_(0, position_tensor, False)

            active_positions = torch.nonzero(legal, as_tuple=False).flatten()
            active_count = int(active_positions.numel())
            if active_count == 0:
                results[target] = TargetPrice(
                    patterns=[],
                    reduced_costs=[],
                    complete=allowed_local is None,
                    evaluations=0,
                    actual_max_unseen_rc=(
                        -math.inf if allowed_local is None else math.inf
                    ),
                )
                continue
            indices64 = all_indices64[active_positions]
            target_start = int(self.context.target_offsets[target])
            global_indices = torch.where(
                indices64 >= 0, indices64 + target_start, self.context.quad_count
            )
            scores = universe.values[active_positions]
            scores = scores - cost_with_sentinel[global_indices].sum(dim=1)
            scores = scores - float(dual_target[target])
            if effective_cap <= 1:
                request = min(active_count, max(1, max_columns))
            else:
                # There is no materialized row-id map for cap 2/3 universes.
                # Over-fetch by the number of existing legal patterns, then
                # true-recheck every fetched unseen candidate.  The tail score
                # receives a conservative FP64 margin below.
                request = min(active_count, len(existing[target]) + max_columns)
            if request <= 0:
                request = 1
            top_scores, top_positions = torch.topk(scores, k=request, largest=True)
            top_scores_cpu = top_scores.cpu().numpy()
            top_indices_cpu = indices64[top_positions].cpu().numpy()
            found: list[tuple[float, tuple[int, ...]]] = []
            true_max_seen = -math.inf
            for gpu_score, padded in zip(top_scores_cpu, top_indices_cpu):
                if not math.isfinite(float(gpu_score)):
                    break
                local = tuple(int(value) for value in padded if value >= 0)
                if local in existing[target]:
                    continue
                global_pattern = target_start + np.asarray(local, dtype=np.int64)
                true_rc = self.context.pattern_value(target, local)
                if global_pattern.size:
                    true_rc -= float(quad_cost_cpu[global_pattern].sum())
                true_rc -= float(dual_target[target])
                true_max_seen = max(true_max_seen, float(true_rc))
                if true_rc <= tolerance:
                    continue
                found.append((true_rc, local))
            if effective_cap <= 1:
                actual_max_unseen_rc = cap_one_bound
                # Guard against a GPU tie/order discrepancy hiding the exact
                # positive cap-one pattern.  This does not alter the GPU
                # ranking path; it only inserts the true best fallback.
                if (
                    cap_one_best_pattern is not None
                    and cap_one_best_rc > tolerance
                    and cap_one_best_pattern not in {pattern for _, pattern in found}
                ):
                    if len(found) >= max_columns:
                        found.sort(key=lambda item: item[0])
                        found[0] = (cap_one_best_rc, cap_one_best_pattern)
                    else:
                        found.append((cap_one_best_rc, cap_one_best_pattern))
            elif allowed_local is not None:
                # A reduced universe cannot certify an upper bound for the
                # omitted quads.  The solver converts this to an explicitly
                # incomplete partial-pricing result before it can be used.
                actual_max_unseen_rc = math.inf
            elif universe.count <= 4_096:
                actual_max_unseen_rc = self._small_unseen_bound(
                    target,
                    universe,
                    float(dual_target[target]),
                    branch,
                    existing[target],
                    quad_cost_cpu,
                )
            else:
                tail_upper = -math.inf
                if request < active_count and top_scores_cpu.size:
                    tail_score = float(top_scores_cpu[-1])
                    if math.isfinite(tail_score):
                        scale = max(1.0, abs(tail_score), abs(true_max_seen))
                        # Covers GPU/CPU reduction-order differences while
                        # remaining much tighter than target_num*tolerance.
                        tail_upper = tail_score + 1e-9 * scale + 1e-12
                actual_max_unseen_rc = max(true_max_seen, tail_upper)
            found.sort(key=lambda item: item[0], reverse=True)
            if len(found) > max_columns:
                found = found[:max_columns]
            results[target] = (
                TargetPrice(
                    patterns=[pattern for _, pattern in found],
                    reduced_costs=[score for score, _ in found],
                    complete=True,
                    evaluations=active_count + mathematical_attempt_evaluations,
                    actual_max_unseen_rc=float(actual_max_unseen_rc),
                )
            )
            total_evaluations += active_count + mathematical_attempt_evaluations

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return PricingBatch(
            targets=results,
            wall_seconds=time.perf_counter() - started,
            pattern_evaluations=total_evaluations,
        )


class CpuExactPricer:
    """Exact grouped branch-and-bound fallback for large target universes."""

    def __init__(
        self, context: PatternContext, *, use_problem_specific_cuts: bool = False
    ) -> None:
        self.context = context
        self.use_problem_specific_cuts = bool(use_problem_specific_cuts)

    def price_target(
        self,
        target: int,
        dual_resource: np.ndarray,
        dual_target: float,
        branch: TargetBranch,
        existing: set[tuple[int, ...]],
        *,
        quad_extra_cost: np.ndarray | None = None,
        max_columns: int,
        tolerance: float,
        allowed_local: np.ndarray | None = None,
    ) -> TargetPrice:
        context = self.context
        target_slice = context.target_slice(target)
        n = target_slice.stop - target_slice.start
        cap = min(n, int(context.strike_limit[target]))
        if len(branch.forced) > cap or branch.forced & branch.forbidden:
            return TargetPrice([], [], True, 1, -math.inf)
        probability = context.quad_probability[target_slice]
        attack = context.quad_attack[target_slice]
        if len({int(attack[q]) for q in branch.forced}) != len(branch.forced):
            return TargetPrice([], [], True, 1, -math.inf)
        helper = GpuExactPricer.__new__(GpuExactPricer)
        helper.context = context
        quad_cost_all = GpuExactPricer._quad_costs_cpu(helper, dual_resource)
        if quad_extra_cost is not None:
            extra = np.asarray(quad_extra_cost, dtype=np.float64)
            if extra.shape != (context.quad_count,):
                raise ValueError("quad_extra_cost must contain one value per quad")
            quad_cost_all = quad_cost_all + extra
        cost = quad_cost_all[target_slice]
        forced = tuple(sorted(branch.forced))
        if self.use_problem_specific_cuts and not context.pattern_locally_feasible(
            target, forced
        ):
            return TargetPrice([], [], True, 1, -math.inf)
        used = {int(attack[q]) for q in forced}
        survival0 = float(np.prod(1.0 - probability[list(forced)])) if forced else 1.0
        cost0 = float(cost[list(forced)].sum()) if forced else 0.0
        # Branch by attack identity rather than by individual radar
        # alternatives.  At most one quad of an identity is legal, so this
        # preserves the complete search while reducing depth from O(n) to the
        # number of distinct weapon-target-launch identities.
        grouped: dict[int, list[int]] = {}
        for q in range(n):
            identity = int(attack[q])
            if (
                q in branch.forced
                or q in branch.forbidden
                or (allowed_local is not None and not bool(allowed_local[q]))
                or identity in used
            ):
                continue
            grouped.setdefault(identity, []).append(q)
        root_marginal = context.target_value[target] * probability - cost
        groups = [
            np.asarray(
                sorted(options, key=lambda q: -float(root_marginal[q])),
                dtype=np.int64,
            )
            for options in grouped.values()
        ]
        groups.sort(
            key=lambda options: -float(np.max(root_marginal[options]))
        )
        heap: list[tuple[float, tuple[int, ...]]] = []
        seen_patterns: set[tuple[int, ...]] = set()
        evaluations = 0
        max_unseen_rc = -math.inf
        max_pruned_upper = -math.inf

        def consider(selection: tuple[int, ...], survival: float, used_cost: float) -> None:
            nonlocal max_unseen_rc
            rc = context.target_value[target] * (1.0 - survival) - used_cost - dual_target
            pattern = tuple(sorted(selection))
            if pattern not in existing:
                max_unseen_rc = max(
                    max_unseen_rc,
                    GpuExactPricer._upper_float(float(rc)),
                )
            if rc <= tolerance or pattern in existing or pattern in seen_patterns:
                return
            seen_patterns.add(pattern)
            if len(heap) < max_columns:
                heapq.heappush(heap, (rc, pattern))
            elif rc > heap[0][0]:
                heapq.heapreplace(heap, (rc, pattern))

        def search(
            position: int,
            selection: tuple[int, ...],
            survival: float,
            used_cost: float,
            used_attack: set[int],
        ) -> None:
            nonlocal evaluations, max_pruned_upper
            evaluations += 1
            consider(selection, survival, used_cost)
            slots = cap - len(selection)
            if slots <= 0 or position >= len(groups):
                return
            current = context.target_value[target] * (1.0 - survival) - used_cost - dual_target
            positive: list[float] = []
            for options in groups[position:]:
                marginal = (
                    context.target_value[target]
                    * survival
                    * probability[options]
                    - cost[options]
                )
                best = float(np.max(marginal))
                if best > 0.0:
                    positive.append(best)
            positive.sort(reverse=True)
            upper = current + sum(positive[:slots])
            threshold = max(tolerance, heap[0][0] if len(heap) == max_columns else tolerance)
            if upper <= threshold:
                max_pruned_upper = max(
                    max_pruned_upper,
                    GpuExactPricer._upper_float(float(upper)),
                )
                return
            options = groups[position]
            option_marginal = (
                context.target_value[target]
                * survival
                * probability[options]
                - cost[options]
            )
            option_order = options[np.argsort(-option_marginal)]
            for q_value in option_order:
                q = int(q_value)
                identity = int(attack[q])
                next_selection = selection + (q,)
                if (
                    self.use_problem_specific_cuts
                    and not context.pattern_locally_feasible(target, next_selection)
                ):
                    continue
                search(
                    position + 1,
                    next_selection,
                    survival * (1.0 - probability[q]),
                    used_cost + cost[q],
                    used_attack | {identity},
                )
            search(position + 1, selection, survival, used_cost, used_attack)

        search(0, forced, survival0, cost0, used)
        ordered = sorted(heap, reverse=True)
        return TargetPrice(
            patterns=[pattern for _, pattern in ordered],
            reduced_costs=[score for score, _ in ordered],
            complete=True,
            evaluations=evaluations,
            actual_max_unseen_rc=float(max(max_unseen_rc, max_pruned_upper)),
        )
