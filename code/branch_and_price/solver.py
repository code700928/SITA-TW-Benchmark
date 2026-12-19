"""Hybrid CPU/GPU exact target-pattern branch-and-price solver."""

from __future__ import annotations

import heapq
import math
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _import_gurobi():
    try:
        import gurobipy as gp

        return gp
    except ImportError:
        home = Path(os.environ.get("GUROBI_HOME", r"C:\gurobi1001"))
        platform_root = home if home.name.lower() == "win64" else home / "win64"
        package = (
            platform_root
            / f"python{sys.version_info.major}{sys.version_info.minor}"
            / "lib"
        )
        if package.is_dir():
            sys.path.insert(0, str(package))
        try:
            import gurobipy as gp

            return gp
        except ImportError:
            return None


gp = _import_gurobi()

try:
    import highspy
except ImportError:  # pragma: no cover - SciPy remains a functional fallback.
    highspy = None

from instance import PatternContext
from pricing import GpuExactPricer, PricingBatch, TargetBranch
from pricing_ranker import (
    PricingRanker,
    PricingTrainingLogger,
    build_target_features,
)
from dual_hgnn import (
    DualAwareHGNN,
    DualHGNNPolicy,
    DualHGNNTrainingLogger,
    build_graph_record,
    generate_initial_patterns,
)
from branch_ranker import (
    BranchRanker,
    BranchTrainingLogger,
    candidate_features as build_branch_features,
)
from auxiliary_rmp import AuxiliaryRmpResult, generate_auxiliary_initial_patterns


@dataclass(slots=True)
class SolverConfig:
    max_nodes: int = 100_000
    max_cg_iterations: int = 1_000
    time_limit: float = 900.0
    pricing_tolerance: float = 1e-8
    integer_tolerance: float = 1e-7
    batch_columns: int = 4
    initial_singletons: int = 4
    initial_greedy_patterns: int = 3
    root_mip_seconds: float = 60.0
    periodic_mip_nodes: int = 25
    periodic_mip_seconds: float = 15.0
    use_residual_mip_heuristic: bool = False
    residual_mip_fix_tolerance: float = 1e-7
    max_materialized_patterns_per_target: int = 2_000_000
    gpu_chunk_patterns: int = 1_048_576
    use_mathematical_cap2_pricing: bool = False
    mathematical_cap2_candidate_limit: int = 64
    mathematical_cap2_exact_heap: bool = False
    use_additive_pair_screen: bool = False
    paper_pricing_mode: str = "none"
    paper_identity_dominance: bool = False
    paper_pricing_max_nodes: int = 512
    paper_box_cardinality_bound: bool = False
    auxiliary_initial_rmp: bool = False
    auxiliary_alphas: tuple[float, ...] = (1.5, 2.0)
    auxiliary_candidates_per_target: int = 96
    auxiliary_patterns_per_target: int = 4
    auxiliary_max_fw_iterations: int = 20
    auxiliary_fw_tolerance: float = 1e-5
    auxiliary_replace_heuristic_columns: bool = True
    inherit_columns: bool = True
    # ``use_incremental_highs`` is retained as a compatibility switch for
    # existing scripts; it now enables the selected incremental LP backend.
    use_incremental_highs: bool = True
    master_solver: str = "gurobi"
    use_global_column_pool: bool = True
    # Robust zero-RHS CG cuts: remove any target pattern that overloads a
    # resource before it can enter the integer master solution.
    use_problem_specific_cuts: bool = False
    # Separate violated three-quad cliques at the root.  Only cross-resource
    # triangles are retained; cliques already implied by one master row are
    # deliberately skipped.
    use_conflict_clique_cuts: bool = False
    clique_strategy: str = "triangle"
    max_root_cut_rounds: int = 5
    max_clique_cuts_per_round: int = 32
    max_fractional_cut_candidates: int = 256
    clique_cut_tolerance: float = 1e-7
    include_pair_clique_cuts: bool = False
    # Separate interval cliques formed by quads that overlap at one radar
    # check point and are pairwise incompatible under that radar capacity.
    use_time_interval_clique_cuts: bool = False
    # Optional exact-safe partial pricing.  The learned ranker chooses the
    # first targets to price; a failed partial pass always falls back to full
    # exact pricing before convergence or an upper bound can be certified.
    pricing_ranker_model: str = ""
    partial_pricing_targets: int = 0
    partial_pricing_min_work: int = 0
    partial_pricing_strategy: str = "auto"
    pricing_training_log: str = ""
    dual_hgnn_model: str = ""
    dual_hgnn_training_log: str = ""
    dual_hgnn_max_training_queries: int = 0
    hgnn_quad_keep_ratio: float = 0.25
    hgnn_quad_keep_min: int = 24
    hgnn_quad_keep_max: int = 128
    hgnn_initial_patterns_per_target: int = 2
    hgnn_initial_rmp: bool = False
    hgnn_replace_heuristic_columns: bool = True
    branch_ranker_model: str = ""
    branch_training_log: str = ""
    branch_training_max_queries: int = 0
    branch_training_candidates: int = 8
    # ``reliable`` is standard restricted-master strong branching over a
    # small most-fractional candidate set.  The other two modes are retained
    # for ablation.
    branch_strategy: str = "reliable"
    branch_strong_candidates: int = 4
    # Node parallelism is opt-in.  The default preserves the original
    # deterministic best-bound traversal and single HiGHS model.
    node_workers: int = 1
    verbose: bool = True


@dataclass(slots=True)
class Column:
    target: int
    pattern: tuple[int, ...]
    value: float
    resource_index: np.ndarray
    resource_value: np.ndarray
    locally_feasible: bool = True


@dataclass(frozen=True, slots=True)
class CliqueCut:
    members: tuple[int, ...]
    rhs: float = 1.0
    # Empty means unit coefficients.  Non-empty weights are used by
    # generalized interval cuts when quads have different channel demand.
    weights: tuple[float, ...] = ()


@dataclass(slots=True)
class Node:
    branches: list[TargetBranch]
    depth: int = 0
    estimated_bound: float = math.inf
    columns: list[Column] | None = None


@dataclass(slots=True)
class MasterSolution:
    success: bool
    x: np.ndarray
    objective: float
    dual_resource: np.ndarray
    dual_target: np.ndarray
    dual_clique: np.ndarray
    solve_seconds: float


@dataclass(slots=True)
class NodeSolution:
    feasible: bool = False
    converged: bool = False
    upper_bound: float = -math.inf
    x: np.ndarray = field(default_factory=lambda: np.empty(0))
    columns: list[Column] = field(default_factory=list)
    iterations: int = 0
    pricing_evaluations: int = 0
    pricing_seconds: float = 0.0
    master_seconds: float = 0.0
    dual_resource: np.ndarray = field(default_factory=lambda: np.empty(0))
    dual_target: np.ndarray = field(default_factory=lambda: np.empty(0))
    heuristic_value: float = -math.inf
    heuristic_patterns: list[tuple[int, ...]] = field(default_factory=list)
    # Columns discovered by a worker since its last published snapshot.  This
    # is deliberately separate from ``columns``: a worker's local master can
    # contain private columns that the coordinator has not merged yet.
    new_columns: list[Column] = field(default_factory=list)
    stop_reason: str = ""


@dataclass(slots=True)
class SolveResult:
    opt_value: float
    upper_bound: float
    proven_optimal: bool
    complete: bool
    message: str
    total_seconds: float
    end_to_end_seconds: float
    preprocess_seconds: float
    universe_build_seconds: float
    master_seconds: float
    pricing_seconds: float
    nodes_processed: int
    branch_count: int
    total_cg_iterations: int
    total_columns_solved: int
    total_pattern_evaluations: int
    clique_cut_count: int
    clique_cut_rounds: int
    root_bound_before_cuts: float
    initial_incumbent: float
    incumbent_patterns: list[tuple[int, ...]]
    peak_gpu_gib: float
    residual_mip_calls: int
    residual_mip_fixed_columns: int
    branch_ranker_calls: int
    history: list[dict[str, Any]]
    config: dict[str, Any]


@dataclass(slots=True)
class _WorkerState:
    """Thread-owned restricted master and column view.

    HiGHS models are mutable (bounds, columns and simplex basis), so no model
    is ever shared between node workers.  ``global_version`` points into the
    coordinator's append-only publication log.
    """

    columns: list[Column] = field(default_factory=list)
    keys: list[set[tuple[int, ...]]] = field(default_factory=list)
    master: "IncrementalMaster | None" = None
    global_version: int = 0


class HighsIncrementalMaster:
    """Persistent HiGHS restricted master with automatic basis reuse."""

    def __init__(
        self,
        context: PatternContext,
        columns: list[Column],
        clique_cuts: list[CliqueCut] | None = None,
    ) -> None:
        if highspy is None:
            raise RuntimeError("highspy is unavailable")
        self.context = context
        self.highs = highspy.Highs()
        self.highs.setOptionValue("output_flag", False)
        self.highs.setOptionValue("solver", "simplex")
        # A node worker owns one model.  Keeping each model single-threaded
        # avoids oversubscription and makes the worker count the only CPU
        # parallelism knob.
        self.highs.setOptionValue("threads", 1)
        infinity = highspy.kHighsInf
        lower = np.concatenate(
            [
                np.full(context.resource_count, -infinity, dtype=np.float64),
                np.ones(context.target_num, dtype=np.float64),
            ]
        )
        upper = np.concatenate(
            [
                context.resource_capacity.astype(np.float64, copy=False),
                np.ones(context.target_num, dtype=np.float64),
            ]
        )
        row_count = lower.size
        starts = np.zeros(row_count + 1, dtype=np.int32)
        status = self.highs.addRows(
            row_count,
            lower,
            upper,
            0,
            starts,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS addRows failed: {status}")
        self.highs.setMaximize()
        self.column_count = 0
        self.columns: list[Column] = []
        self.clique_cuts: list[CliqueCut] = []
        self.add_columns(columns)
        self.add_clique_cuts(clique_cuts or [])

    def _clique_coefficient(self, column: Column, cut: CliqueCut) -> float:
        if not column.pattern:
            return 0.0
        start = int(self.context.target_offsets[column.target])
        if cut.weights:
            weights = dict(zip(cut.members, cut.weights))
            return float(
                sum(weights.get(start + int(local), 0.0) for local in column.pattern)
            )
        members = set(cut.members)
        return float(sum((start + int(local)) in members for local in column.pattern))

    def add_columns(self, columns: list[Column]) -> None:
        if not columns:
            return
        context = self.context
        costs = np.asarray([column.value for column in columns], dtype=np.float64)
        lower = np.zeros(len(columns), dtype=np.float64)
        upper = np.full(len(columns), highspy.kHighsInf, dtype=np.float64)
        starts = np.zeros(len(columns) + 1, dtype=np.int64)
        row_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        cursor = 0
        for index, column in enumerate(columns):
            row_values: list[tuple[int, float]] = [
                (int(row), float(value))
                for row, value in zip(column.resource_index, column.resource_value)
            ]
            row_values.append((context.resource_count + column.target, 1.0))
            clique_offset = context.resource_count + context.target_num
            for cut_index, cut in enumerate(self.clique_cuts):
                coefficient = self._clique_coefficient(column, cut)
                if coefficient:
                    row_values.append((clique_offset + cut_index, coefficient))
            rows = np.asarray([item[0] for item in row_values], dtype=np.int32)
            values = np.asarray([item[1] for item in row_values], dtype=np.float64)
            row_parts.append(rows)
            value_parts.append(values)
            cursor += rows.size
            starts[index + 1] = cursor
        if cursor > np.iinfo(np.int32).max:
            raise MemoryError("Restricted master contains too many nonzeros for HiGHS int32")
        status = self.highs.addCols(
            len(columns),
            costs,
            lower,
            upper,
            cursor,
            starts.astype(np.int32),
            np.concatenate(row_parts).astype(np.int32, copy=False),
            np.concatenate(value_parts),
        )
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS addCols failed: {status}")
        self.column_count += len(columns)
        self.columns.extend(columns)

    def add_clique_cuts(self, cuts: list[CliqueCut]) -> None:
        if not cuts:
            return
        starts = np.zeros(len(cuts) + 1, dtype=np.int64)
        column_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        cursor = 0
        for cut_index, cut in enumerate(cuts):
            indices: list[int] = []
            values: list[float] = []
            for column_index, column in enumerate(self.columns):
                coefficient = self._clique_coefficient(column, cut)
                if coefficient:
                    indices.append(column_index)
                    values.append(coefficient)
            column_parts.append(np.asarray(indices, dtype=np.int32))
            value_parts.append(np.asarray(values, dtype=np.float64))
            cursor += len(indices)
            starts[cut_index + 1] = cursor
        infinity = highspy.kHighsInf
        status = self.highs.addRows(
            len(cuts),
            np.full(len(cuts), -infinity, dtype=np.float64),
            np.asarray([cut.rhs for cut in cuts], dtype=np.float64),
            cursor,
            starts.astype(np.int32),
            (
                np.concatenate(column_parts)
                if cursor
                else np.empty(0, dtype=np.int32)
            ),
            (
                np.concatenate(value_parts)
                if cursor
                else np.empty(0, dtype=np.float64)
            ),
        )
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS addRows for clique cuts failed: {status}")
        self.clique_cuts.extend(cuts)

    def solve(self) -> MasterSolution:
        started = time.perf_counter()
        status = self.highs.run()
        elapsed = time.perf_counter() - started
        if (
            status != highspy.HighsStatus.kOk
            or self.highs.getModelStatus() != highspy.HighsModelStatus.kOptimal
        ):
            return MasterSolution(
                False,
                np.empty(0),
                -math.inf,
                np.empty(0),
                np.empty(0),
                np.empty(0),
                elapsed,
            )
        solution = self.highs.getSolution()
        row_dual = np.asarray(solution.row_dual, dtype=np.float64)
        return MasterSolution(
            True,
            np.asarray(solution.col_value, dtype=np.float64),
            float(self.highs.getObjectiveValue()),
            row_dual[: self.context.resource_count],
            row_dual[
                self.context.resource_count :
                self.context.resource_count + self.context.target_num
            ],
            row_dual[self.context.resource_count + self.context.target_num :],
            elapsed,
        )

    def set_allowed_columns(self, allowed: np.ndarray) -> None:
        if allowed.size != self.column_count:
            raise ValueError("Column-bound mask does not match the HiGHS model")
        indices = np.arange(self.column_count, dtype=np.int32)
        lower = np.zeros(self.column_count, dtype=np.float64)
        upper = np.where(allowed, highspy.kHighsInf, 0.0).astype(np.float64)
        status = self.highs.changeColsBounds(
            self.column_count, indices, lower, upper
        )
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS changeColsBounds failed: {status}")

    def solve_integer(
        self,
        time_limit: float,
        start_indices: np.ndarray | None = None,
        fixed_indices: np.ndarray | None = None,
    ) -> tuple[bool, np.ndarray, float, float]:
        """Find a feasible integer solution on the current restricted columns."""
        if self.column_count == 0 or time_limit <= 0:
            return False, np.empty(0), -math.inf, 0.0
        indices = np.arange(self.column_count, dtype=np.int32)
        integer = np.full(self.column_count, int(highspy.HighsVarType.kInteger), dtype=np.uint8)
        continuous = np.full(
            self.column_count, int(highspy.HighsVarType.kContinuous), dtype=np.uint8
        )
        started = time.perf_counter()
        try:
            status = self.highs.changeColsIntegrality(
                self.column_count, indices, integer
            )
            if status != highspy.HighsStatus.kOk:
                raise RuntimeError(f"HiGHS integer conversion failed: {status}")
            if start_indices is not None and start_indices.size:
                start_indices = np.asarray(start_indices, dtype=np.int32)
                start_status = self.highs.setSolution(
                    start_indices.size,
                    start_indices,
                    np.ones(start_indices.size, dtype=np.float64),
                )
                if start_status != highspy.HighsStatus.kOk:
                    raise RuntimeError(f"HiGHS MIP start failed: {start_status}")
            # HiGHS is retained as a compatibility backend.  The residual
            # fixing heuristic is implemented by Gurobi's copied model; when
            # HiGHS is selected this call safely falls back to the full RMP MIP.
            self.highs.setOptionValue("time_limit", float(time_limit))
            self.highs.setOptionValue("mip_rel_gap", 0.0)
            run_status = self.highs.run()
            solution = self.highs.getSolution()
            if run_status not in (highspy.HighsStatus.kOk, highspy.HighsStatus.kWarning):
                return False, np.empty(0), -math.inf, time.perf_counter() - started
            if not solution.value_valid:
                return False, np.empty(0), -math.inf, time.perf_counter() - started
            values = np.asarray(solution.col_value, dtype=np.float64)
            if np.any(np.abs(values - np.rint(values)) > 1e-6):
                return False, np.empty(0), -math.inf, time.perf_counter() - started
            return (
                True,
                values,
                float(self.highs.getObjectiveValue()),
                time.perf_counter() - started,
            )
        finally:
            self.highs.changeColsIntegrality(
                self.column_count, indices, continuous
            )
            self.highs.setOptionValue("time_limit", highspy.kHighsInf)
            self.highs.setOptionValue("solver", "simplex")


class GurobiIncrementalMaster:
    """Persistent Gurobi restricted master used by column generation.

    The LP model is kept continuous and is modified only by adding columns or
    changing column bounds.  The optional restricted-master MIP is solved on
    a copy so that changing variable types cannot discard the LP basis used by
    the next pricing iteration.
    """

    def __init__(
        self,
        context: PatternContext,
        columns: list[Column],
        clique_cuts: list[CliqueCut] | None = None,
    ) -> None:
        if gp is None:
            raise RuntimeError("gurobipy is unavailable")
        self.context = context
        self.env = gp.Env(empty=True)
        self.env.setParam("OutputFlag", 0)
        self.env.start()
        self.model = gp.Model(env=self.env)
        self.model.Params.OutputFlag = 0
        self.model.Params.Threads = 1
        self.model.Params.Method = 1
        # Keep simplex bases usable when columns/bounds are changed.  This is
        # especially important because every pricing round appends columns.
        self.model.Params.LPWarmStart = 2
        self.model.ModelSense = gp.GRB.MAXIMIZE
        self.resource_constraints = [
            self.model.addConstr(gp.LinExpr() <= float(cap))
            for cap in context.resource_capacity
        ]
        self.target_constraints = [
            self.model.addConstr(gp.LinExpr() == 1.0)
            for _ in range(context.target_num)
        ]
        self.clique_constraints: list[Any] = []
        self.column_count = 0
        self.columns: list[Column] = []
        self.variables: list[Any] = []
        self.clique_cuts: list[CliqueCut] = []
        self.model.update()
        self.add_columns(columns)
        self.add_clique_cuts(clique_cuts or [])

    def _clique_coefficient(self, column: Column, cut: CliqueCut) -> float:
        if not column.pattern:
            return 0.0
        start = int(self.context.target_offsets[column.target])
        if cut.weights:
            weights = dict(zip(cut.members, cut.weights))
            return float(
                sum(weights.get(start + int(local), 0.0) for local in column.pattern)
            )
        members = set(cut.members)
        return float(sum((start + int(local)) in members for local in column.pattern))

    def add_columns(self, columns: list[Column]) -> None:
        if not columns:
            return
        for column in columns:
            coeffs: list[float] = []
            constrs: list[Any] = []
            for row, value in zip(column.resource_index, column.resource_value):
                coeffs.append(float(value))
                constrs.append(self.resource_constraints[int(row)])
            coeffs.append(1.0)
            constrs.append(self.target_constraints[column.target])
            for cut_index, cut in enumerate(self.clique_cuts):
                coefficient = self._clique_coefficient(column, cut)
                if coefficient:
                    coeffs.append(coefficient)
                    constrs.append(self.clique_constraints[cut_index])
            column_spec = gp.Column(coeffs, constrs)
            variable = self.model.addVar(
                lb=0.0,
                ub=gp.GRB.INFINITY,
                obj=float(column.value),
                vtype=gp.GRB.CONTINUOUS,
                column=column_spec,
            )
            self.variables.append(variable)
            self.columns.append(column)
        self.column_count += len(columns)
        self.model.update()

    def add_clique_cuts(self, cuts: list[CliqueCut]) -> None:
        if not cuts:
            return
        for cut in cuts:
            variables: list[Any] = []
            coefficients: list[float] = []
            for variable, column in zip(self.variables, self.columns):
                coefficient = self._clique_coefficient(column, cut)
                if coefficient:
                    variables.append(variable)
                    coefficients.append(coefficient)
            expression = gp.LinExpr(coefficients, variables)
            self.clique_constraints.append(self.model.addConstr(expression <= float(cut.rhs)))
            self.clique_cuts.append(cut)
        self.model.update()

    def solve(self) -> MasterSolution:
        started = time.perf_counter()
        self.model.optimize()
        elapsed = time.perf_counter() - started
        if self.model.Status != gp.GRB.OPTIMAL:
            return MasterSolution(
                False, np.empty(0), -math.inf, np.empty(0), np.empty(0), np.empty(0), elapsed
            )
        self.model.update()
        x = np.asarray([variable.X for variable in self.variables], dtype=np.float64)
        resource_dual = np.asarray(
            [constraint.Pi for constraint in self.resource_constraints], dtype=np.float64
        )
        target_dual = np.asarray(
            [constraint.Pi for constraint in self.target_constraints], dtype=np.float64
        )
        clique_dual = np.asarray(
            [constraint.Pi for constraint in self.clique_constraints], dtype=np.float64
        )
        return MasterSolution(
            True,
            x,
            float(self.model.ObjVal),
            resource_dual,
            target_dual,
            clique_dual,
            elapsed,
        )

    def set_allowed_columns(self, allowed: np.ndarray) -> None:
        if allowed.size != self.column_count:
            raise ValueError("Column-bound mask does not match the Gurobi model")
        self.model.setAttr(
            gp.GRB.Attr.UB,
            self.variables,
            [gp.GRB.INFINITY if bool(value) else 0.0 for value in allowed],
        )
        self.model.update()

    def solve_integer(
        self,
        time_limit: float,
        start_indices: np.ndarray | None = None,
        fixed_indices: np.ndarray | None = None,
    ) -> tuple[bool, np.ndarray, float, float]:
        """Solve a restricted-master MIP without modifying the LP model."""
        if self.column_count == 0 or time_limit <= 0:
            return False, np.empty(0), -math.inf, 0.0
        started = time.perf_counter()
        self.model.update()
        mip = self.model.copy()
        try:
            mip.Params.OutputFlag = 0
            mip.Params.Threads = 1
            mip.Params.TimeLimit = float(time_limit)
            mip_vars = mip.getVars()
            mip.setAttr(gp.GRB.Attr.VType, mip_vars, [gp.GRB.BINARY] * self.column_count)
            if fixed_indices is not None:
                for index in np.asarray(fixed_indices, dtype=np.int64).ravel():
                    if 0 <= int(index) < self.column_count:
                        mip_vars[int(index)].LB = 1.0
                        mip_vars[int(index)].UB = 1.0
            starts = [gp.GRB.UNDEFINED] * self.column_count
            if start_indices is not None:
                for index in np.asarray(start_indices, dtype=np.int64).ravel():
                    if 0 <= int(index) < self.column_count:
                        starts[int(index)] = 1.0
            mip.setAttr(gp.GRB.Attr.Start, mip_vars, starts)
            mip.update()
            mip.optimize()
            if mip.SolCount <= 0:
                return False, np.empty(0), -math.inf, time.perf_counter() - started
            values = np.asarray([variable.X for variable in mip_vars], dtype=np.float64)
            return (
                True,
                values,
                float(mip.ObjVal),
                time.perf_counter() - started,
            )
        finally:
            mip.dispose()

    def __del__(self) -> None:
        try:
            self.model.dispose()
            self.env.dispose()
        except Exception:
            pass


class IncrementalMaster:
    """Backend-neutral restricted master facade."""

    def __init__(
        self,
        context: PatternContext,
        columns: list[Column],
        clique_cuts: list[CliqueCut] | None = None,
        *,
        backend: str = "gurobi",
    ) -> None:
        backend = backend.lower()
        if backend == "gurobi":
            self._impl = GurobiIncrementalMaster(context, columns, clique_cuts)
        elif backend in {"highs", "highspy"}:
            self._impl = HighsIncrementalMaster(context, columns, clique_cuts)
        else:
            raise ValueError(f"unsupported master backend: {backend}")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._impl, name)


class BranchPriceSolver:
    def __init__(
        self,
        context: PatternContext,
        config: SolverConfig | None = None,
        *,
        device: str = "cuda",
        preprocess_seconds: float = 0.0,
        initial_patterns: list[tuple[int, ...]] | None = None,
    ) -> None:
        self.context = context
        self.config = config or SolverConfig()
        requested_master = self.config.master_solver.lower()
        if requested_master not in {"gurobi", "highs", "highspy"}:
            raise ValueError("master_solver must be 'gurobi' or 'highs'")
        if requested_master == "gurobi" and gp is not None:
            self.master_solver = "gurobi"
        elif requested_master in {"highs", "highspy"} and highspy is not None:
            self.master_solver = "highs"
        elif gp is not None:
            self.master_solver = "gurobi"
        elif highspy is not None:
            self.master_solver = "highs"
        else:
            raise RuntimeError("neither gurobipy nor highspy is available")
        self._incremental_master_available = self.config.use_incremental_highs
        if self.config.node_workers < 1:
            raise ValueError("node_workers must be at least 1")
        if self.config.node_workers > 1 and (
            not self.config.use_global_column_pool
            or not self._incremental_master_available
        ):
            raise ValueError(
                "node_workers>1 requires the global column pool and an incremental master"
            )
        if (
            self.config.use_conflict_clique_cuts
            or self.config.use_time_interval_clique_cuts
        ) and self.config.node_workers != 1:
            raise ValueError(
                "root clique cuts currently require node_workers=1"
            )
        if self.config.clique_strategy not in {"triangle", "support_greedy"}:
            raise ValueError("clique_strategy must be triangle or support_greedy")
        if self.config.branch_strategy not in {
            "fractional",
            "reliable",
            "hybrid_conflict",
        }:
            raise ValueError(
                "branch_strategy must be fractional, reliable, or hybrid_conflict"
            )
        if self.config.branch_strong_candidates < 1:
            raise ValueError("branch_strong_candidates must be positive")
        self.preprocess_seconds = float(preprocess_seconds)
        self.initial_patterns = (
            [tuple(int(value) for value in pattern) for pattern in initial_patterns]
            if initial_patterns is not None
            else None
        )
        if (
            self.initial_patterns is not None
            and len(self.initial_patterns) != context.target_num
        ):
            raise ValueError("initial_patterns must contain one pattern per target")
        self.pricer = GpuExactPricer(
            context,
            device=device,
            max_materialized_patterns_per_target=(
                self.config.max_materialized_patterns_per_target
            ),
            chunk_patterns=self.config.gpu_chunk_patterns,
            use_problem_specific_cuts=self.config.use_problem_specific_cuts,
            use_mathematical_cap2_pricing=(
                self.config.use_mathematical_cap2_pricing
            ),
            mathematical_cap2_candidate_limit=(
                self.config.mathematical_cap2_candidate_limit
            ),
            mathematical_cap2_exact_heap=self.config.mathematical_cap2_exact_heap,
            use_additive_pair_screen=self.config.use_additive_pair_screen,
            paper_pricing_mode=self.config.paper_pricing_mode,
            paper_identity_dominance=self.config.paper_identity_dominance,
            paper_pricing_max_nodes=self.config.paper_pricing_max_nodes,
            paper_box_cardinality_bound=self.config.paper_box_cardinality_bound,
        )
        self.auxiliary_result: AuxiliaryRmpResult | None = None
        self.auxiliary_initial_patterns: list[list[tuple[int, ...]]] | None = None
        self.initial_rmp_column_count = 0
        if self.config.auxiliary_initial_rmp:
            self.auxiliary_result = generate_auxiliary_initial_patterns(
                self.context,
                gp,
                alphas=tuple(self.config.auxiliary_alphas),
                candidates_per_target=self.config.auxiliary_candidates_per_target,
                patterns_per_target=self.config.auxiliary_patterns_per_target,
                max_fw_iterations=self.config.auxiliary_max_fw_iterations,
                fw_tolerance=self.config.auxiliary_fw_tolerance,
            )
            self.auxiliary_initial_patterns = self.auxiliary_result.patterns
            if self.config.verbose:
                print(
                    "AUXILIARY_RMP "
                    f"candidates={self.auxiliary_result.candidate_count} "
                    f"patterns={self.auxiliary_result.pattern_count} "
                    f"fw={self.auxiliary_result.fw_iterations} "
                    f"seconds={self.auxiliary_result.solve_seconds:.3f}",
                    flush=True,
                )
        self.started = 0.0
        self._queue_id = 0
        self._global_columns: list[Column] = []
        self._global_keys: list[set[tuple[int, ...]]] = [
            set() for _ in range(context.target_num)
        ]
        self._global_master: IncrementalMaster | None = None
        # The registry is append-only.  Only the coordinator publishes to it;
        # workers take a protected snapshot before solving a node.
        self._global_columns_lock = threading.Lock()
        self._pricing_lock = threading.Lock()
        self._worker_local = threading.local()
        self._worker_state_lock = threading.Lock()
        self._worker_state_count = 0
        self.clique_cuts: list[CliqueCut] = []
        self._clique_cut_keys: set[tuple[int, ...]] = set()
        self.clique_cut_rounds = 0
        self.root_bound_before_cuts = math.nan
        self.residual_mip_calls = 0
        self.residual_mip_fixed_columns = 0
        self.branch_ranker_calls = 0
        self.branch_ranker = (
            BranchRanker.load(self.config.branch_ranker_model, device=device)
            if self.config.branch_ranker_model
            else None
        )
        self.branch_training_logger = (
            BranchTrainingLogger(
                self.config.branch_training_log,
                max_queries=self.config.branch_training_max_queries,
            )
            if self.config.branch_training_log
            else None
        )
        self._singleton_resource_maps: dict[int, dict[int, float]] = {}
        partial_strategy = self.config.partial_pricing_strategy.lower()
        if partial_strategy == "auto":
            if self.config.dual_hgnn_model:
                partial_strategy = "hgnn"
            elif self.config.pricing_ranker_model:
                partial_strategy = "learned"
            else:
                partial_strategy = "off"
        if partial_strategy not in {"off", "learned", "hgnn", "proxy", "index"}:
            raise ValueError(
                "partial_pricing_strategy must be auto, off, learned, hgnn, proxy, or index"
            )
        if partial_strategy == "learned" and not self.config.pricing_ranker_model:
            raise ValueError("learned partial pricing requires pricing_ranker_model")
        if partial_strategy == "hgnn" and not self.config.dual_hgnn_model:
            raise ValueError("hgnn partial pricing requires dual_hgnn_model")
        self.partial_pricing_strategy = partial_strategy
        ranker_is_applicable = (
            partial_strategy == "learned"
            and
            bool(self.config.pricing_ranker_model)
            and self.config.partial_pricing_targets > 0
            and self.pricer.full_pricing_work_estimate
            >= int(self.config.partial_pricing_min_work)
        )
        self.pricing_ranker = (
            PricingRanker.load(self.config.pricing_ranker_model)
            if ranker_is_applicable
            else None
        )
        hgnn_is_applicable = bool(self.config.dual_hgnn_model) and (
            self.config.hgnn_initial_rmp
            or (
                partial_strategy == "hgnn"
                and self.config.partial_pricing_targets > 0
                and self.pricer.full_pricing_work_estimate
                >= int(self.config.partial_pricing_min_work)
            )
        )
        self.dual_hgnn = (
            DualHGNNPolicy.load(self.config.dual_hgnn_model, device=device)
            if hgnn_is_applicable
            else None
        )
        self.hgnn_initial_patterns: list[list[tuple[int, ...]]] | None = None
        self.hgnn_initial_quad_scores: np.ndarray | None = None
        if self.config.hgnn_initial_rmp:
            if self.dual_hgnn is None:
                raise ValueError("hgnn_initial_rmp requires dual_hgnn_model")
            zero_resource = np.zeros(self.context.resource_count, dtype=np.float64)
            zero_target = np.zeros(self.context.target_num, dtype=np.float64)
            root_branches = [TargetBranch() for _ in range(self.context.target_num)]
            empty_existing = [set() for _ in range(self.context.target_num)]
            graph = self._dual_hgnn_graph(
                zero_resource, zero_target, np.empty(0), root_branches, empty_existing
            )
            _, _, initial_scores = self.dual_hgnn.predict(graph)
            self.hgnn_initial_quad_scores = initial_scores
            self.hgnn_initial_patterns = generate_initial_patterns(
                self.context,
                initial_scores,
                per_target=self.config.hgnn_initial_patterns_per_target,
            )
        self.pricing_training_logger = (
            PricingTrainingLogger(self.config.pricing_training_log)
            if self.config.pricing_training_log
            else None
        )
        self.dual_hgnn_training_logger = (
            DualHGNNTrainingLogger(
                self.config.dual_hgnn_training_log,
                max_queries=self.config.dual_hgnn_max_training_queries,
            )
            if self.config.dual_hgnn_training_log
            else None
        )
        self.partial_pricing_calls = 0
        self.partial_pricing_hits = 0
        self.partial_pricing_fallbacks = 0
        self.partial_targets_priced = 0
        self.full_targets_priced = 0

    def _time_exceeded(self) -> bool:
        return time.perf_counter() - self.started > self.config.time_limit

    def _price_all(
        self,
        dual_resource: np.ndarray,
        dual_target: np.ndarray,
        dual_clique: np.ndarray,
        branches: list[TargetBranch],
        existing: list[set[tuple[int, ...]]],
        target_indices: list[int] | np.ndarray | None = None,
        quad_allowed: list[np.ndarray | None] | None = None,
    ) -> PricingBatch:
        """Run one exact pricing request.

        CUDA state is read-only but each request allocates temporary score
        tensors and synchronizes the device.  Serializing just this short
        section prevents two Python workers from interleaving allocations on
        the same default stream while still allowing their HiGHS solves to
        overlap with another worker's pricing request.
        """
        if self.config.node_workers <= 1:
            return self.pricer.price_all(
                dual_resource,
                dual_target,
                branches,
                existing,
                quad_extra_cost=self._clique_quad_cost(dual_clique),
                target_indices=target_indices,
                quad_allowed=quad_allowed,
                max_columns=self.config.batch_columns,
                tolerance=self.config.pricing_tolerance,
                deadline=self.started + self.config.time_limit,
            )
        with self._pricing_lock:
            return self.pricer.price_all(
                dual_resource,
                dual_target,
                branches,
                existing,
                quad_extra_cost=self._clique_quad_cost(dual_clique),
                target_indices=target_indices,
                quad_allowed=quad_allowed,
                max_columns=self.config.batch_columns,
                tolerance=self.config.pricing_tolerance,
                deadline=self.started + self.config.time_limit,
            )

    def _target_pricing_features(
        self,
        dual_resource: np.ndarray,
        dual_target: np.ndarray,
        dual_clique: np.ndarray,
        branches: list[TargetBranch],
        existing: list[set[tuple[int, ...]]],
    ) -> np.ndarray:
        quad_cost = self.pricer._quad_costs_cpu(dual_resource)
        clique_cost = self._clique_quad_cost(dual_clique)
        if clique_cost is not None:
            quad_cost = quad_cost + clique_cost
        return build_target_features(
            self.context,
            dual_target,
            branches,
            existing,
            quad_cost,
        )

    def _dual_hgnn_graph(
        self,
        dual_resource: np.ndarray,
        dual_target: np.ndarray,
        dual_clique: np.ndarray,
        branches: list[TargetBranch],
        existing: list[set[tuple[int, ...]]],
    ) -> dict[str, Any]:
        quad_cost = self.pricer._quad_costs_cpu(dual_resource)
        clique_cost = self._clique_quad_cost(dual_clique)
        if clique_cost is not None:
            quad_cost = quad_cost + clique_cost
        return build_graph_record(
            self.context, dual_resource, dual_target, branches, existing, quad_cost
        )

    def _hgnn_quad_masks(
        self, quad_scores: np.ndarray, target_indices: np.ndarray
    ) -> list[np.ndarray | None]:
        masks: list[np.ndarray | None] = [None] * self.context.target_num
        for target_raw in target_indices:
            target = int(target_raw)
            start = int(self.context.target_offsets[target])
            stop = int(self.context.target_offsets[target + 1])
            count = stop - start
            keep = int(math.ceil(count * self.config.hgnn_quad_keep_ratio))
            keep = max(self.config.hgnn_quad_keep_min, keep)
            keep = min(self.config.hgnn_quad_keep_max, count, keep)
            mask = np.zeros(count, dtype=bool)
            if keep:
                order = np.argsort(-quad_scores[start:stop], kind="stable")[:keep]
                mask[order] = True
            masks[target] = mask
        return masks

    def _price_iteration(
        self,
        dual_resource: np.ndarray,
        dual_target: np.ndarray,
        dual_clique: np.ndarray,
        branches: list[TargetBranch],
        existing: list[set[tuple[int, ...]]],
        *,
        node_depth: int,
    ) -> PricingBatch:
        """Run learned partial pricing with an exact full-pricing fallback."""

        features = None
        if (
            self.partial_pricing_strategy in {"learned", "proxy"}
            or self.pricing_training_logger is not None
        ):
            features = self._target_pricing_features(
                dual_resource, dual_target, dual_clique, branches, existing
            )

        target_count = self.context.target_num
        partial_count = min(int(self.config.partial_pricing_targets), target_count)
        expensive_enough = (
            self.pricer.full_pricing_work_estimate
            >= int(self.config.partial_pricing_min_work)
        )
        if (
            self.partial_pricing_strategy != "off"
            and 0 < partial_count < target_count
            and expensive_enough
        ):
            if self.partial_pricing_strategy == "learned":
                scores = self.pricing_ranker.predict(features)
                quad_allowed = None
            elif self.partial_pricing_strategy == "hgnn":
                if self.dual_hgnn is None:
                    raise RuntimeError("dual HGNN was not loaded")
                graph = self._dual_hgnn_graph(
                    dual_resource, dual_target, dual_clique, branches, existing
                )
                scores, quad_scores, _ = self.dual_hgnn.predict(graph)
                quad_allowed = "pending"
            elif self.partial_pricing_strategy == "proxy":
                # Best singleton reduced-cost proxy, normalized by target value.
                scores = features[:, 11]
                quad_allowed = None
            else:
                scores = -np.arange(target_count, dtype=np.float64)
                quad_allowed = None
            ranked_targets = np.argsort(-scores, kind="stable")[:partial_count]
            if isinstance(quad_allowed, str):
                quad_allowed = self._hgnn_quad_masks(quad_scores, ranked_targets)
            partial = self._price_all(
                dual_resource,
                dual_target,
                dual_clique,
                branches,
                existing,
                target_indices=ranked_targets,
                quad_allowed=quad_allowed,
            )
            if quad_allowed is not None:
                for target in ranked_targets:
                    partial.targets[int(target)].complete = False
                    partial.targets[int(target)].actual_max_unseen_rc = math.inf
            self.partial_pricing_calls += 1
            self.partial_targets_priced += partial_count
            if any(price.patterns for price in partial.targets):
                self.partial_pricing_hits += 1
                return partial
            self.partial_pricing_fallbacks += 1
            full = self._price_all(
                dual_resource,
                dual_target,
                dual_clique,
                branches,
                existing,
            )
            self.full_targets_priced += target_count
            full.wall_seconds += partial.wall_seconds
            full.pattern_evaluations += partial.pattern_evaluations
            if self.pricing_training_logger is not None:
                self.pricing_training_logger.append(
                    features, full.residual_upper_bounds, node_depth=node_depth
                )
            if self.dual_hgnn_training_logger is not None:
                graph = self._dual_hgnn_graph(
                    dual_resource, dual_target, dual_clique, branches, existing
                )
                self.dual_hgnn_training_logger.append(
                    graph,
                    [price.patterns for price in full.targets],
                    [price.reduced_costs for price in full.targets],
                    node_depth=node_depth,
                )
            return full

        full = self._price_all(
            dual_resource,
            dual_target,
            dual_clique,
            branches,
            existing,
        )
        self.full_targets_priced += target_count
        if self.pricing_training_logger is not None:
            self.pricing_training_logger.append(
                features, full.residual_upper_bounds, node_depth=node_depth
            )
        if self.dual_hgnn_training_logger is not None:
            graph = self._dual_hgnn_graph(
                dual_resource, dual_target, dual_clique, branches, existing
            )
            self.dual_hgnn_training_logger.append(
                graph,
                [price.patterns for price in full.targets],
                [price.reduced_costs for price in full.targets],
                node_depth=node_depth,
            )
        return full

    def _clique_quad_cost(self, dual_clique: np.ndarray) -> np.ndarray | None:
        if not self.clique_cuts:
            return None
        if dual_clique.size != len(self.clique_cuts):
            raise ValueError("Clique-dual vector does not match the active cuts")
        cost = np.zeros(self.context.quad_count, dtype=np.float64)
        for cut, dual in zip(self.clique_cuts, dual_clique):
            if dual:
                members = np.asarray(cut.members, dtype=np.int64)
                if cut.weights:
                    cost[members] += float(dual) * np.asarray(
                        cut.weights, dtype=np.float64
                    )
                else:
                    cost[members] += float(dual)
        return cost

    def _new_worker_state(self) -> _WorkerState:
        state = _WorkerState(
            columns=[],
            keys=[set() for _ in range(self.context.target_num)],
            master=None,
            global_version=0,
        )
        with self._worker_state_lock:
            self._worker_state_count += 1
        return state

    def _get_worker_state(self) -> _WorkerState:
        state = getattr(self._worker_local, "state", None)
        if state is None:
            state = self._new_worker_state()
            self._worker_local.state = state
        return state

    def _sync_worker_columns(self, state: _WorkerState) -> None:
        """Append coordinator-published columns to a worker's local model."""
        with self._global_columns_lock:
            if state.global_version >= len(self._global_columns):
                state.global_version = len(self._global_columns)
                return
            delta = list(self._global_columns[state.global_version :])
            state.global_version = len(self._global_columns)
        new_columns: list[Column] = []
        for column in delta:
            target_keys = state.keys[column.target]
            if column.pattern in target_keys:
                continue
            state.columns.append(column)
            target_keys.add(column.pattern)
            new_columns.append(column)
        if state.master is not None and new_columns:
            state.master.add_columns(new_columns)

    def _publish_columns(self, columns: list[Column]) -> None:
        """Merge worker discoveries into the append-only coordinator pool."""
        if not columns:
            return
        with self._global_columns_lock:
            for column in columns:
                keys = self._global_keys[column.target]
                if column.pattern in keys:
                    continue
                self._global_columns.append(column)
                keys.add(column.pattern)

    def _make_column(self, target: int, pattern: tuple[int, ...]) -> Column:
        pattern = tuple(sorted(int(x) for x in pattern))
        resource_index, resource_value = self.context.local_pattern_resources(target, pattern)
        return Column(
            target=target,
            pattern=pattern,
            value=self.context.pattern_value(target, pattern),
            resource_index=resource_index,
            resource_value=resource_value,
            locally_feasible=bool(
                resource_index.size == 0
                or np.all(
                    resource_value
                    <= self.context.resource_capacity[resource_index] + 1e-10
                )
            ),
        )

    def _singleton_resources(self, global_quad: int) -> dict[int, float]:
        cached = self._singleton_resource_maps.get(global_quad)
        if cached is not None:
            return cached
        target = int(self.context.quad_target[global_quad])
        local = int(global_quad - self.context.target_offsets[target])
        indices, values = self.context.local_pattern_resources(target, (local,))
        cached = {
            int(resource): float(value)
            for resource, value in zip(indices, values)
        }
        self._singleton_resource_maps[global_quad] = cached
        return cached

    def _pair_conflict_witnesses(self, first: int, second: int) -> set[int]:
        context = self.context
        first_resources = self._singleton_resources(first)
        second_resources = self._singleton_resources(second)
        if len(first_resources) > len(second_resources):
            first_resources, second_resources = second_resources, first_resources
        witnesses = {
            resource
            for resource, first_value in first_resources.items()
            if resource in second_resources
            and first_value + second_resources[resource]
            > context.resource_capacity[resource] + 1e-10
        }
        first_target = int(context.quad_target[first])
        second_target = int(context.quad_target[second])
        if (
            first_target == second_target
            and int(context.strike_limit[first_target]) <= 1
        ):
            witnesses.add(context.resource_count + first_target)
        return witnesses

    def _separate_root_clique_cuts(
        self, columns: list[Column], x: np.ndarray
    ) -> list[CliqueCut]:
        if not (
            self.config.use_conflict_clique_cuts
            or self.config.use_time_interval_clique_cuts
        ):
            return []
        usage = np.zeros(self.context.quad_count, dtype=np.float64)
        tolerance = self.config.clique_cut_tolerance
        for column, value in zip(columns, x):
            if value <= tolerance or not column.pattern:
                continue
            start = int(self.context.target_offsets[column.target])
            usage[start + np.asarray(column.pattern, dtype=np.int64)] += float(value)
        candidates = np.flatnonzero(
            (usage > tolerance) & (usage < 1.0 - tolerance)
        )
        limit = max(3, int(self.config.max_fractional_cut_candidates))
        if candidates.size > limit:
            fractionality = 4.0 * usage[candidates] * (1.0 - usage[candidates])
            candidates = candidates[np.argsort(-fractionality)[:limit]]
        candidates = np.sort(candidates.astype(np.int64, copy=False))
        adjacency: dict[int, set[int]] = {int(q): set() for q in candidates}
        witnesses: dict[tuple[int, int], set[int]] = {}
        for position, first_value in enumerate(candidates):
            first = int(first_value)
            for second_value in candidates[position + 1 :]:
                second = int(second_value)
                pair_witnesses = self._pair_conflict_witnesses(first, second)
                if not pair_witnesses:
                    continue
                adjacency[first].add(second)
                adjacency[second].add(first)
                witnesses[(first, second)] = pair_witnesses

        violated: list[tuple[float, CliqueCut]] = []
        if self.config.use_time_interval_clique_cuts:
            violated.extend(self._separate_time_interval_clique_cuts(usage))
        if not self.config.use_conflict_clique_cuts:
            violated.sort(key=lambda item: (-item[0], item[1].members))
            selected: list[CliqueCut] = []
            for _, cut in violated:
                if cut.members in self._clique_cut_keys:
                    continue
                selected.append(cut)
                if len(selected) >= self.config.max_clique_cuts_per_round:
                    break
            return selected
        if self.config.clique_strategy == "support_greedy":
            # Start from every conflict edge and greedily grow a maximal
            # pairwise-conflicting set.  Pairwise conflicts are certified by
            # the exact singleton resource maps above, so every emitted cut
            # remains valid even when the members use different resources.
            seen: set[tuple[int, ...]] = set()
            ordered = sorted(
                (int(value) for value in candidates),
                key=lambda q: (-usage[q], q),
            )
            for first in ordered:
                for second in sorted(adjacency[first], key=lambda q: (-usage[q], q)):
                    if second <= first:
                        continue
                    pair_members = (first, second)
                    if self.config.include_pair_clique_cuts:
                        pair_violation = float(usage[list(pair_members)].sum() - 1.0)
                        if (
                            pair_violation > tolerance
                            and pair_members not in self._clique_cut_keys
                        ):
                            violated.append(
                                (pair_violation, CliqueCut(pair_members))
                            )
                    clique = [first, second]
                    common = adjacency[first] & adjacency[second]
                    while common:
                        chosen = max(common, key=lambda q: (usage[q], -q))
                        clique.append(int(chosen))
                        common &= adjacency[int(chosen)]
                    members = tuple(sorted(clique))
                    if len(members) < 3 or members in seen or members in self._clique_cut_keys:
                        continue
                    seen.add(members)
                    violation = float(usage[list(members)].sum() - 1.0)
                    if violation > tolerance:
                        violated.append((violation, CliqueCut(members)))
        else:
            for first_value in candidates:
                first = int(first_value)
                for second in sorted(q for q in adjacency[first] if q > first):
                    common = adjacency[first] & adjacency[second]
                    for third in sorted(q for q in common if q > second):
                        members = (first, second, third)
                        if members in self._clique_cut_keys:
                            continue
                        common_witness = (
                            witnesses[(first, second)]
                            & witnesses[(first, third)]
                            & witnesses[(second, third)]
                        )
                        if common_witness:
                            continue
                        violation = float(usage[list(members)].sum() - 1.0)
                        if violation > tolerance:
                            violated.append((violation, CliqueCut(members)))
        violated.sort(key=lambda item: (-item[0], item[1].members))
        selected: list[CliqueCut] = []
        for _, cut in violated:
            if cut.members in self._clique_cut_keys:
                continue
            selected.append(cut)
            if len(selected) >= self.config.max_clique_cuts_per_round:
                break
        return selected

    def _separate_time_interval_clique_cuts(
        self, usage: np.ndarray
    ) -> list[tuple[float, CliqueCut]]:
        """Separate safe cliques at common radar-time check points.

        A resource segment row already enforces the weighted channel-capacity
        inequality.  The interval cut is stronger only when several quads in
        that segment are pairwise incompatible (e.g. two demand-2 quads on a
        capacity-3 channel): their integer incidence sum is then at most one.
        The cut is therefore generated only from a pairwise-certified clique.
        """
        context = self.context
        tolerance = self.config.clique_cut_tolerance
        active = np.flatnonzero(usage > tolerance).astype(np.int64, copy=False)
        if active.size == 0:
            return []
        limit = max(2, int(self.config.max_fractional_cut_candidates))
        if active.size > limit:
            # Retain both high-usage and fractional support so an integral
            # member can still certify a violated clique with fractional ones.
            score = usage[active] + 0.5 * usage[active] * (1.0 - usage[active])
            active = active[np.argsort(-score, kind="stable")[:limit]]

        by_segment: dict[int, list[int]] = {}
        for q_value in active:
            q = int(q_value)
            start = int(context.quad_segment_start[q])
            stop = int(context.quad_segment_stop[q])
            for segment in range(start, stop):
                by_segment.setdefault(segment, []).append(q)

        violated: list[tuple[float, CliqueCut]] = []
        seen: set[tuple[int, ...]] = set()
        for segment, members in by_segment.items():
            if len(members) < 2:
                continue
            radar_row = context.radar_offset + int(segment)
            capacity = float(context.resource_capacity[radar_row])
            ordered = sorted(
                set(members), key=lambda q: (-float(usage[q]), q)
            )
            clique: list[int] = []
            for q in ordered:
                demand_q = float(context.target_channel_demand[int(context.quad_target[q])])
                compatible = True
                for other in clique:
                    demand_other = float(
                        context.target_channel_demand[int(context.quad_target[other])]
                    )
                    same_target = int(context.quad_target[q]) == int(
                        context.quad_target[other]
                    )
                    if not same_target and demand_q + demand_other <= capacity + 1e-10:
                        compatible = False
                        break
                    if same_target and int(context.strike_limit[int(context.quad_target[q])]) > 1:
                        # Same-target quads are not automatically incompatible
                        # when multiple strikes are allowed.
                        if demand_q + demand_other <= capacity + 1e-10:
                            compatible = False
                            break
                if compatible:
                    clique.append(q)
            if len(clique) < 2:
                continue
            key = tuple(sorted(clique))
            if key in seen or key in self._clique_cut_keys:
                continue
            seen.add(key)
            violation = float(usage[list(key)].sum() - 1.0)
            if violation <= tolerance:
                continue
            violated.append(
                (
                    violation,
                    CliqueCut(
                        key,
                        rhs=1.0,
                        weights=tuple(1.0 for _ in key),
                    ),
                )
            )
        return violated

    def _activate_clique_cuts(
        self, cuts: list[CliqueCut], master: IncrementalMaster | None
    ) -> None:
        if not cuts:
            return
        self.clique_cuts.extend(cuts)
        self._clique_cut_keys.update(cut.members for cut in cuts)
        self.clique_cut_rounds += 1
        if master is not None:
            master.add_clique_cuts(cuts)

    def _column_allowed(self, column: Column, branch: TargetBranch) -> bool:
        values = set(column.pattern)
        if not branch.forced.issubset(values) or bool(branch.forbidden & values):
            return False
        target_slice = self.context.target_slice(column.target)
        cap = min(
            target_slice.stop - target_slice.start,
            int(self.context.strike_limit[column.target]),
        )
        if len(column.pattern) > cap:
            return False
        if (
            self.config.use_problem_specific_cuts
            and not column.locally_feasible
        ):
            return False
        attacks = self.context.quad_attack[target_slice]
        identities = [int(attacks[local]) for local in column.pattern]
        return len(set(identities)) == len(identities)

    def _filter_columns(self, columns: list[Column], node: Node) -> list[Column]:
        return [
            column
            for column in columns
            if self._column_allowed(column, node.branches[column.target])
        ]

    def _branch_feasible(self, node: Node) -> bool:
        for target, branch in enumerate(node.branches):
            if branch.forced & branch.forbidden:
                return False
            target_slice = self.context.target_slice(target)
            cap = min(
                target_slice.stop - target_slice.start,
                int(self.context.strike_limit[target]),
            )
            if len(branch.forced) > cap:
                return False
            if (
                self.config.use_problem_specific_cuts
                and not self.context.pattern_locally_feasible(
                    target, tuple(sorted(branch.forced))
                )
            ):
                return False
            attacks = self.context.quad_attack[target_slice]
            if len({int(attacks[q]) for q in branch.forced}) != len(branch.forced):
                return False
        return True

    def _resource_scarcity(self, resource_used: np.ndarray) -> np.ndarray:
        context = self.context
        remaining = np.maximum(1e-9, context.resource_capacity - resource_used)
        scarcity = 1.0 / remaining[context.quad_weapon]
        radar_segment_count = int(context.radar_segment_offsets[-1])
        if radar_segment_count:
            radar_inverse = 1.0 / remaining[
                context.radar_offset : context.launch_offset
            ]
            prefix = np.pad(np.cumsum(radar_inverse), (1, 0))
            scarcity += (
                prefix[context.quad_segment_stop]
                - prefix[context.quad_segment_start]
            ) * context.target_channel_demand[context.quad_target]
        if context.launch_slots:
            launch_inverse = (
                1.0 / remaining[context.launch_offset : context.attack_offset]
            ).reshape(context.weapon_num, context.launch_slots)
            prefix = np.pad(np.cumsum(launch_inverse, axis=1), ((0, 0), (1, 0)))
            gap = context.weapon_launch_gap[context.quad_weapon]
            scarcity += (
                prefix[context.quad_weapon, context.quad_launch + gap]
                - prefix[context.quad_weapon, context.quad_launch]
            )
        scarcity += 1.0 / remaining[context.attack_offset + context.quad_attack]
        return scarcity

    def _heuristic_solution(self, node: Node) -> tuple[bool, float, list[tuple[int, ...]]]:
        context = self.context
        patterns = [tuple(sorted(branch.forced)) for branch in node.branches]
        resource_used = np.zeros(context.resource_count, dtype=np.float64)
        target_used = np.zeros(context.target_num, dtype=np.int64)
        used_attacks: list[set[int]] = [set() for _ in range(context.target_num)]

        for target, pattern in enumerate(patterns):
            target_slice = context.target_slice(target)
            attacks = context.quad_attack[target_slice]
            for local in pattern:
                identity = int(attacks[local])
                if identity in used_attacks[target]:
                    return False, 0.0, patterns
                used_attacks[target].add(identity)
            idx, val = context.local_pattern_resources(target, pattern)
            resource_used[idx] += val
            target_used[target] = len(pattern)
        if np.any(resource_used > context.resource_capacity + 1e-9):
            return False, 0.0, patterns

        scarcity = self._resource_scarcity(resource_used)
        duration = np.maximum(1e-6, context.quad_end - context.quad_begin)
        if self.hgnn_initial_quad_scores is not None:
            score = self.hgnn_initial_quad_scores
        else:
            score = (
                context.target_value[context.quad_target]
                * context.quad_probability
                / (1.0 + 0.05 * duration + 0.05 * scarcity)
            )
        order = np.argsort(-score)
        for global_quad in order:
            target = int(context.quad_target[global_quad])
            local = int(global_quad - context.target_offsets[target])
            branch = node.branches[target]
            if local in branch.forced or local in branch.forbidden:
                continue
            target_slice = context.target_slice(target)
            cap = min(target_slice.stop - target_slice.start, int(context.strike_limit[target]))
            if target_used[target] >= cap:
                continue
            identity = int(context.quad_attack[global_quad])
            if identity in used_attacks[target]:
                continue
            idx, val = context.local_pattern_resources(target, (local,))
            if np.any(resource_used[idx] + val > context.resource_capacity[idx] + 1e-9):
                continue
            patterns[target] = tuple(sorted(patterns[target] + (local,)))
            target_used[target] += 1
            used_attacks[target].add(identity)
            resource_used[idx] += val
        value = sum(context.pattern_value(j, pattern) for j, pattern in enumerate(patterns))
        return True, float(value), patterns

    def _validate_pattern_solution(
        self,
        patterns: list[tuple[int, ...]],
        branches: list[TargetBranch] | None = None,
    ) -> tuple[bool, float, list[tuple[int, ...]]]:
        """Recheck a complete integer solution against the original resources."""
        context = self.context
        if len(patterns) != context.target_num:
            return False, 0.0, []
        normalized: list[tuple[int, ...]] = []
        resource_used = np.zeros(context.resource_count, dtype=np.float64)
        value = 0.0
        for target, raw_pattern in enumerate(patterns):
            pattern = tuple(sorted(int(local) for local in raw_pattern))
            target_slice = context.target_slice(target)
            local_count = target_slice.stop - target_slice.start
            if (
                len(pattern) != len(set(pattern))
                or any(local < 0 or local >= local_count for local in pattern)
                or len(pattern) > min(local_count, int(context.strike_limit[target]))
            ):
                return False, 0.0, []
            attack = context.quad_attack[target_slice]
            if len({int(attack[local]) for local in pattern}) != len(pattern):
                return False, 0.0, []
            if branches is not None:
                branch = branches[target]
                selected = set(pattern)
                if not branch.forced.issubset(selected) or branch.forbidden & selected:
                    return False, 0.0, []
            resource_index, resource_value = context.local_pattern_resources(
                target, pattern
            )
            resource_used[resource_index] += resource_value
            if np.any(
                resource_used[resource_index]
                > context.resource_capacity[resource_index] + 1e-8
            ):
                return False, 0.0, []
            value += context.pattern_value(target, pattern)
            normalized.append(pattern)
        if np.any(resource_used > context.resource_capacity + 1e-8):
            return False, 0.0, []
        return True, float(value), normalized

    def _initial_incumbent(
        self, root: Node
    ) -> tuple[float, list[tuple[int, ...]]]:
        feasible, incumbent, patterns = self._heuristic_solution(root)
        if not feasible:
            incumbent = 0.0
            patterns = [tuple() for _ in range(self.context.target_num)]
        if self.initial_patterns is not None:
            external_ok, external_value, external_patterns = (
                self._validate_pattern_solution(self.initial_patterns, root.branches)
            )
            if external_ok and external_value > incumbent + self.config.integer_tolerance:
                incumbent = external_value
                patterns = external_patterns
                if self.config.verbose:
                    print(
                        f"WARM_START accepted objective={incumbent:.10f}",
                        flush=True,
                    )
            elif self.config.verbose:
                print(
                    f"WARM_START ignored valid={int(external_ok)} "
                    f"objective={external_value:.10f}",
                    flush=True,
                )
            if not external_ok:
                self.initial_patterns = None
        # A small root-only multi-start repair uses dynamic marginal return and
        # current residual resource pressure.  It is activated for temporally
        # conflict-heavy large cases; loose short-window cases do not pay its
        # preprocessing cost because the basic greedy incumbent is sufficient.
        mean_duration = (
            float(np.mean(self.context.quad_end - self.context.quad_begin))
            if self.context.quad_count
            else 0.0
        )
        if self.context.quad_count >= 40_000 and mean_duration >= 1.5:
            for candidate_limit, pressure_weight in ((64, 0.25), (96, 0.50)):
                repaired_ok, repaired_value, repaired_patterns = (
                    self._dynamic_greedy_incumbent(
                        root,
                        candidate_limit=candidate_limit,
                        pressure_weight=pressure_weight,
                    )
                )
                if repaired_ok and repaired_value > incumbent + self.config.integer_tolerance:
                    incumbent = repaired_value
                    patterns = repaired_patterns
                    if self.config.verbose:
                        print(
                            f"ROOT_DYNAMIC_GREEDY objective={incumbent:.10f} "
                            f"limit={candidate_limit} pressure={pressure_weight:.2f}",
                            flush=True,
                        )
        return float(incumbent), patterns

    def _dynamic_greedy_incumbent(
        self,
        node: Node,
        *,
        candidate_limit: int,
        pressure_weight: float,
    ) -> tuple[bool, float, list[tuple[int, ...]]]:
        """Construct a feasible incumbent with dynamic marginal returns."""
        context = self.context
        patterns = [tuple(sorted(branch.forced)) for branch in node.branches]
        resource_used = np.zeros(context.resource_count, dtype=np.float64)
        target_used = np.zeros(context.target_num, dtype=np.int64)
        success_product = np.ones(context.target_num, dtype=np.float64)
        used_attacks: list[set[int]] = [set() for _ in range(context.target_num)]
        for target, pattern in enumerate(patterns):
            target_slice = context.target_slice(target)
            attacks = context.quad_attack[target_slice]
            if len(pattern) > min(
                target_slice.stop - target_slice.start,
                int(context.strike_limit[target]),
            ):
                return False, 0.0, []
            for local in pattern:
                if local < 0 or local >= attacks.size:
                    return False, 0.0, []
                attack = int(attacks[local])
                if attack in used_attacks[target]:
                    return False, 0.0, []
                used_attacks[target].add(attack)
                global_quad = int(context.target_offsets[target]) + int(local)
                success_product[target] *= 1.0 - float(
                    context.quad_probability[global_quad]
                )
            indices, values = context.local_pattern_resources(target, pattern)
            if indices.size:
                resource_used[indices] += values
                if np.any(
                    resource_used[indices]
                    > context.resource_capacity[indices] + 1e-9
                ):
                    return False, 0.0, []
            target_used[target] = len(pattern)

        pools: list[np.ndarray] = []
        pool_resources: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
        limit = max(8, int(candidate_limit))
        for target in range(context.target_num):
            target_slice = context.target_slice(target)
            local_count = target_slice.stop - target_slice.start
            if local_count == 0:
                pools.append(np.empty(0, dtype=np.int64))
                pool_resources.append({})
                continue
            local = np.arange(local_count, dtype=np.int64)
            global_quad = int(context.target_offsets[target]) + local
            base = context.target_value[target] * context.quad_probability[global_quad]
            order = np.argsort(-base, kind="stable")[: min(limit, local_count)]
            forced = np.asarray(sorted(node.branches[target].forced), dtype=np.int64)
            pool = np.unique(np.concatenate((order, forced)))
            pools.append(pool)
            cached: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for local_value in pool:
                local = int(local_value)
                cached[local] = context.local_pattern_resources(target, (local,))
            pool_resources.append(cached)

        while True:
            best: tuple[float, int, np.ndarray, np.ndarray] | None = None
            for target, local_pool in enumerate(pools):
                target_slice = context.target_slice(target)
                cap = min(
                    target_slice.stop - target_slice.start,
                    int(context.strike_limit[target]),
                )
                if target_used[target] >= cap:
                    continue
                branch = node.branches[target]
                for local_value in local_pool:
                    local = int(local_value)
                    if local in branch.forbidden or local in branch.forced:
                        continue
                    global_quad = int(context.target_offsets[target]) + local
                    attack = int(context.quad_attack[global_quad])
                    if attack in used_attacks[target]:
                        continue
                    indices, values = pool_resources[target][local]
                    if indices.size and np.any(
                        resource_used[indices] + values
                        > context.resource_capacity[indices] + 1e-9
                    ):
                        continue
                    probability = float(context.quad_probability[global_quad])
                    marginal = float(context.target_value[target]) * probability * success_product[target]
                    remaining = (
                        context.resource_capacity[indices] - resource_used[indices]
                        if indices.size
                        else np.empty(0, dtype=np.float64)
                    )
                    pressure = float(
                        np.sum(values / np.maximum(1e-9, remaining))
                    ) if indices.size else 0.0
                    duration = float(
                        context.quad_end[global_quad] - context.quad_begin[global_quad]
                    )
                    score = marginal / (
                        1.0
                        + pressure_weight * pressure
                        + 0.02 * max(0.0, duration)
                    )
                    if best is None or score > best[0]:
                        best = (score, target, indices, values)
                        best_local = local
                        best_probability = probability
            if best is None or best[0] <= 1e-12:
                break
            _, target, indices, values = best
            local = int(best_local)
            patterns[target] = tuple(sorted(patterns[target] + (local,)))
            target_used[target] += 1
            used_attacks[target].add(
                int(context.quad_attack[int(context.target_offsets[target]) + local])
            )
            success_product[target] *= 1.0 - best_probability
            if indices.size:
                resource_used[indices] += values

        valid, value, checked = self._validate_pattern_solution(patterns, node.branches)
        return (valid, float(value), checked) if valid else (False, 0.0, [])

    def _initial_columns(
        self, node: Node
    ) -> tuple[list[Column], bool, float, list[tuple[int, ...]]]:
        context = self.context
        columns = self._filter_columns(node.columns, node) if node.columns else []
        keys = [{c.pattern for c in columns if c.target == j} for j in range(context.target_num)]
        feasible, heuristic_value, heuristic_patterns = self._heuristic_solution(node)
        for target in range(context.target_num):
            branch = node.branches[target]
            target_slice = context.target_slice(target)
            n = target_slice.stop - target_slice.start
            cap = min(n, int(context.strike_limit[target]))
            attacks = context.quad_attack[target_slice]
            if len(branch.forced) > cap:
                return columns, False, -math.inf, []

            def add(pattern: tuple[int, ...]) -> None:
                pattern = tuple(sorted(set(pattern)))
                column = self._make_column(target, pattern)
                if pattern not in keys[target] and self._column_allowed(column, branch):
                    columns.append(column)
                    keys[target].add(pattern)

            add(tuple(sorted(branch.forced)))
            if n == 0:
                if not keys[target]:
                    return columns, False, -math.inf, []
                continue
            if self.hgnn_initial_patterns is not None:
                for pattern in self.hgnn_initial_patterns[target]:
                    add(tuple(sorted(branch.forced | set(pattern))))
            if self.auxiliary_initial_patterns is not None:
                for pattern in self.auxiliary_initial_patterns[target]:
                    add(tuple(sorted(branch.forced | set(pattern))))
            probability = context.quad_probability[target_slice]
            order = np.argsort(-probability)
            replace_heuristic_columns = (
                self.hgnn_initial_patterns is not None
                and self.config.hgnn_replace_heuristic_columns
            ) or (
                self.auxiliary_initial_patterns is not None
                and self.config.auxiliary_replace_heuristic_columns
            )
            if not replace_heuristic_columns:
                for local in order[: min(self.config.initial_singletons, n)]:
                    add(tuple(sorted(branch.forced | {int(local)})))
                if feasible:
                    add(heuristic_patterns[target])
            elif feasible:
                # The incumbent must remain in the RMP even when optimized
                # seed columns replace the fixed probability/greedy columns.
                add(heuristic_patterns[target])
            if self.initial_patterns is not None:
                add(self.initial_patterns[target])
            if not replace_heuristic_columns:
                greedy = list(sorted(branch.forced))
                used = {int(attacks[q]) for q in greedy}
                greedy_limit = min(cap, len(greedy) + self.config.initial_greedy_patterns)
                for local in order:
                    local = int(local)
                    if local in branch.forbidden or local in greedy:
                        continue
                    identity = int(attacks[local])
                    if identity in used:
                        continue
                    greedy.append(local)
                    greedy.sort()
                    used.add(identity)
                    add(tuple(greedy))
                    if len(greedy) >= greedy_limit:
                        break
            if not any(c.target == target for c in columns):
                return columns, False, -math.inf, []
        if node.depth == 0 and self.initial_rmp_column_count == 0:
            self.initial_rmp_column_count = len(columns)
        return (
            columns,
            True,
            float(heuristic_value) if feasible else -math.inf,
            heuristic_patterns if feasible else [],
        )

    def _prepare_global_node(
        self, node: Node
    ) -> tuple[
        list[Column], IncrementalMaster, bool, float, list[tuple[int, ...]]
    ]:
        seed_node = Node(
            branches=node.branches,
            depth=node.depth,
            estimated_bound=node.estimated_bound,
            columns=self._global_columns,
        )
        local_columns, ok, heuristic_value, heuristic_patterns = self._initial_columns(
            seed_node
        )
        if not ok:
            if self._global_master is None:
                raise RuntimeError("Global master was not initialized")
            return self._global_columns, self._global_master, False, -math.inf, []
        new_columns: list[Column] = []
        for column in local_columns:
            if column.pattern not in self._global_keys[column.target]:
                self._global_columns.append(column)
                self._global_keys[column.target].add(column.pattern)
                new_columns.append(column)
        if self._global_master is None:
            self._global_master = IncrementalMaster(
                self.context,
                self._global_columns,
                self.clique_cuts,
                backend=self.master_solver,
            )
        elif new_columns:
            self._global_master.add_columns(new_columns)
        allowed = np.asarray(
            [
                self._column_allowed(column, node.branches[column.target])
                for column in self._global_columns
            ],
            dtype=bool,
        )
        self._global_master.set_allowed_columns(allowed)
        for target in range(self.context.target_num):
            if not any(
                allowed[index] and column.target == target
                for index, column in enumerate(self._global_columns)
            ):
                return self._global_columns, self._global_master, False, -math.inf, []
        return (
            self._global_columns,
            self._global_master,
            True,
            heuristic_value,
            heuristic_patterns,
        )

    def _solve_master(self, columns: list[Column]) -> MasterSolution:
        return IncrementalMaster(
            self.context,
            columns,
            self.clique_cuts,
            backend=self.master_solver,
        ).solve()

    @staticmethod
    def _certified_node_upper_bound(
        master: MasterSolution, pricing: PricingBatch
    ) -> float:
        """Lift the restricted-master value by exact residual RC bounds.

        Target convexity permits at most one selected pattern per target, so
        the full-master improvement is bounded by the sum of each target's
        positive maximum unseen reduced cost.  One upward FP64 step protects
        the final addition from rounding downward.
        """
        residual = pricing.residual_upper_bounds
        if np.any(np.isnan(residual)):
            return math.inf
        improvement = float(np.maximum(residual, 0.0).sum(dtype=np.float64))
        value = float(master.objective + improvement)
        if not math.isfinite(value):
            return value
        return float(np.nextafter(np.float64(value), np.float64(math.inf)))

    def _solve_node(self, node: Node) -> NodeSolution:
        output = NodeSolution()
        if not self._branch_feasible(node):
            return output
        if (
            self.config.use_global_column_pool
            and self._incremental_master_available
        ):
            (
                columns,
                incremental,
                initial_ok,
                heuristic_value,
                heuristic_patterns,
            ) = self._prepare_global_node(node)
        else:
            (
                columns,
                initial_ok,
                heuristic_value,
                heuristic_patterns,
            ) = self._initial_columns(node)
            incremental = (
                IncrementalMaster(
                    self.context,
                    columns,
                    self.clique_cuts,
                    backend=self.master_solver,
                )
                if self._incremental_master_available
                else None
            )
        if not initial_ok:
            return output
        output.heuristic_value = heuristic_value
        output.heuristic_patterns = heuristic_patterns
        for iteration in range(1, self.config.max_cg_iterations + 1):
            if self._time_exceeded():
                output.feasible = True
                output.stop_reason = "time_limit"
                return output
            master = incremental.solve() if incremental is not None else self._solve_master(columns)
            output.master_seconds += master.solve_seconds
            if not master.success:
                output.stop_reason = "master_failure"
                return output
            existing = [set() for _ in range(self.context.target_num)]
            for column in columns:
                if self._column_allowed(column, node.branches[column.target]):
                    existing[column.target].add(column.pattern)
            pricing: PricingBatch = self._price_iteration(
                master.dual_resource,
                master.dual_target,
                master.dual_clique,
                node.branches,
                existing,
                node_depth=node.depth,
            )
            output.pricing_seconds += pricing.wall_seconds
            output.pricing_evaluations += pricing.pattern_evaluations
            added = 0
            new_columns: list[Column] = []
            for target, price in enumerate(pricing.targets):
                for pattern, reduced_cost in zip(price.patterns, price.reduced_costs):
                    if reduced_cost <= self.config.pricing_tolerance:
                        continue
                    if pattern not in existing[target]:
                        column = self._make_column(target, pattern)
                        if self.config.use_global_column_pool:
                            if pattern in self._global_keys[target]:
                                continue
                            self._global_columns.append(column)
                            self._global_keys[target].add(pattern)
                        else:
                            columns.append(column)
                        new_columns.append(column)
                        existing[target].add(pattern)
                        added += 1
            if incremental is not None and new_columns:
                incremental.add_columns(new_columns)
            if added == 0:
                certified_bound = self._certified_node_upper_bound(master, pricing)
                if (
                    node.depth == 0
                    and (
                        self.config.use_conflict_clique_cuts
                        or self.config.use_time_interval_clique_cuts
                    )
                    and self.clique_cut_rounds < self.config.max_root_cut_rounds
                ):
                    if not math.isfinite(self.root_bound_before_cuts):
                        self.root_bound_before_cuts = certified_bound
                    cuts = self._separate_root_clique_cuts(columns, master.x)
                    if cuts:
                        self._activate_clique_cuts(cuts, incremental)
                        if self.config.verbose:
                            print(
                                f"  ROOT_CLIQUE_CUT round={self.clique_cut_rounds} "
                                f"added={len(cuts)} total={len(self.clique_cuts)} "
                                f"bound_before={certified_bound:.10f}",
                                flush=True,
                            )
                        continue
                rounded_value, rounded_patterns = self._lp_rounding_incumbent(
                    node,
                    columns,
                    master.x,
                    output.heuristic_patterns,
                )
                if rounded_value > output.heuristic_value + self.config.integer_tolerance:
                    output.heuristic_value = rounded_value
                    output.heuristic_patterns = rounded_patterns
                output.feasible = True
                output.converged = all(price.complete for price in pricing.targets)
                output.upper_bound = certified_bound
                output.x = master.x
                output.dual_resource = master.dual_resource
                output.dual_target = master.dual_target
                output.columns = columns
                output.iterations = iteration
                return output
            if self.config.verbose:
                print(
                    f"  CG {iteration:03d}: obj={master.objective:.10f} "
                    f"cols={len(columns)} added={added} "
                    f"lp={master.solve_seconds:.3f}s price={pricing.wall_seconds:.3f}s",
                    flush=True,
                )
        output.feasible = True
        output.stop_reason = "cg_iteration_limit"
        return output

    def _prepare_worker_node(
        self, state: _WorkerState, node: Node
    ) -> tuple[
        list[Column], IncrementalMaster | None, bool, float,
        list[tuple[int, ...]], list[Column]
    ]:
        """Prepare a node against a thread-owned persistent master.

        ``_initial_columns`` intentionally receives the worker's full local
        pool, then filters it for the node.  The filtered list is only used to
        decide feasibility; the worker retains all columns so its HiGHS model
        and simplex basis remain reusable for the next node.
        """
        self._sync_worker_columns(state)
        seed_node = Node(
            branches=node.branches,
            depth=node.depth,
            estimated_bound=node.estimated_bound,
            columns=state.columns,
        )
        local_columns, ok, heuristic_value, heuristic_patterns = (
            self._initial_columns(seed_node)
        )
        new_columns: list[Column] = []
        for column in local_columns:
            keys = state.keys[column.target]
            if column.pattern in keys:
                continue
            state.columns.append(column)
            keys.add(column.pattern)
            new_columns.append(column)
        if state.master is None:
            if not state.columns:
                return (
                    state.columns,
                    None,
                    False,
                    -math.inf,
                    [],
                    new_columns,
                )
            state.master = IncrementalMaster(
                self.context,
                state.columns,
                self.clique_cuts,
                backend=self.master_solver,
            )
        elif new_columns:
            state.master.add_columns(new_columns)
        if not ok:
            return (
                state.columns,
                state.master,
                False,
                -math.inf,
                [],
                new_columns,
            )
        allowed = np.asarray(
            [
                self._column_allowed(column, node.branches[column.target])
                for column in state.columns
            ],
            dtype=bool,
        )
        state.master.set_allowed_columns(allowed)
        for target in range(self.context.target_num):
            if not any(
                allowed[index] and column.target == target
                for index, column in enumerate(state.columns)
            ):
                return (
                    state.columns,
                    state.master,
                    False,
                    -math.inf,
                    [],
                    new_columns,
                )
        return (
            state.columns,
            state.master,
            True,
            heuristic_value,
            heuristic_patterns,
            new_columns,
        )

    def _solve_node_worker(self, node: Node) -> NodeSolution:
        """Solve one node using the calling thread's private HiGHS model."""
        output = NodeSolution()
        if not self._branch_feasible(node):
            return output
        state = self._get_worker_state()
        (
            columns,
            incremental,
            initial_ok,
            heuristic_value,
            heuristic_patterns,
            node_new_columns,
        ) = self._prepare_worker_node(state, node)
        output.new_columns.extend(node_new_columns)
        if not initial_ok or incremental is None:
            return output
        output.heuristic_value = heuristic_value
        output.heuristic_patterns = heuristic_patterns
        for iteration in range(1, self.config.max_cg_iterations + 1):
            if self._time_exceeded():
                output.feasible = True
                output.stop_reason = "time_limit"
                output.columns = list(columns)
                return output
            master = incremental.solve()
            output.master_seconds += master.solve_seconds
            if not master.success:
                output.stop_reason = "master_failure"
                output.columns = list(columns)
                return output
            existing = [set() for _ in range(self.context.target_num)]
            for column in columns:
                if self._column_allowed(column, node.branches[column.target]):
                    existing[column.target].add(column.pattern)
            pricing = self._price_iteration(
                master.dual_resource,
                master.dual_target,
                master.dual_clique,
                node.branches,
                existing,
                node_depth=node.depth,
            )
            output.pricing_seconds += pricing.wall_seconds
            output.pricing_evaluations += pricing.pattern_evaluations
            added = 0
            new_columns: list[Column] = []
            for target, price in enumerate(pricing.targets):
                for pattern, reduced_cost in zip(price.patterns, price.reduced_costs):
                    if reduced_cost <= self.config.pricing_tolerance:
                        continue
                    if pattern not in existing[target]:
                        keys = state.keys[target]
                        if pattern in keys:
                            # A column may have arrived through the global
                            # snapshot but be disabled at this branch.  Such a
                            # pattern cannot be a valid priced result here;
                            # keep the guard for numerical/duplicate safety.
                            continue
                        column = self._make_column(target, pattern)
                        state.columns.append(column)
                        keys.add(pattern)
                        columns = state.columns
                        new_columns.append(column)
                        node_new_columns.append(column)
                        existing[target].add(pattern)
                        added += 1
            if incremental is not None and new_columns:
                incremental.add_columns(new_columns)
            if added == 0:
                rounded_value, rounded_patterns = self._lp_rounding_incumbent(
                    node,
                    list(columns),
                    master.x,
                    output.heuristic_patterns,
                )
                if rounded_value > output.heuristic_value + self.config.integer_tolerance:
                    output.heuristic_value = rounded_value
                    output.heuristic_patterns = rounded_patterns
                output.feasible = True
                output.converged = all(price.complete for price in pricing.targets)
                output.upper_bound = self._certified_node_upper_bound(master, pricing)
                output.x = master.x
                output.dual_resource = master.dual_resource
                output.dual_target = master.dual_target
                output.columns = list(columns)
                output.iterations = iteration
                return output
            if self.config.verbose:
                print(
                    f"  CG worker {self._worker_state_count:02d} {iteration:03d}: "
                    f"obj={master.objective:.10f} cols={len(columns)} added={added} "
                    f"lp={master.solve_seconds:.3f}s price={pricing.wall_seconds:.3f}s",
                    flush=True,
                )
        output.feasible = True
        output.stop_reason = "cg_iteration_limit"
        output.columns = list(columns)
        return output

    def _extract_integer(
        self, columns: list[Column], x: np.ndarray
    ) -> tuple[bool, float, list[tuple[int, ...]]]:
        patterns: list[tuple[int, ...]] = []
        value = 0.0
        for target in range(self.context.target_num):
            indices = [i for i, column in enumerate(columns) if column.target == target]
            values = x[indices]
            if np.any((values > self.config.integer_tolerance) & (values < 1 - self.config.integer_tolerance)):
                return False, 0.0, []
            position = int(np.argmax(values))
            if values[position] < 1 - self.config.integer_tolerance:
                return False, 0.0, []
            column = columns[indices[position]]
            patterns.append(column.pattern)
            value += column.value
        valid, checked_value, checked_patterns = self._validate_pattern_solution(patterns)
        if not valid:
            return False, 0.0, []
        return True, float(checked_value), checked_patterns

    @staticmethod
    def _mip_start_indices(
        columns: list[Column], patterns: list[tuple[int, ...]]
    ) -> np.ndarray | None:
        """Map an incumbent pattern vector to RMP columns when possible."""
        if len(patterns) == 0:
            return None
        indices: list[int] = []
        for target, pattern in enumerate(patterns):
            match = next(
                (
                    index
                    for index, column in enumerate(columns)
                    if column.target == target and column.pattern == pattern
                ),
                None,
            )
            if match is None:
                return None
            indices.append(int(match))
        return np.asarray(indices, dtype=np.int32)

    def _lp_rounding_incumbent(
        self,
        node: Node,
        columns: list[Column],
        x: np.ndarray,
        seed_patterns: list[tuple[int, ...]] | None = None,
    ) -> tuple[float, list[tuple[int, ...]]]:
        """Repair LP-support columns into a feasible integer incumbent.

        Each target contributes one pattern column.  Targets are processed in
        a resource-pressure order and several deterministic column orderings
        are tried.  This is deliberately a cheap repair heuristic: it never
        changes the LP bound and every returned pattern is revalidated against
        the original model.
        """
        context = self.context
        best_value = -math.inf
        best_patterns: list[tuple[int, ...]] = []
        if seed_patterns:
            valid, value, patterns = self._validate_pattern_solution(
                seed_patterns, node.branches
            )
            if valid:
                best_value, best_patterns = value, patterns

        options: list[list[tuple[float, float, Column]]] = [
            [] for _ in range(context.target_num)
        ]
        target_pressure = np.zeros(context.target_num, dtype=np.float64)
        for index, column in enumerate(columns):
            if index >= x.size or x[index] <= self.config.integer_tolerance:
                continue
            if not self._column_allowed(column, node.branches[column.target]):
                continue
            target = int(column.target)
            value_scale = max(1e-12, abs(float(context.target_value[target])))
            resource_pressure = 0.0
            if column.resource_index.size:
                resource_pressure = float(
                    np.sum(
                        column.resource_value
                        / np.maximum(
                            1e-9,
                            context.resource_capacity[column.resource_index],
                        )
                    )
                )
            options[target].append(
                (float(x[index]), float(column.value) / value_scale, column)
            )
            target_pressure[target] = max(target_pressure[target], resource_pressure)

        # Patterns with forced quads must be handled first; among the others,
        # process the most resource-intensive targets before loose ones.
        target_order = sorted(
            range(context.target_num),
            key=lambda target: (
                -len(node.branches[target].forced),
                -target_pressure[target],
                target,
            ),
        )
        for mode in range(3):
            resource_used = np.zeros(context.resource_count, dtype=np.float64)
            patterns = [tuple() for _ in range(context.target_num)]
            feasible = True
            for target in target_order:
                branch = node.branches[target]
                target_options = options[target]
                if mode == 0:
                    ordered = sorted(
                        target_options,
                        key=lambda item: (-item[0], -item[1], item[2].pattern),
                    )
                elif mode == 1:
                    ordered = sorted(
                        target_options,
                        key=lambda item: (-item[1], -item[0], item[2].pattern),
                    )
                else:
                    ordered = sorted(
                        target_options,
                        key=lambda item: (
                            -(0.70 * item[0] + 0.30 * item[1]),
                            item[2].pattern,
                        ),
                    )
                selected: Column | None = None
                for _, _, candidate in ordered:
                    if candidate.resource_index.size and np.any(
                        resource_used[candidate.resource_index]
                        + candidate.resource_value
                        > context.resource_capacity[candidate.resource_index] + 1e-9
                    ):
                        continue
                    selected = candidate
                    break
                if selected is None:
                    if branch.forced:
                        feasible = False
                        break
                    # The empty pattern is always a valid target-column
                    # fallback and leaves resources available for later targets.
                    continue
                patterns[target] = selected.pattern
                if selected.resource_index.size:
                    resource_used[selected.resource_index] += selected.resource_value
            if not feasible:
                continue
            valid, value, checked = self._validate_pattern_solution(
                patterns, node.branches
            )
            if valid and value > best_value + self.config.integer_tolerance:
                best_value, best_patterns = value, checked
        return float(best_value), best_patterns

    def _branch_candidates(
        self, columns: list[Column], x: np.ndarray
    ) -> list[tuple[int, int, float]]:
        candidates: list[tuple[int, int, float]] = []
        for target in range(self.context.target_num):
            target_slice = self.context.target_slice(target)
            usage = np.zeros(target_slice.stop - target_slice.start, dtype=np.float64)
            for index, column in enumerate(columns):
                if column.target != target or x[index] <= self.config.integer_tolerance:
                    continue
                if column.pattern:
                    usage[list(column.pattern)] += x[index]
            fractional = np.flatnonzero(
                (usage > self.config.integer_tolerance)
                & (usage < 1 - self.config.integer_tolerance)
            )
            for local in fractional:
                candidates.append((target, int(local), float(usage[local])))
        return candidates

    def _restricted_branch_bound(
        self,
        node: Node,
        columns: list[Column],
        target: int,
        local: int,
    ) -> float:
        """Solve two restricted-master child LPs for a cheap strong label."""
        values: list[float] = []
        for forced in (False, True):
            branches = list(node.branches)
            old = branches[target]
            branches[target] = TargetBranch(
                forced=old.forced | ({local} if forced else set()),
                forbidden=old.forbidden | ({local} if not forced else set()),
            )
            child = Node(branches=branches, depth=node.depth + 1)
            allowed = [column for column in columns if self._column_allowed(column, child.branches[column.target])]
            if not allowed:
                values.append(-math.inf)
                continue
            master = self._solve_master(allowed)
            values.append(float(master.objective) if master.success else -math.inf)
        return float(max(values))

    def _choose_branch(
        self,
        node: Node,
        columns: list[Column],
        x: np.ndarray,
        dual_resource: np.ndarray | None = None,
        dual_target: np.ndarray | None = None,
        parent_bound: float = math.inf,
    ) -> tuple[int, int] | None:
        candidates = self._branch_candidates(columns, x)
        if not candidates:
            return None
        if self.branch_ranker is not None:
            if dual_resource is None:
                dual_resource = np.zeros(self.context.resource_count, dtype=np.float64)
            if dual_target is None:
                dual_target = np.zeros(self.context.target_num, dtype=np.float64)
            features = build_branch_features(
                self.context, columns, x, dual_resource, dual_target, candidates
            )
            graph = self._dual_hgnn_graph(
                dual_resource if dual_resource is not None else np.zeros(self.context.resource_count),
                dual_target if dual_target is not None else np.zeros(self.context.target_num),
                np.zeros(len(self.clique_cuts), dtype=np.float64), node.branches,
                [
                    {
                        column.pattern
                        for column in columns
                        if column.target == target
                    }
                    for target in range(self.context.target_num)
                ],
            )
            scores = self.branch_ranker.predict(graph, features, candidates)
            self.branch_ranker_calls += 1
            order = np.argsort(-scores, kind="stable")
            return candidates[int(order[0])][:2]
        if self.branch_training_logger is not None:
            limit = max(2, int(self.config.branch_training_candidates))
            ordered = sorted(
                candidates,
                key=lambda item: (abs(item[2] - 0.5), item[0], item[1]),
            )[:limit]
            labels = []
            for target, local, _ in ordered:
                child_bound = self._restricted_branch_bound(node, columns, target, local)
                labels.append(float(parent_bound - child_bound))
            if dual_resource is None:
                dual_resource = np.zeros(self.context.resource_count, dtype=np.float64)
            if dual_target is None:
                dual_target = np.zeros(self.context.target_num, dtype=np.float64)
            features = build_branch_features(
                self.context, columns, x, dual_resource, dual_target, ordered
            )
            graph = self._dual_hgnn_graph(
                dual_resource,
                dual_target,
                np.zeros(len(self.clique_cuts), dtype=np.float64),
                node.branches,
                [
                    {
                        column.pattern
                        for column in columns
                        if column.target == target
                    }
                    for target in range(self.context.target_num)
                ],
            )
            self.branch_training_logger.append(
                graph, features, np.asarray(labels), ordered,
                node_depth=node.depth, parent_bound=parent_bound,
            )
        if self.config.branch_strategy == "reliable":
            ordered = sorted(
                candidates,
                key=lambda item: (abs(item[2] - 0.5), item[0], item[1]),
            )[: min(len(candidates), int(self.config.branch_strong_candidates))]
            labels: list[tuple[float, float, int, int]] = []
            for target, local, usage in ordered:
                child_bound = self._restricted_branch_bound(
                    node, columns, target, local
                )
                if math.isfinite(parent_bound) and math.isfinite(child_bound):
                    gain = max(0.0, float(parent_bound - child_bound))
                else:
                    gain = 0.0
                labels.append(
                    (gain, 4.0 * usage * (1.0 - usage), target, local)
                )
            if labels:
                labels.sort(
                    key=lambda item: (-item[0], -item[1], item[2], item[3])
                )
                return labels[0][2], labels[0][3]

        # With a single allowed strike per target, temporal-overlap pressure
        # is largely redundant with target convexity and can distort the
        # legacy fractional choice.  Keep the hybrid rule for genuinely
        # multi-strike instances where those conflicts matter.
        use_fractional = self.config.branch_strategy in {"fractional", "reliable"} or (
            self.config.branch_strategy == "hybrid_conflict"
            and int(np.max(self.context.strike_limit)) <= 1
        )
        if use_fractional:
            best = min(
                candidates,
                key=lambda item: (abs(item[2] - 0.5), item[0], item[1]),
            )
            return best[:2]

        # Hybrid score: retain the strong fractional signal, then prefer
        # quads involved in many active time overlaps and under-pressure
        # resources.  The pairwise computation is capped to keep branching
        # overhead small on very large RMPs.
        base = np.asarray(
            [4.0 * item[2] * (1.0 - item[2]) for item in candidates],
            dtype=np.float64,
        )
        shortlist_limit = min(384, len(candidates))
        shortlist = np.argsort(-base, kind="stable")[:shortlist_limit]
        global_quad = np.asarray(
            [
                int(self.context.target_offsets[target]) + int(local)
                for target, local, _ in candidates
            ],
            dtype=np.int64,
        )
        overlap_pressure = np.zeros(len(candidates), dtype=np.float64)
        if shortlist_limit > 1:
            q = global_quad[shortlist]
            radar = self.context.quad_radar[q]
            begin = self.context.quad_begin[q]
            end = self.context.quad_end[q]
            demand = self.context.target_channel_demand[
                self.context.quad_target[q]
            ]
            usage = np.asarray([candidates[int(i)][2] for i in shortlist])
            overlap = (
                (radar[:, None] == radar[None, :])
                & (np.minimum(end[:, None], end[None, :])
                   > np.maximum(begin[:, None], begin[None, :]))
            )
            np.fill_diagonal(overlap, False)
            weight = usage[None, :] * np.minimum(
                demand[:, None], demand[None, :]
            )
            local_pressure = (overlap * weight).sum(axis=1)
            overlap_pressure[shortlist] = local_pressure

        resource_pressure = np.zeros(len(candidates), dtype=np.float64)
        for position, q_value in enumerate(global_quad[shortlist]):
            q = int(q_value)
            target = int(self.context.quad_target[q])
            local = q - int(self.context.target_offsets[target])
            indices, values = self.context.local_pattern_resources(target, (local,))
            if indices.size:
                resource_pressure[int(shortlist[position])] = float(
                    np.sum(values / np.maximum(1e-9, self.context.resource_capacity[indices]))
                )
        def normalize(values: np.ndarray) -> np.ndarray:
            maximum = float(np.max(values)) if values.size else 0.0
            return values / maximum if maximum > 1e-12 else values

        scores = (
            base
            + 0.30 * normalize(overlap_pressure)
            + 0.20 * normalize(resource_pressure)
        )
        best_index = int(np.argmax(scores))
        return candidates[best_index][:2]

    def _push(self, queue: list[tuple[float, int, Node]], node: Node) -> None:
        self._queue_id += 1
        heapq.heappush(queue, (-node.estimated_bound, self._queue_id, node))

    def _solve_sequential(self) -> SolveResult:
        self.started = time.perf_counter()
        root = Node([TargetBranch() for _ in range(self.context.target_num)])
        incumbent, incumbent_patterns = self._initial_incumbent(root)
        initial_incumbent = incumbent
        queue: list[tuple[float, int, Node]] = []
        self._push(queue, root)
        complete = True
        message = "optimal"
        nodes_processed = 0
        branch_count = 0
        total_cg = 0
        total_columns = 0
        total_evaluations = 0
        total_master_seconds = 0.0
        total_pricing_seconds = 0.0
        history: list[dict[str, Any]] = []
        best_global_upper = math.inf

        while queue:
            if self._time_exceeded():
                complete = False
                message = "time_limit"
                break
            if nodes_processed >= self.config.max_nodes:
                complete = False
                message = "node_limit"
                break
            _, _, node = heapq.heappop(queue)
            nodes_processed += 1
            node_solution = self._solve_node(node)
            total_master_seconds += node_solution.master_seconds
            total_pricing_seconds += node_solution.pricing_seconds
            total_evaluations += node_solution.pricing_evaluations
            if not node_solution.feasible:
                continue
            if node_solution.heuristic_value > incumbent + self.config.integer_tolerance:
                incumbent = node_solution.heuristic_value
                incumbent_patterns = node_solution.heuristic_patterns
            if not node_solution.converged:
                complete = False
                message = node_solution.stop_reason or "cg_not_converged"
                # The popped node is no longer present in ``queue``.  If its
                # CG loop stops early, its inherited parent bound remains the
                # conservative bound for this unresolved subtree.
                best_global_upper = max(
                    best_global_upper,
                    node.estimated_bound,
                    -queue[0][0] if queue else -math.inf,
                )
                break
            total_cg += node_solution.iterations
            total_columns += len(node_solution.columns)
            open_bound = -queue[0][0] if queue else -math.inf
            best_global_upper = max(node_solution.upper_bound, open_bound)
            history.append(
                {
                    "node": nodes_processed,
                    "depth": node.depth,
                    "upper_bound": node_solution.upper_bound,
                    "incumbent": incumbent,
                    "columns": len(node_solution.columns),
                    "iterations": node_solution.iterations,
                }
            )
            if (
                nodes_processed == 1
                and self.config.root_mip_seconds > 0
                and self._global_master is not None
                and self._global_master.column_count == len(node_solution.columns)
            ):
                start_indices = self._mip_start_indices(
                    node_solution.columns, incumbent_patterns
                )
                mip_ok, mip_x, mip_objective, mip_seconds = (
                    self._global_master.solve_integer(
                        self.config.root_mip_seconds,
                        start_indices,
                        (
                            np.flatnonzero(
                                node_solution.x
                                >= 1.0 - self.config.residual_mip_fix_tolerance
                            ).astype(np.int32)
                            if self.config.use_residual_mip_heuristic
                            else None
                        ),
                    )
                )
                if self.config.use_residual_mip_heuristic:
                    fixed_count = int(
                        np.count_nonzero(
                            node_solution.x
                            >= 1.0 - self.config.residual_mip_fix_tolerance
                        )
                    )
                    self.residual_mip_calls += 1
                    self.residual_mip_fixed_columns += fixed_count
                total_master_seconds += mip_seconds
                mip_integer = False
                if mip_ok:
                    mip_integer, mip_value, mip_patterns = self._extract_integer(
                        node_solution.columns, mip_x
                    )
                    if mip_integer and mip_value > incumbent + self.config.integer_tolerance:
                        incumbent = mip_value
                        incumbent_patterns = mip_patterns
                if self.config.verbose:
                    print(
                        f"ROOT_MIP feasible={int(mip_integer)} "
                        f"objective={mip_objective:.10f} incumbent={incumbent:.10f} "
                        f"seconds={mip_seconds:.3f}",
                        flush=True,
                    )
            elif (
                self.config.periodic_mip_nodes > 0
                and nodes_processed % self.config.periodic_mip_nodes == 0
                and self.config.periodic_mip_seconds > 0
                and self._global_master is not None
                and self._global_master.column_count == len(node_solution.columns)
                and node_solution.heuristic_patterns
            ):
                start_indices = self._mip_start_indices(
                    node_solution.columns, node_solution.heuristic_patterns
                )
                mip_ok, mip_x, mip_objective, mip_seconds = (
                    self._global_master.solve_integer(
                        self.config.periodic_mip_seconds,
                        start_indices,
                        (
                            np.flatnonzero(
                                node_solution.x
                                >= 1.0 - self.config.residual_mip_fix_tolerance
                            ).astype(np.int32)
                            if self.config.use_residual_mip_heuristic
                            else None
                        ),
                    )
                )
                if self.config.use_residual_mip_heuristic:
                    fixed_count = int(
                        np.count_nonzero(
                            node_solution.x
                            >= 1.0 - self.config.residual_mip_fix_tolerance
                        )
                    )
                    self.residual_mip_calls += 1
                    self.residual_mip_fixed_columns += fixed_count
                total_master_seconds += mip_seconds
                mip_integer = False
                if mip_ok:
                    mip_integer, mip_value, mip_patterns = self._extract_integer(
                        node_solution.columns, mip_x
                    )
                    if mip_integer and mip_value > incumbent + self.config.integer_tolerance:
                        incumbent = mip_value
                        incumbent_patterns = mip_patterns
                if self.config.verbose:
                    print(
                        f"PERIODIC_MIP node={nodes_processed} "
                        f"feasible={int(mip_integer)} objective={mip_objective:.10f} "
                        f"incumbent={incumbent:.10f} seconds={mip_seconds:.3f}",
                        flush=True,
                    )
            if self.config.verbose:
                print(
                    f"NODE {nodes_processed}: depth={node.depth} "
                    f"ub={node_solution.upper_bound:.10f} incumbent={incumbent:.10f} "
                    f"cg={node_solution.iterations} cols={len(node_solution.columns)}",
                    flush=True,
                )
            # Validate an integral LP point before applying the incumbent
            # pruning test.  A restricted-master MIP heuristic can return a
            # numerically near-tied pattern whose objective is a few ulps
            # below the exact pattern-value recomputation.  The validated
            # integer point must therefore be included in the node bound.
            integer, value, patterns = self._extract_integer(
                node_solution.columns, node_solution.x
            )
            if integer:
                if value > incumbent + self.config.integer_tolerance:
                    incumbent = value
                    incumbent_patterns = patterns
                # The RMP point itself is a feasible integer solution.  When
                # it differs from the residual reduced-cost bound only by
                # solver roundoff, use the exact recomputed value as the
                # node bound rather than declaring an artificial residual gap.
                if value > node_solution.upper_bound:
                    node_solution.upper_bound = value
                elif (
                    value < node_solution.upper_bound
                    and node_solution.upper_bound - value
                    <= 1e-6 * max(1.0, abs(value))
                ):
                    node_solution.upper_bound = value
            if node_solution.upper_bound <= incumbent + self.config.integer_tolerance:
                continue
            if integer:
                if node_solution.upper_bound > incumbent + self.config.integer_tolerance:
                    complete = False
                    message = "integer_residual_gap"
                    best_global_upper = max(best_global_upper, node_solution.upper_bound)
                    break
                continue
            branch = self._choose_branch(
                node,
                node_solution.columns,
                node_solution.x,
                node_solution.dual_resource,
                node_solution.dual_target,
                node_solution.upper_bound,
            )
            if branch is None:
                complete = False
                message = "no_branch_variable"
                break
            branch_count += 1
            target, local = branch
            for forced_value in (False, True):
                branches = list(node.branches)
                old = branches[target]
                if forced_value:
                    new_branch = TargetBranch(
                        forced=old.forced | {local}, forbidden=old.forbidden
                    )
                else:
                    new_branch = TargetBranch(
                        forced=old.forced, forbidden=old.forbidden | {local}
                    )
                branches[target] = new_branch
                child = Node(
                    branches=branches,
                    depth=node.depth + 1,
                    estimated_bound=node_solution.upper_bound,
                    columns=(
                        None
                        if self.config.use_global_column_pool
                        else (
                            self._filter_columns(node_solution.columns, Node(branches))
                            if self.config.inherit_columns
                            else None
                        )
                    ),
                )
                if self._branch_feasible(child):
                    self._push(queue, child)

        if complete and not queue:
            best_global_upper = incumbent
        elif queue:
            best_global_upper = max(best_global_upper, -queue[0][0])
        if not complete:
            best_global_upper = max(best_global_upper, incumbent)
        elapsed = time.perf_counter() - self.started
        try:
            import torch

            peak_gpu_gib = torch.cuda.max_memory_allocated() / 2**30
        except Exception:
            peak_gpu_gib = 0.0
        return SolveResult(
            opt_value=float(incumbent),
            upper_bound=float(best_global_upper),
            proven_optimal=bool(complete and not queue),
            complete=complete,
            message=message,
            total_seconds=elapsed,
            end_to_end_seconds=(
                self.preprocess_seconds + self.pricer.build_seconds + elapsed
            ),
            preprocess_seconds=self.preprocess_seconds,
            universe_build_seconds=self.pricer.build_seconds,
            master_seconds=total_master_seconds,
            pricing_seconds=total_pricing_seconds,
            nodes_processed=nodes_processed,
            branch_count=branch_count,
            total_cg_iterations=total_cg,
            total_columns_solved=total_columns,
            total_pattern_evaluations=total_evaluations,
            clique_cut_count=len(self.clique_cuts),
            clique_cut_rounds=self.clique_cut_rounds,
            root_bound_before_cuts=float(self.root_bound_before_cuts),
            initial_incumbent=float(initial_incumbent),
            incumbent_patterns=incumbent_patterns,
            peak_gpu_gib=float(peak_gpu_gib),
            residual_mip_calls=self.residual_mip_calls,
            residual_mip_fixed_columns=self.residual_mip_fixed_columns,
            branch_ranker_calls=self.branch_ranker_calls,
            history=history,
            config=asdict(self.config),
        )

    def _solve_parallel(self) -> SolveResult:
        """Best-bound branch-and-price with independent node workers.

        The coordinator is the sole owner of the branch heap, incumbent and
        published column registry.  Workers only mutate their own
        ``IncrementalMaster`` and return a frozen node snapshot.  This keeps
        branch bounds exact while allowing independent LP solves to overlap.
        """
        self.started = time.perf_counter()
        root = Node([TargetBranch() for _ in range(self.context.target_num)])
        incumbent, incumbent_patterns = self._initial_incumbent(root)
        initial_incumbent = incumbent
        queue: list[tuple[float, int, Node]] = []
        nodes_processed = 0
        branch_count = 0
        total_cg = 0
        total_columns = 0
        total_evaluations = 0
        total_master_seconds = 0.0
        total_pricing_seconds = 0.0
        history: list[dict[str, Any]] = []
        unresolved_bounds: list[float] = []
        stop_reason = ""
        aborted = False

        def add_children(node: Node, solution: NodeSolution) -> None:
            nonlocal branch_count
            branch = self._choose_branch(
                node,
                solution.columns,
                solution.x,
                solution.dual_resource,
                solution.dual_target,
                solution.upper_bound,
            )
            if branch is None:
                unresolved_bounds.append(solution.upper_bound)
                return
            branch_count += 1
            target, local = branch
            for forced_value in (False, True):
                branches = list(node.branches)
                old = branches[target]
                if forced_value:
                    new_branch = TargetBranch(
                        forced=old.forced | {local}, forbidden=old.forbidden
                    )
                else:
                    new_branch = TargetBranch(
                        forced=old.forced, forbidden=old.forbidden | {local}
                    )
                branches[target] = new_branch
                child = Node(
                    branches=branches,
                    depth=node.depth + 1,
                    estimated_bound=solution.upper_bound,
                    columns=None,
                )
                if self._branch_feasible(child):
                    self._push(queue, child)

        def consume(node: Node, solution: NodeSolution, node_id: int) -> None:
            nonlocal incumbent, incumbent_patterns, total_cg
            nonlocal total_columns, total_evaluations
            nonlocal total_master_seconds, total_pricing_seconds, stop_reason
            nonlocal aborted
            self._publish_columns(solution.new_columns)
            total_master_seconds += solution.master_seconds
            total_pricing_seconds += solution.pricing_seconds
            total_evaluations += solution.pricing_evaluations
            if not solution.feasible:
                return
            if solution.heuristic_value > incumbent + self.config.integer_tolerance:
                incumbent = solution.heuristic_value
                incumbent_patterns = solution.heuristic_patterns
            if not solution.converged:
                unresolved_bounds.append(node.estimated_bound)
                aborted = True
                stop_reason = solution.stop_reason or "cg_not_converged"
                return
            total_cg += solution.iterations
            total_columns += len(solution.columns)
            history.append(
                {
                    "node": node_id,
                    "depth": node.depth,
                    "upper_bound": solution.upper_bound,
                    "incumbent": incumbent,
                    "columns": len(solution.columns),
                    "iterations": solution.iterations,
                }
            )
            if self.config.verbose:
                print(
                    f"NODE {node_id}: depth={node.depth} "
                    f"ub={solution.upper_bound:.10f} incumbent={incumbent:.10f} "
                    f"cg={solution.iterations} cols={len(solution.columns)}",
                    flush=True,
                )
            integer, value, patterns = self._extract_integer(
                solution.columns, solution.x
            )
            if integer:
                if value > incumbent + self.config.integer_tolerance:
                    incumbent = value
                    incumbent_patterns = patterns
                if value > solution.upper_bound:
                    solution.upper_bound = value
                elif (
                    value < solution.upper_bound
                    and solution.upper_bound - value
                    <= 1e-6 * max(1.0, abs(value))
                ):
                    solution.upper_bound = value
            if solution.upper_bound <= incumbent + self.config.integer_tolerance:
                return
            if integer:
                if solution.upper_bound > incumbent + self.config.integer_tolerance:
                    unresolved_bounds.append(solution.upper_bound)
                    aborted = True
                    stop_reason = "integer_residual_gap"
                return
            add_children(node, solution)

        # A single root is inherently serial.  It also seeds the publication
        # log, so workers start with useful columns rather than rebuilding it.
        root_id = 1
        nodes_processed = 1
        root_solution = self._solve_node(root)
        consume(root, root_solution, root_id)
        if aborted:
            stop_reason = stop_reason or "cg_not_converged"
        # The root's mutable HiGHS object is no longer needed once workers take
        # over; keep only its append-only columns.
        self._global_master = None

        futures: dict[Future[NodeSolution], tuple[Node, int]] = {}
        worker_count = int(self.config.node_workers)
        executor: ThreadPoolExecutor | None = None
        try:
            if not aborted:
                executor = ThreadPoolExecutor(
                    max_workers=worker_count,
                    thread_name_prefix="bp-node",
                )
                dispatch_stopped = False
                while queue or futures:
                    if not dispatch_stopped:
                        if self._time_exceeded():
                            dispatch_stopped = True
                            stop_reason = "time_limit"
                        elif nodes_processed >= self.config.max_nodes:
                            dispatch_stopped = True
                            stop_reason = "node_limit"
                        while (
                            not dispatch_stopped
                            and queue
                            and len(futures) < worker_count
                            and nodes_processed < self.config.max_nodes
                        ):
                            _, _, node = heapq.heappop(queue)
                            # A child inherits an exact LP upper bound.  Once
                            # the incumbent reaches it, skipping is certified.
                            if node.estimated_bound <= incumbent + self.config.integer_tolerance:
                                continue
                            nodes_processed += 1
                            future = executor.submit(self._solve_node_worker, node)
                            futures[future] = (node, nodes_processed)
                        if nodes_processed >= self.config.max_nodes and queue:
                            dispatch_stopped = True
                            stop_reason = "node_limit"
                    if not futures:
                        if dispatch_stopped or not queue:
                            break
                        continue
                    done, _ = wait(
                        tuple(futures),
                        timeout=0.05,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done:
                        continue
                    for future in done:
                        node, node_id = futures.pop(future)
                        try:
                            solution = future.result()
                        except Exception as exc:
                            # Preserve the node's parent bound if a worker
                            # fails; it remains an unresolved branch.
                            if self.config.verbose:
                                print(
                                    f"WORKER_FAILURE node={node_id} "
                                    f"error={type(exc).__name__}: {exc}",
                                    flush=True,
                                )
                            unresolved_bounds.append(node.estimated_bound)
                            aborted = True
                            stop_reason = f"worker_failure:{type(exc).__name__}"
                            continue
                        consume(node, solution, node_id)
                        if aborted:
                            dispatch_stopped = True
                    if aborted:
                        dispatch_stopped = True
                # No new work is dispatched after a deadline/failure.  Any
                # remaining futures are drained below so HiGHS objects close
                # cleanly and their parent bounds remain accounted for.
            else:
                futures = {}
        finally:
            if executor is not None:
                if futures:
                    # Cooperative cancellation happens at CG boundaries.  A
                    # running HiGHS call cannot be force-killed safely; retain
                    # its parent bounds while waiting for the worker to exit.
                    for future, (node, _) in list(futures.items()):
                        if future.cancel():
                            unresolved_bounds.append(node.estimated_bound)
                            futures.pop(future, None)
                    for future, (node, node_id) in list(futures.items()):
                        try:
                            solution = future.result()
                        except Exception:
                            unresolved_bounds.append(node.estimated_bound)
                            continue
                        if solution.converged and not aborted:
                            consume(node, solution, node_id)
                        else:
                            unresolved_bounds.append(node.estimated_bound)
                        futures.pop(future, None)
                executor.shutdown(wait=True, cancel_futures=True)

        complete = not aborted and not queue and not futures and not unresolved_bounds
        if complete:
            best_global_upper = incumbent
            message = "optimal"
        else:
            if not stop_reason:
                stop_reason = "time_limit" if self._time_exceeded() else "incomplete"
            message = stop_reason
            bounds = list(unresolved_bounds)
            bounds.extend(item[0] * -1.0 for item in queue)
            # ``item[0]`` is the negated bound in the heap.  Infinity is a
            # valid conservative result when the root/active node was not
            # certified before the limit.
            finite_bounds = [bound for bound in bounds if math.isfinite(bound)]
            best_global_upper = max(incumbent, max(finite_bounds, default=math.inf))
            if any(not math.isfinite(bound) for bound in bounds):
                best_global_upper = math.inf
            best_global_upper = max(best_global_upper, incumbent)
        elapsed = time.perf_counter() - self.started
        try:
            import torch

            peak_gpu_gib = torch.cuda.max_memory_allocated() / 2**30
        except Exception:
            peak_gpu_gib = 0.0
        return SolveResult(
            opt_value=float(incumbent),
            upper_bound=float(best_global_upper),
            proven_optimal=bool(complete),
            complete=bool(complete),
            message=message,
            total_seconds=elapsed,
            end_to_end_seconds=(
                self.preprocess_seconds + self.pricer.build_seconds + elapsed
            ),
            preprocess_seconds=self.preprocess_seconds,
            universe_build_seconds=self.pricer.build_seconds,
            master_seconds=total_master_seconds,
            pricing_seconds=total_pricing_seconds,
            nodes_processed=nodes_processed,
            branch_count=branch_count,
            total_cg_iterations=total_cg,
            total_columns_solved=total_columns,
            total_pattern_evaluations=total_evaluations,
            clique_cut_count=len(self.clique_cuts),
            clique_cut_rounds=self.clique_cut_rounds,
            root_bound_before_cuts=float(self.root_bound_before_cuts),
            initial_incumbent=float(initial_incumbent),
            incumbent_patterns=incumbent_patterns,
            peak_gpu_gib=float(peak_gpu_gib),
            residual_mip_calls=self.residual_mip_calls,
            residual_mip_fixed_columns=self.residual_mip_fixed_columns,
            branch_ranker_calls=self.branch_ranker_calls,
            history=history,
            config=asdict(self.config),
        )

    def solve(self) -> SolveResult:
        """Solve using the requested node worker count."""
        if self.config.node_workers == 1:
            return self._solve_sequential()
        return self._solve_parallel()
