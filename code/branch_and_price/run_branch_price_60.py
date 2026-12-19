"""Run branch-and-price once per final benchmark case with a hard watchdog."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
BP_ROOT = HERE
for root in (BP_ROOT,):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from instance import load_pattern_context  # noqa: E402
from solver import BranchPriceSolver, SolverConfig  # noqa: E402


def fast_mrbch(context: Any) -> SimpleNamespace:
    """Heap implementation of the MRBCH greedy rule used for B&P warm starts."""
    started = time.perf_counter()
    target = context.quad_target.astype(np.int64, copy=False)
    base = context.target_value[target] * context.quad_probability
    active = np.ones(context.quad_count, dtype=bool)
    version = np.zeros(context.target_num, dtype=np.int64)
    survival = np.ones(context.target_num, dtype=np.float64)
    used = np.zeros(context.resource_count, dtype=np.float64)
    patterns = [[] for _ in range(context.target_num)]
    identities = [set() for _ in range(context.target_num)]
    heap: list[tuple[float, int, int, int, int, int, int]] = []
    for q in range(context.quad_count):
        score = float(base[q])
        if score <= 0.0 or not np.isfinite(score):
            active[q] = False
            continue
        heapq.heappush(heap, (-score, int(context.quad_radar[q]),
            int(context.quad_weapon[q]), int(target[q]),
            int(context.quad_launch[q]), q, 0))
    while heap:
        _neg, _r, _w, ti, _launch, q, ver = heapq.heappop(heap)
        if not active[q] or ver != int(version[ti]):
            continue
        active[q] = False
        local = q - int(context.target_offsets[ti])
        if len(patterns[ti]) >= int(context.strike_limit[ti]):
            continue
        attack = int(context.quad_attack[q])
        if attack in identities[ti]:
            continue
        indices, values = context.local_pattern_resources(ti, (local,))
        if np.any(used[indices] + values > context.resource_capacity[indices] + 1e-10):
            continue
        used[indices] += values
        patterns[ti].append(local)
        identities[ti].add(attack)
        survival[ti] *= 1.0 - float(context.quad_probability[q])
        version[ti] += 1
        start, stop = int(context.target_offsets[ti]), int(context.target_offsets[ti + 1])
        for qq in range(start, stop):
            if active[qq]:
                score = float(base[qq]) * float(survival[ti])
                if score > 0.0 and np.isfinite(score):
                    heapq.heappush(heap, (-score, int(context.quad_radar[qq]),
                        int(context.quad_weapon[qq]), ti,
                        int(context.quad_launch[qq]), qq, int(version[ti])))
                else:
                    active[qq] = False
    normalized = [tuple(sorted(row)) for row in patterns]
    objective = sum(context.pattern_value(t, row) for t, row in enumerate(normalized))
    return SimpleNamespace(patterns=normalized, objective=float(objective),
                           elapsed_seconds=time.perf_counter() - started)


def independent_check(context: Any, result: Any) -> dict[str, Any]:
    usage = np.zeros(context.resource_count, dtype=np.float64)
    objective, selected = 0.0, 0
    for target, pattern in enumerate(result.incumbent_patterns):
        pattern = tuple(int(value) for value in pattern)
        if len(pattern) > int(context.strike_limit[target]):
            raise AssertionError("target strike limit violated")
        if pattern:
            quads = context.target_slice(target).start + np.asarray(pattern, dtype=np.int64)
            if len(set(context.quad_attack[quads].tolist())) != len(pattern):
                raise AssertionError("duplicate attack identity")
        indices, values = context.local_pattern_resources(target, pattern)
        usage[indices] += values
        objective += float(context.pattern_value(target, pattern))
        selected += len(pattern)
    if np.any(usage > context.resource_capacity + 1e-7):
        raise AssertionError("resource capacity violated")
    if not math.isclose(objective, float(result.opt_value), rel_tol=1e-7, abs_tol=1e-7):
        raise AssertionError("objective mismatch")
    return {"selected_count": selected, "recomputed_objective": objective}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key.lstrip("\ufeff"): value for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def single_run(args: argparse.Namespace) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(args.torch_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.torch_threads))
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    run_started = time.perf_counter()
    raw_path = args.raw_mat.resolve()
    context = load_pattern_context(raw_path, enforce_prediction_window=False)
    use_mrbch = args.variant != "no_mrbch"
    use_usage_count_bound = args.variant != "no_count_bound"
    warm = fast_mrbch(context) if use_mrbch else None
    preprocess_seconds = time.perf_counter() - run_started
    # Reserve time for result validation and atomic serialization.  The parent
    # process independently terminates this worker at the stated hard limit.
    solver_budget = max(1.0, args.time_limit - preprocess_seconds - 5.0)
    # Persist a feasible incumbent before the exact search starts.  The final
    # result atomically replaces this checkpoint.  If the parent watchdog
    # terminates the worker, the controller can still return a valid solution
    # instead of a NaN placeholder.
    checkpoint_patterns = warm.patterns if warm is not None else [
        tuple() for _ in range(context.target_num)
    ]
    checkpoint_objective = float(warm.objective) if warm is not None else 0.0
    atomic_json(
        args.output_json,
        {
            "global_index": args.global_index,
            "repeat": args.repeat,
            "seed": args.seed,
            "algorithm": "Branch-and-Price-CPU",
            "ablation_variant": args.variant,
            "mrbch_initialization": use_mrbch,
            "usage_count_bound": use_usage_count_bound,
            "fitness": checkpoint_objective,
            "upper_bound": math.inf,
            "gap_pct": math.inf,
            "proven_optimal": False,
            "complete": False,
            "message": "initial_incumbent_checkpoint",
            "preprocess_seconds": preprocess_seconds,
            "solver_budget_seconds": solver_budget,
            "solver_seconds": 0.0,
            "pricing_seconds": 0.0,
            "master_seconds": 0.0,
            "end_to_end_seconds": preprocess_seconds,
            "nodes_processed": 0,
            "branch_count": 0,
            "cg_iterations": 0,
            "pattern_evaluations": 0,
            "selected_count": sum(len(pattern) for pattern in checkpoint_patterns),
            "warm_start_objective": (
                float(warm.objective) if warm is not None else math.nan
            ),
            "timed_out": False,
            "time_limit_seconds": float(args.time_limit),
            "node_workers": int(args.node_workers),
            "torch_threads": int(args.torch_threads),
            "raw_mat": str(raw_path),
            "status": "running",
            "error": "",
        },
    )
    config = SolverConfig(
        max_nodes=100_000,
        max_cg_iterations=1_000,
        time_limit=solver_budget,
        batch_columns=4,
        root_mip_seconds=min(5.0, max(0.5, solver_budget / 6.0)),
        periodic_mip_nodes=25,
        periodic_mip_seconds=min(3.0, max(0.5, solver_budget / 10.0)),
        master_solver="gurobi",
        max_materialized_patterns_per_target=2_000_000,
        gpu_chunk_patterns=65_536,
        paper_pricing_mode="weapon" if use_usage_count_bound else "none",
        paper_pricing_max_nodes=512,
        node_workers=args.node_workers,
        use_global_column_pool=True,
        use_problem_specific_cuts=False,
        use_conflict_clique_cuts=False,
        verbose=False,
    )
    solver = BranchPriceSolver(
        context,
        config,
        device="cpu",
        preprocess_seconds=preprocess_seconds,
        initial_patterns=warm.patterns if warm is not None else None,
    )
    result = solver.solve()
    result.end_to_end_seconds = time.perf_counter() - run_started
    check = independent_check(context, result)
    objective = float(result.opt_value)
    upper = float(result.upper_bound)
    gap_pct = (
        100.0 * max(0.0, upper - objective) / max(abs(objective), 1e-12)
        if math.isfinite(upper)
        else math.inf
    )
    output = {
        "global_index": args.global_index,
        "repeat": args.repeat,
        "seed": args.seed,
        "algorithm": "Branch-and-Price-CPU",
        "ablation_variant": args.variant,
        "mrbch_initialization": use_mrbch,
        "usage_count_bound": use_usage_count_bound,
        "fitness": objective,
        "upper_bound": upper,
        "gap_pct": gap_pct,
        "proven_optimal": bool(result.proven_optimal),
        "complete": bool(result.complete),
        "message": str(result.message),
        "preprocess_seconds": preprocess_seconds,
        "solver_budget_seconds": solver_budget,
        "solver_seconds": float(result.total_seconds),
        "pricing_seconds": float(result.pricing_seconds),
        "master_seconds": float(result.master_seconds),
        "end_to_end_seconds": float(result.end_to_end_seconds),
        "nodes_processed": int(result.nodes_processed),
        "branch_count": int(result.branch_count),
        "cg_iterations": int(result.total_cg_iterations),
        "pattern_evaluations": int(result.total_pattern_evaluations),
        "selected_count": int(check["selected_count"]),
        "warm_start_objective": (
            float(warm.objective) if warm is not None else math.nan
        ),
        "timed_out": bool(
            (not result.proven_optimal)
            and result.end_to_end_seconds >= args.time_limit - 6.0
        ),
        "time_limit_seconds": float(args.time_limit),
        "node_workers": int(args.node_workers),
        "torch_threads": int(args.torch_threads),
        "raw_mat": str(raw_path),
        "status": "complete",
        "error": "",
    }
    atomic_json(args.output_json, output)
    print(
        f"EXACT_SINGLE_DONE variant={args.variant} case={args.global_index:02d} "
        f"repeat={args.repeat:02d} "
        f"fit={objective:.10g} upper={upper:.10g} proven={int(result.proven_optimal)} "
        f"sec={result.end_to_end_seconds:.3f}",
        flush=True,
    )


def load_rows(jsonl: Path) -> tuple[list[dict[str, Any]], set[tuple[int, int]]]:
    rows: list[dict[str, Any]] = []
    done: set[tuple[int, int]] = set()
    if jsonl.is_file():
        with jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows.append(row)
                if row.get("status") in ("complete", "timeout"):
                    done.add((int(row["global_index"]), int(row["repeat"])))
    return rows, done


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=True) + "\n")
        handle.flush()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def controller(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = args.output_dir / "runs"
    logs_dir = args.output_dir / "logs"
    runs_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    jsonl = args.output_dir / "branch_price_once.jsonl"
    csv_path = args.output_dir / "branch_price_once.csv"
    rows, done = load_rows(jsonl)
    manifest = read_manifest(args.manifest)
    if len(manifest) != 60:
        raise RuntimeError(f"expected 60 cases, found {len(manifest)}")
    protocol = {
        "algorithm": "CPU target-pattern branch-and-price",
        "ablation_variant": args.variant,
        "repeats": args.repeats,
        "hard_time_limit_seconds": args.time_limit,
        "outer_watchdog_seconds": args.time_limit,
        "node_workers": args.node_workers,
        "torch_threads_per_case": args.torch_threads,
        "case_process_concurrency": 1,
        "warm_start": "none" if args.variant == "no_mrbch" else "MRBCH",
        "usage_count_bound": args.variant != "no_count_bound",
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"BP_START variant={args.variant} cases=60 repeats={args.repeats} "
        f"hard_limit={args.time_limit:.1f}s "
        f"node_workers={args.node_workers} torch_threads={args.torch_threads} completed={len(done)}",
        flush=True,
    )
    for meta in manifest:
        global_index = int(meta["global_index"])
        for repeat in range(1, args.repeats + 1):
            if (global_index, repeat) in done:
                continue
            seed = args.seed_base + global_index * 1009 + repeat
            result_file = runs_dir / f"case_{global_index:03d}_repeat_{repeat:02d}.json"
            log_file = logs_dir / f"case_{global_index:03d}_repeat_{repeat:02d}.log"
            raw_path = Path(meta["raw_mat"])
            if not raw_path.is_absolute():
                raw_path = args.manifest.resolve().parent / raw_path
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--single-run",
                "--raw-mat",
                str(raw_path),
                "--global-index",
                str(global_index),
                "--repeat",
                str(repeat),
                "--seed",
                str(seed),
                "--time-limit",
                str(args.time_limit),
                "--node-workers",
                str(args.node_workers),
                "--torch-threads",
                str(args.torch_threads),
                "--variant",
                args.variant,
                "--output-json",
                str(result_file),
            ]
            started = time.perf_counter()
            status = "complete"
            error = ""
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=args.time_limit,
                    check=False,
                )
                log_file.write_text(
                    completed.stdout + "\n--- STDERR ---\n" + completed.stderr,
                    encoding="utf-8",
                )
                if completed.returncode != 0 or not result_file.is_file():
                    status = "error"
                    error = f"worker exit={completed.returncode}"
            except subprocess.TimeoutExpired as exc:
                log_file.write_text(
                    (exc.stdout or "")
                    + "\n--- STDERR ---\n"
                    + (exc.stderr or "")
                    + "\nOUTER WATCHDOG TIMEOUT\n",
                    encoding="utf-8",
                )
                status = "timeout"
                error = "outer 600-s watchdog terminated the worker"
            wall = time.perf_counter() - started
            if result_file.is_file():
                row = json.loads(result_file.read_text(encoding="utf-8"))
                row["status"] = "timeout" if row.get("timed_out") else status
                row["worker_wall_seconds"] = wall
            else:
                row = {
                    "global_index": global_index,
                    "repeat": repeat,
                    "seed": seed,
                    "algorithm": "Branch-and-Price-CPU",
                    "ablation_variant": args.variant,
                    "mrbch_initialization": args.variant != "no_mrbch",
                    "usage_count_bound": args.variant != "no_count_bound",
                    "fitness": math.nan,
                    "upper_bound": math.nan,
                    "gap_pct": math.nan,
                    "proven_optimal": False,
                    "complete": False,
                    "message": error,
                    "end_to_end_seconds": min(wall, args.time_limit),
                    "worker_wall_seconds": wall,
                    "timed_out": status == "timeout",
                    "time_limit_seconds": args.time_limit,
                    "node_workers": args.node_workers,
                    "torch_threads": args.torch_threads,
                    "raw_mat": meta["raw_mat"],
                    "status": status,
                    "error": error,
                }
            for key in (
                "benchmark_id",
                "group",
                "scenario_id",
                "scenario_name",
                "scale_name",
                "interceptor_count",
                "sensor_count",
                "target_count",
                "quad_count",
            ):
                row[key] = meta[key]
            rows.append(row)
            append_jsonl(jsonl, row)
            if row["status"] in ("complete", "timeout"):
                done.add((global_index, repeat))
            print(
                f"BP_RUN case={global_index:02d}/60 repeat={repeat:02d}/{args.repeats:02d} "
                f"fit={row.get('fitness', math.nan):.8g} proven={int(bool(row.get('proven_optimal')))} "
                f"wall={wall:.2f}s status={row['status']}",
                flush=True,
            )
        write_csv(csv_path, rows)
        print(f"BP_CASE_DONE case={global_index:02d}/60 rows={len(rows)}", flush=True)
    write_csv(csv_path, rows)
    print(f"BP_COMPLETE rows={len(rows)} csv={csv_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=600.0)
    parser.add_argument("--node-workers", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=6)
    parser.add_argument("--seed-base", type=int, default=2026121000)
    parser.add_argument(
        "--variant",
        choices=("full", "no_mrbch", "no_count_bound"),
        default="full",
    )
    parser.add_argument("--single-run", action="store_true")
    parser.add_argument("--raw-mat", type=Path)
    parser.add_argument("--global-index", type=int)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.single_run:
        required = (
            args.raw_mat,
            args.global_index,
            args.repeat,
            args.seed,
            args.output_json,
        )
        if any(value is None for value in required):
            raise ValueError("single-run arguments are incomplete")
        single_run(args)
    else:
        if args.manifest is None or args.output_dir is None:
            raise ValueError("--manifest and --output-dir are required")
        controller(args)


if __name__ == "__main__":
    main()
