from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read_csv(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ":" in value:
        raise AssertionError(f"Machine-specific path found: {value}")
    return path


def main() -> None:
    benchmark = read_csv("data/benchmark60/manifest.csv")
    training = read_csv("data/training200/manifest.csv")
    benchmark_solutions = read_csv(
        "solutions/benchmark60_known_solutions_and_bounds.csv"
    )
    training_solutions = read_csv(
        "solutions/training200_known_solutions_and_bounds.csv"
    )
    combined = read_csv("solutions/known_solutions_and_bounds_260.csv")

    assert len(benchmark) == 60
    assert len(training) == 200
    assert len(benchmark_solutions) == 60
    assert len(training_solutions) == 200
    assert len(combined) == 260
    assert [int(row["global_index"]) for row in benchmark] == list(range(1, 61))
    assert [int(row["training_index"]) for row in training] == list(range(1, 201))

    benchmark_root = ROOT / "data" / "benchmark60"
    for row in benchmark:
        relative = require_relative(row["raw_mat"])
        path = benchmark_root / relative
        assert path.is_file(), path
        assert sha256(path) == row["sha256"], path

    training_root = ROOT / "data" / "training200"
    solution_by_id = {row["case_id"]: row for row in training_solutions}
    jsonl_path = ROOT / "solutions" / "training200_selected_quads.jsonl"
    json_rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(json_rows) == 200
    json_by_id = {row["case_id"]: row for row in json_rows}

    for row in training:
        relative_from_root = require_relative(row["instance_path"])
        path = ROOT / relative_from_root
        assert path.is_file(), path
        assert path.is_relative_to(training_root)
        assert sha256(path) == row["sha256"], path
        with np.load(path, allow_pickle=True) as archive:
            case = archive["case"].item()
        case_id = str(case["case_id"])
        selected = np.flatnonzero(np.asarray(case["y"]) > 0.5).astype(int).tolist()
        assert selected == json_by_id[case_id]["selected_quad_indices_zero_based"]
        assert abs(float(case["alns_fit"]) - float(solution_by_id[case_id]["known_solution_objective"])) < 1e-9
        assert abs(float(case["teacher_upper_bound"]) - float(solution_by_id[case_id]["relaxation_upper_bound"])) < 1e-9

    for row in combined:
        path = ROOT / require_relative(row["instance_path"])
        assert path.is_file(), path
        assert row["proven_optimal"] in {"0", "1"}

    python_files = [
        ROOT / "code" / "branch_and_price" / "run_branch_price_60.py",
        ROOT / "code" / "imitation_learning" / "train_imitation.py",
        ROOT
        / "code"
        / "imitation_learning"
        / "state_graph_research"
        / "tensorized_temporal_graph.py",
    ]
    for path in python_files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

    code_root = ROOT / "code"
    for path in code_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".py", ".m", ".txt", ".md"}:
            continue
        assert path.name.isascii(), path
        source = path.read_text(encoding="utf-8")
        assert source.isascii(), f"Non-ASCII text remains in {path}"

    forbidden_result_files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and "solutions" not in path.parts
        and any(token in path.name.lower() for token in ("kcea", "drl", "gurobi"))
    ]
    assert not forbidden_result_files, forbidden_result_files

    benchmark_certified = sum(int(row["proven_optimal"]) for row in benchmark_solutions)
    training_certified = sum(int(row["proven_optimal"]) for row in training_solutions)
    print(
        "VALIDATION_OK "
        f"benchmark=60 training=200 combined=260 "
        f"benchmark_certified={benchmark_certified} "
        f"training_certified={training_certified}"
    )


if __name__ == "__main__":
    main()
