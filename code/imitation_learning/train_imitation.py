"""Train and evaluate the tensorized temporal HGNN on the 400-case MOP5 set.

The imitation target is order-equivalent: after sampling any feasible subset of
the teacher solution, every still-feasible teacher quad is a correct next action.
The final 80 cases are used only once after validation-based model selection.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from train_set_ranker import _initial_state, _state_value, _try_add, load_dataset_npz

from state_graph_research.tensorized_temporal_graph import (
    TensorizedTemporalHGNN,
    TensorizedTemporalState,
    TensorizedTemporalTopology,
    tensorized_beam_decode,
    tensorized_greedy_decode,
)


EPS = 1e-8
NORMALIZED_RESOURCE_FEATURE_VARIANT = "normalized_resource_no_interval"
NORMALIZED_RESOURCE_FEATURE_VARIANTS = (NORMALIZED_RESOURCE_FEATURE_VARIANT,)


def log(message: str) -> None:
    print(message, flush=True)


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def stratified_holdout(
    cases: list[MutableCase], count: int, seed: int
) -> tuple[list[int], list[int]]:
    if count <= 0:
        return list(range(len(cases))), []
    rng = np.random.default_rng(seed)
    groups: dict[int, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        groups[int(case.get("scenario_id", 0))].append(index)
    validation: list[int] = []
    remaining = int(count)
    for position, scenario in enumerate(sorted(groups)):
        group = np.asarray(groups[scenario], dtype=np.int64)
        rng.shuffle(group)
        groups_left = len(groups) - position
        take = min(len(group), max(0, int(round(remaining / max(groups_left, 1)))))
        validation.extend(int(value) for value in group[:take])
        remaining -= take
    if remaining > 0:
        available = np.asarray(
            [index for index in range(len(cases)) if index not in set(validation)],
            dtype=np.int64,
        )
        rng.shuffle(available)
        validation.extend(int(value) for value in available[:remaining])
    validation = sorted(validation[:count])
    validation_set = set(validation)
    training = [index for index in range(len(cases)) if index not in validation_set]
    return training, validation


MutableCase = dict[str, Any]


class CaseFileSequence(Sequence[MutableCase]):
    """Read one compressed case at a time to bound host-memory use."""

    def __init__(self, directory: Path) -> None:
        self.paths = sorted(Path(directory).glob("case_*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"no case_*.npz files found in {directory}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> MutableCase:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self.paths)
        if index < 0 or index >= len(self.paths):
            raise IndexError(index)
        with np.load(self.paths[index], allow_pickle=True) as data:
            return data["case"].item()


class CaseSubset(Sequence[MutableCase]):
    def __init__(self, cases: Sequence[MutableCase], indices: Sequence[int]) -> None:
        self.cases = cases
        self.indices = [int(index) for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> MutableCase:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self.indices)
        if index < 0 or index >= len(self.indices):
            raise IndexError(index)
        return self.cases[self.indices[index]]


def clear_case_runtime_caches(case: MutableCase) -> None:
    for key in (
        "_launch_gap_cache",
        "_weapon_transfer_interval_cache",
        "_continuous_channel_cache",
    ):
        case.pop(key, None)


def teacher_indices(case: Mapping[str, Any]) -> np.ndarray:
    return np.flatnonzero(
        np.asarray(case.get("y", ()), dtype=np.float32).reshape(-1) > 0.5
    ).astype(np.int64)


def case_matches_filter(case: Mapping[str, Any], mode: str) -> bool:
    """Apply the requested difficulty filter without weakening label feasibility."""
    normalized = str(mode).lower()
    if normalized == "all":
        return True
    if normalized == "uncertified":
        return not bool(case.get("teacher_proven_optimal", False))
    if normalized == "hard30_feasible":
        return (
            bool(case.get("hard_at_threshold", False))
            and math.isfinite(float(case.get("alns_fit", math.nan)))
            and bool(teacher_indices(case).size)
        )
    if normalized == "scarce_hard30_feasible":
        return (
            int(case.get("scenario_id", 0)) in (2, 4)
            and bool(case.get("hard_at_threshold", False))
            and math.isfinite(float(case.get("alns_fit", math.nan)))
            and bool(teacher_indices(case).size)
        )
    if normalized == "scarce_feasible":
        return (
            int(case.get("scenario_id", 0)) in (2, 4)
            and math.isfinite(float(case.get("alns_fit", math.nan)))
            and bool(teacher_indices(case).size)
        )
    raise ValueError(f"unknown case filter: {mode}")


def sample_prefix(
    teacher: np.ndarray,
    rng: np.random.Generator,
    max_fraction: float,
) -> np.ndarray:
    if teacher.size <= 1:
        return np.zeros(0, dtype=np.int64)
    maximum = min(
        int(teacher.size) - 1,
        int(math.floor(float(max_fraction) * float(teacher.size))),
    )
    if maximum <= 0:
        return np.zeros(0, dtype=np.int64)
    count = int(rng.integers(0, maximum + 1))
    if count <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.asarray(rng.choice(teacher, size=count, replace=False), dtype=np.int64)


def multi_positive_loss(
    logits: torch.Tensor,
    feasible: torch.Tensor,
    positive: torch.Tensor,
) -> torch.Tensor | None:
    valid_rows = positive.any(dim=1) & feasible.any(dim=1)
    if not bool(valid_rows.any().item()):
        return None
    logits = logits.float()
    all_mass = torch.logsumexp(logits.masked_fill(~feasible, -torch.inf), dim=1)
    positive_mass = torch.logsumexp(
        logits.masked_fill(~positive, -torch.inf), dim=1
    )
    return (all_mass[valid_rows] - positive_mass[valid_rows]).mean()


def train_epoch(
    model: TensorizedTemporalHGNN,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cases: Sequence[MutableCase],
    train_indices: list[int],
    device: torch.device,
    rng: np.random.Generator,
    *,
    epoch: int,
    states_per_case: int,
    max_prefix: float,
    max_grad_norm: float,
    amp: bool,
) -> dict[str, float]:
    model.train()
    order = np.asarray(train_indices, dtype=np.int64)
    rng.shuffle(order)
    losses: list[float] = []
    positive_counts: list[int] = []
    feasible_counts: list[int] = []
    skipped = 0
    started = time.perf_counter()
    for position, case_index_np in enumerate(order, 1):
        case_index = int(case_index_np)
        case = cases[case_index]
        teacher = teacher_indices(case)
        if teacher.size == 0:
            skipped += 1
            continue
        topology = TensorizedTemporalTopology(case, "cpu")
        clear_case_runtime_caches(case)
        topology = topology.to(device)
        teacher_mask = torch.zeros(
            (1, topology.quad_count), dtype=torch.bool, device=device
        )
        teacher_mask[0, torch.as_tensor(teacher, device=device)] = True
        optimizer.zero_grad(set_to_none=True)
        local_losses = 0
        for state_number in range(max(1, int(states_per_case))):
            prefix = sample_prefix(
                teacher,
                rng,
                max_prefix,
            )
            state = TensorizedTemporalState.from_selected(
                topology, prefix, validate=False
            )
            feasible = state.feasible_mask()
            positive = teacher_mask & feasible & (~state.selected)
            if not bool(positive.any().item()):
                del state, feasible, positive
                continue
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(amp and device.type == "cuda"),
            ):
                logits = model(state, feasible_mask=feasible)
            loss = multi_positive_loss(logits, feasible, positive)
            if loss is None or not bool(torch.isfinite(loss).item()):
                del state, feasible, positive, logits, loss
                continue
            scaler.scale(loss / max(1, int(states_per_case))).backward()
            losses.append(float(loss.detach().cpu()))
            positive_counts.append(int(positive.sum().item()))
            feasible_counts.append(int(feasible.sum().item()))
            local_losses += 1
            del state, feasible, positive, logits, loss
        if local_losses:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            skipped += 1
        del teacher_mask
        topology.to("cpu")
        del topology
        if position == 1 or position % 20 == 0 or position == len(order):
            recent = float(np.mean(losses[-40:])) if losses else math.nan
            log(
                f"TRAIN epoch={epoch} case={position:03d}/{len(order):03d} "
                f"loss40={recent:.5f} Q={len(case['tuple'])} "
                f"elapsed={time.perf_counter()-started:.1f}s"
            )
    return {
        "epoch": int(epoch),
        "mean_loss": float(np.mean(losses)) if losses else math.nan,
        "median_loss": float(np.median(losses)) if losses else math.nan,
        "mean_positive_actions": float(np.mean(positive_counts)) if positive_counts else 0.0,
        "mean_feasible_actions": float(np.mean(feasible_counts)) if feasible_counts else 0.0,
        "states": len(losses),
        "skipped_cases": skipped,
        "seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def decode_case(
    case: MutableCase,
    topology: TensorizedTemporalTopology,
    model: TensorizedTemporalHGNN,
    device: torch.device,
    amp: bool,
    decoder: str = "greedy",
    beam_width: int = 8,
) -> tuple[float, list[int], float, dict[str, Any]]:
    topology.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    if decoder == "greedy":
        state = tensorized_greedy_decode(
            model,
            topology,
            batch_size=1,
            use_amp=amp,
        )
        search_stats: dict[str, Any] = {
            "steps": int(state.selected.sum().item()),
            "expanded_candidates": int(state.selected.sum().item()),
            "max_active_beams": 1,
            "beam_width": 1,
            "score": "greedy_logit",
            "tensor_parallel": True,
        }
    elif decoder == "beam":
        state, search_stats = tensorized_beam_decode(
            model,
            topology,
            beam_width=beam_width,
            use_amp=amp,
        )
    else:
        raise ValueError(f"unknown decoder: {decoder}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    selected = torch.nonzero(state.selected[0], as_tuple=False).reshape(-1).detach().cpu().tolist()
    value = float(state.objective()[0].detach().cpu())
    topology.to("cpu")
    return value, [int(item) for item in selected], seconds, search_stats


def validate_selected(case: Mapping[str, Any], selected: Iterable[int]) -> float:
    state = _initial_state(case)
    for index in sorted(int(item) for item in selected):
        next_state = _try_add(case, state, index)
        if next_state is None:
            raise RuntimeError(
                f"HGNN returned an infeasible set for {case.get('case_id')}: {index}"
            )
        state = next_state
    return float(_state_value(case, state))


def evaluate_cases(
    cases: Sequence[MutableCase],
    indices: Iterable[int],
    model: TensorizedTemporalHGNN,
    device: torch.device,
    amp: bool,
    decoder: str = "greedy",
    beam_width: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    indices = list(indices)
    for position, index in enumerate(indices, 1):
        case = cases[index]
        topology = TensorizedTemporalTopology(case, "cpu")
        clear_case_runtime_caches(case)
        value, selected, decode_seconds, search_stats = decode_case(
            case,
            topology,
            model,
            device,
            amp,
            decoder=decoder,
            beam_width=beam_width,
        )
        checked = validate_selected(case, selected)
        clear_case_runtime_caches(case)
        if not math.isclose(value, checked, rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("tensor and independent objectives do not match")
        teacher = float(case["alns_fit"])
        mrbch = float(case["mmr_fit"])
        rows.append(
            {
                "case_index": index,
                "case_id": str(case.get("case_id", index)),
                "scenario_id": int(case.get("scenario_id", 0)),
                "scenario_name": str(case.get("scenario_name", "unknown")),
                "quad_count": len(case["tuple"]),
                "hgnn_objective": value,
                "mrbch_objective": mrbch,
                "reference_objective": teacher,
                "teacher_proven_optimal": bool(case.get("teacher_proven_optimal", False)),
                "hgnn_vs_mrbch_pct": 100.0 * (value - mrbch) / max(abs(mrbch), EPS),
                "hgnn_gap_to_reference_pct": 100.0 * (teacher - value) / max(abs(teacher), EPS),
                "selected_count": len(selected),
                "decode_seconds": decode_seconds,
                "decoder": decoder,
                "beam_width": int(search_stats["beam_width"]),
                "beam_steps": int(search_stats["steps"]),
                "beam_expanded_candidates": int(
                    search_stats["expanded_candidates"]
                ),
                "beam_max_active_beams": int(search_stats["max_active_beams"]),
            }
        )
        log(
            f"VALID[{decoder}{search_stats['beam_width']}] "
            f"{position:02d}/{len(indices):02d} id={rows[-1]['case_id']} "
            f"HGNN={value:.6f} MRBCH={mrbch:.6f} REF={teacher:.6f} "
            f"gap={rows[-1]['hgnn_gap_to_reference_pct']:.3f}% t={decode_seconds:.3f}s"
        )
        del topology, case
    summary = summarize(rows)
    summary["seconds"] = time.perf_counter() - started
    return rows, summary


def compare(value: float, baseline: float) -> str:
    tolerance = 1e-7 * max(1.0, abs(value), abs(baseline))
    if value > baseline + tolerance:
        return "win"
    if value < baseline - tolerance:
        return "loss"
    return "tie"


def summarize(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        return {"cases": 0}
    gaps = [float(row["hgnn_gap_to_reference_pct"]) for row in rows]
    maximum_gap_index = int(np.argmax(gaps))
    decode_times = [
        float(row.get("decode_seconds", row.get("hgnn_decode_seconds", math.nan)))
        for row in rows
    ]
    return {
        "cases": len(rows),
        "certified_cases": int(sum(bool(row["teacher_proven_optimal"]) for row in rows)),
        "mean_hgnn_objective": float(np.mean([row["hgnn_objective"] for row in rows])),
        "mean_mrbch_objective": float(np.mean([row["mrbch_objective"] for row in rows])),
        "mean_reference_objective": float(np.mean([row["reference_objective"] for row in rows])),
        "mean_hgnn_vs_mrbch_pct": float(np.mean([row["hgnn_vs_mrbch_pct"] for row in rows])),
        "median_hgnn_vs_mrbch_pct": float(np.median([row["hgnn_vs_mrbch_pct"] for row in rows])),
        "mean_gap_to_reference_pct": float(np.mean(gaps)),
        "median_gap_to_reference_pct": float(np.median(gaps)),
        "max_gap_to_reference_pct": float(gaps[maximum_gap_index]),
        "max_gap_case_id": str(rows[maximum_gap_index].get("case_id", maximum_gap_index)),
        "mean_mrbch_gap_to_reference_pct": float(
            np.mean(
                [
                    100.0
                    * (row["reference_objective"] - row["mrbch_objective"])
                    / max(abs(row["reference_objective"]), EPS)
                    for row in rows
                ]
            )
        ),
        "wins_vs_mrbch": int(sum(compare(row["hgnn_objective"], row["mrbch_objective"]) == "win" for row in rows)),
        "ties_vs_mrbch": int(sum(compare(row["hgnn_objective"], row["mrbch_objective"]) == "tie" for row in rows)),
        "losses_vs_mrbch": int(sum(compare(row["hgnn_objective"], row["mrbch_objective"]) == "loss" for row in rows)),
        "surpasses_reference": int(sum(row["hgnn_objective"] > row["reference_objective"] + 1e-7 for row in rows)),
        "mean_decode_seconds": float(np.nanmean(decode_times)),
    }


def save_checkpoint(
    path: Path,
    model: TensorizedTemporalHGNN,
    epoch: int,
    validation: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": int(epoch),
            "validation": dict(validation),
            "hidden_dim": int(args.hidden),
            "layers": int(args.layers),
            "dropout": float(args.dropout),
            "aggregation_mode": str(args.aggregation_mode),
            "include_time_nodes": bool(args.time_nodes),
            "include_resource_nodes": bool(args.resource_nodes),
            "enable_message_passing": bool(args.message_passing),
            "feature_variant": str(args.feature_variant),
            "message_passing_contract": (
                "independent_candidate_mlp_v1"
                if not args.message_passing
                else "resource_node_v1"
            ),
            "validation_decoder": str(args.decoder),
            "beam_width": int(args.beam_width),
            "selection_metric": str(args.selection_metric),
            "feature_contract": (
                (
                    "normalized_time_resource_target_no_interval_v4"
                    if not args.resource_nodes
                    else "normalized_resource_target_no_interval_v3"
                )
                if args.feature_variant in NORMALIZED_RESOURCE_FEATURE_VARIANTS
                else (
                    "minimal_temporal_resource_v1"
                    if args.time_nodes
                    else "minimal_resource_no_time_nodes_v1"
                )
            ),
            "loss": "multi_positive_log_mass",
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> TensorizedTemporalHGNN:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TensorizedTemporalHGNN(
        hidden_dim=int(checkpoint["hidden_dim"]),
        layers=int(checkpoint["layers"]),
        dropout=float(checkpoint.get("dropout", 0.0)),
        aggregation_mode=str(checkpoint.get("aggregation_mode", "mean")),
        include_time_nodes=bool(checkpoint.get("include_time_nodes", True)),
        include_resource_nodes=bool(checkpoint.get("include_resource_nodes", True)),
        enable_message_passing=bool(checkpoint.get("enable_message_passing", True)),
        feature_variant=str(checkpoint.get("feature_variant", "baseline_temporal")),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def full_test(
    cases: Sequence[MutableCase],
    model: TensorizedTemporalHGNN,
    device: torch.device,
    amp: bool,
    rerun_mrbch: bool,
    outdir: Path,
    decoder: str = "greedy",
    beam_width: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jsonl = outdir / "test_results.jsonl"
    jsonl.write_text("", encoding="utf-8")
    for position, case in enumerate(cases, 1):
        build_started = time.perf_counter()
        topology = TensorizedTemporalTopology(case, device)
        clear_case_runtime_caches(case)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        topology_seconds = time.perf_counter() - build_started
        value, selected, decode_seconds, search_stats = decode_case(
            case,
            topology,
            model,
            device,
            amp,
            decoder=decoder,
            beam_width=beam_width,
        )
        checked = validate_selected(case, selected)
        clear_case_runtime_caches(case)
        if not math.isclose(value, checked, rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("tensor and independent objectives do not match")
        stored_mrbch = float(case["mmr_fit"])
        mrbch_seconds = math.nan
        if rerun_mrbch:
            raise RuntimeError(
                "This public training package uses the stored MRBCH objective. "
                "Run code/mrbch/run_mrbch_60.m separately when a fresh MRBCH run is needed."
            )
        reference = float(case["alns_fit"])
        row = {
            "case_id": str(case.get("case_id", position)),
            "scenario_id": int(case.get("scenario_id", 0)),
            "scenario_name": str(case.get("scenario_name", "unknown")),
            "scale_name": str(case.get("scale_name", "unknown")),
            "quad_count": int(len(case["tuple"])),
            "hgnn_objective": value,
            "mrbch_objective": stored_mrbch,
            "reference_objective": reference,
            "teacher_proven_optimal": bool(case.get("teacher_proven_optimal", False)),
            "teacher_gap_pct": float(case.get("teacher_gap_pct", math.inf)),
            "hgnn_vs_mrbch_pct": 100.0 * (value - stored_mrbch) / max(abs(stored_mrbch), EPS),
            "hgnn_gap_to_reference_pct": 100.0 * (reference - value) / max(abs(reference), EPS),
            "comparison_vs_mrbch": compare(value, stored_mrbch),
            "selected_count": len(selected),
            "hgnn_topology_seconds": topology_seconds,
            "hgnn_decode_seconds": decode_seconds,
            "hgnn_end_to_end_seconds": topology_seconds + decode_seconds,
            "decoder": decoder,
            "beam_width": int(search_stats["beam_width"]),
            "beam_steps": int(search_stats["steps"]),
            "beam_expanded_candidates": int(
                search_stats["expanded_candidates"]
            ),
            "beam_max_active_beams": int(search_stats["max_active_beams"]),
            "mrbch_seconds": mrbch_seconds,
            "exact_solver_seconds": float(case.get("teacher_seconds", math.nan)),
            "selected_indices": selected,
        }
        rows.append(row)
        with jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")
        log(
            f"TEST[{decoder}{search_stats['beam_width']}] "
            f"{position:02d}/{len(cases):02d} id={row['case_id']} Q={row['quad_count']} "
            f"HGNN={value:.6f} MRBCH={stored_mrbch:.6f} REF={reference:.6f} "
            f"delta={row['hgnn_vs_mrbch_pct']:+.3f}% gap={row['hgnn_gap_to_reference_pct']:.3f}% "
            f"HGNN_t={row['hgnn_end_to_end_seconds']:.3f}s"
        )
        del topology, case

    return rows, summarize_full_test(rows)


def summarize_full_test(rows: list[dict[str, Any]]) -> dict[str, Any]:
    certified = [row for row in rows if row["teacher_proven_optimal"]]
    uncertified = [row for row in rows if not row["teacher_proven_optimal"]]
    groups: dict[str, dict[str, Any]] = {"all": summarize(rows)}
    if certified:
        groups["certified_optimal"] = summarize(certified)
    if uncertified:
        groups["uncertified_limited_incumbent"] = summarize(uncertified)
    for scenario in sorted({row["scenario_name"] for row in rows}):
        groups[scenario] = summarize(
            row for row in rows if row["scenario_name"] == scenario
        )
    scarce = [row for row in rows if str(row["scenario_name"]).endswith("scarce")]
    sufficient = [
        row for row in rows if str(row["scenario_name"]).endswith("sufficient")
    ]
    if scarce:
        groups["hard30_scarce"] = summarize(scarce)
    if sufficient:
        groups["resource_sufficient"] = summarize(sufficient)
    for scale in sorted({row["scale_name"] for row in rows}):
        groups[f"scale::{scale}"] = summarize(
            row for row in rows if row["scale_name"] == scale
        )
    groups["all"]["mean_hgnn_end_to_end_seconds"] = float(
        np.mean([row["hgnn_end_to_end_seconds"] for row in rows])
    )
    groups["all"]["mean_exact_solver_seconds"] = float(
        np.mean([row["exact_solver_seconds"] for row in rows])
    )
    finite_mrbch = [row["mrbch_seconds"] for row in rows if math.isfinite(row["mrbch_seconds"])]
    groups["all"]["mean_mrbch_seconds"] = (
        float(np.mean(finite_mrbch)) if finite_mrbch else math.nan
    )
    if finite_mrbch:
        groups["all"]["hgnn_decode_speedup_vs_mrbch"] = (
            groups["all"]["mean_mrbch_seconds"]
            / groups["all"]["mean_decode_seconds"]
        )
        groups["all"]["hgnn_end_to_end_speedup_vs_mrbch"] = (
            groups["all"]["mean_mrbch_seconds"]
            / groups["all"]["mean_hgnn_end_to_end_seconds"]
        )
    groups["all"]["hgnn_end_to_end_speedup_vs_exact"] = (
        groups["all"]["mean_exact_solver_seconds"]
        / groups["all"]["mean_hgnn_end_to_end_seconds"]
    )
    return {"groups": groups}


def write_report(
    path: Path,
    summary: Mapping[str, Any],
    history: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    groups = summary["groups"]
    lines = [
        "# Tensorized temporal HGNN training report",
        "",
        "## Protocol",
        "",
        (
            f"- Training pool: {getattr(args, 'training_pool_cases', 'unknown')} cases; "
            f"evaluation set: {getattr(args, 'untouched_test_cases', groups['all']['cases'])} cases; "
            f"training filter: {getattr(args, 'effective_train_case_filter', args.train_case_filter)}."
        ),
        (
            f"- Requested epochs: {args.epochs}; completed epochs: {len(history)}; "
            f"sampled prefix states per case and epoch: {args.states_per_case}."
        ),
        "- Loss: multi-positive log mass over all feasible teacher actions.",
        "- Decoder: exact feasibility masking followed by greedy or beam selection.",
        "",
        "## Evaluation",
        "",
        "| Group | Cases | Win/tie/loss vs MRBCH | Delta vs MRBCH (%) | HGNN reference gap (%) | MRBCH reference gap (%) | HGNN decode time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, item in groups.items():
        lines.append(
            f"| {key} | {item['cases']} | "
            f"{item['wins_vs_mrbch']}/{item['ties_vs_mrbch']}/{item['losses_vs_mrbch']} | "
            f"{item['mean_hgnn_vs_mrbch_pct']:.4f} | "
            f"{item['mean_gap_to_reference_pct']:.4f} | "
            f"{item['mean_mrbch_gap_to_reference_pct']:.4f} | "
            f"{item['mean_decode_seconds']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Training history",
            "",
            "| Epoch | Training loss | Validation delta vs MRBCH (%) | Validation reference gap (%) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for item in history:
        lines.append(
            f"| {item['epoch']} | {item['mean_loss']:.6f} | "
            f"{item['validation']['mean_hgnn_vs_mrbch_pct']:.4f} | "
            f"{item['validation']['mean_gap_to_reference_pct']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/training_dataset.npz"),
    )
    parser.add_argument("--case-root", type=Path, default=None)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(
            "final_training/mop5_tensorized_temporal_multipositive_20261208"
        ),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--reference-time-limit-seconds", type=float, default=300.0)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--validation-cases", type=int, default=16)
    parser.add_argument("--states-per-case", type=int, default=3)
    parser.add_argument(
        "--decoder", choices=("greedy", "beam"), default="greedy"
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=8,
        help="Beam width K; every active beam proposes K actions.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("mean_gap", "max_gap"),
        default="mean_gap",
        help="Validation statistic used for checkpoint selection and early stopping.",
    )
    parser.add_argument("--max-prefix", type=float, default=0.80)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--aggregation-mode",
        choices=("mean", "utility_pressure_attention"),
        default="mean",
    )
    parser.add_argument(
        "--time-nodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include interceptor-time and sensor-time node types. Use "
            "--no-time-nodes for the four-node ablation."
        ),
    )
    parser.add_argument(
        "--resource-nodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include standalone interceptor and sensor nodes. Use "
            "--no-resource-nodes to connect quads directly to time nodes."
        ),
    )
    parser.add_argument(
        "--message-passing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable learned neighbor aggregation. Use --no-message-passing for "
            "the parameter-matched independent-candidate MLP ablation."
        ),
    )
    parser.add_argument(
        "--feature-variant",
        choices=(
            "baseline_temporal",
            NORMALIZED_RESOURCE_FEATURE_VARIANT,
        ),
        default=NORMALIZED_RESOURCE_FEATURE_VARIANT,
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--rerun-mrbch", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--hard-only", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--train-case-filter",
        choices=(
            "all",
            "uncertified",
            "hard30_feasible",
            "scarce_hard30_feasible",
            "scarce_feasible",
        ),
        default="all",
    )
    parser.add_argument(
        "--test-case-filter",
        choices=("all", "uncertified", "hard30_feasible", "scarce_hard30_feasible", "scarce_feasible"),
        default="all",
    )
    parser.add_argument(
        "--train-min-mrbch-gap-pct",
        type=float,
        default=None,
        help=(
            "Keep only training/validation cases whose MRBCH gap to the "
            "time-limited teacher incumbent meets this percentage."
        ),
    )
    parser.add_argument(
        "--finalize-existing", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--resume-training",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume the exact optimizer and RNG state from training_state.pt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.finalize_existing:
        result_path = args.outdir / "test_results.jsonl"
        rows = [
            json.loads(line)
            for line in result_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        config_path = args.outdir / "config.json"
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "epochs", "states_per_case", "hard_only", "train_case_filter",
            "test_case_filter", "early_stopping_patience",
            "early_stopping_min_delta", "training_pool_cases",
            "untouched_test_cases", "effective_train_case_filter",
            "effective_test_case_filter", "resource_nodes", "decoder",
            "beam_width", "selection_metric",
        ):
            if key in saved_config:
                setattr(args, key, saved_config[key])
        expected_rows = int(saved_config.get("evaluated_test_cases", 80))
        if len(rows) != expected_rows:
            raise RuntimeError(
                f"expected {expected_rows} persisted test rows, found {len(rows)}"
            )
        history = json.loads(
            (args.outdir / "training_history.json").read_text(encoding="utf-8")
        )
        summary = summarize_full_test(rows)
        summary["best_checkpoint"] = str(args.outdir / "best_model.pt")
        summary["best_validation_gap_pct"] = min(
            float(item["validation"]["mean_gap_to_reference_pct"])
            for item in history
        )
        summary["history"] = history
        write_rows(args.outdir / "test_results.csv", rows)
        (args.outdir / "summary.json").write_text(
            json.dumps(jsonable(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_report(
            args.outdir / "training_report.md",
            summary,
            history,
            args,
        )
        log(
            "FINALIZED "
            + json.dumps(jsonable(summary["groups"]["all"]), ensure_ascii=False)
        )
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    if args.case_root is None:
        train_cases, test_cases = load_dataset_npz(args.data)
    elif (args.case_root / "train" / "cases").is_dir():
        train_cases = CaseFileSequence(args.case_root / "train" / "cases")
        test_directory = args.case_root / "test" / "cases"
        test_cases = CaseFileSequence(test_directory) if test_directory.is_dir() else []
    else:
        train_cases = CaseFileSequence(args.case_root)
        test_cases = []
    train_filter = "uncertified" if args.hard_only else args.train_case_filter
    test_filter = "uncertified" if args.hard_only else args.test_case_filter
    eligible_train_indices: list[int] = []
    eligible_train_cases: list[MutableCase] = []
    certified_labels: dict[int, bool] = {}
    for index in range(len(train_cases)):
        case = train_cases[index]
        matches_difficulty = case_matches_filter(case, train_filter)
        matches_gap = True
        if args.train_min_mrbch_gap_pct is not None:
            gap = float(case.get("mrbch_gap_to_teacher_pct", math.nan))
            matches_gap = (
                math.isfinite(gap) and gap >= float(args.train_min_mrbch_gap_pct)
            )
        if matches_difficulty and matches_gap:
            eligible_train_indices.append(index)
            eligible_train_cases.append(
                {"scenario_id": int(case.get("scenario_id", 0))}
            )
            certified_labels[index] = bool(case.get("teacher_proven_optimal", False))
        del case
    local_train, local_validation = stratified_holdout(
        eligible_train_cases, args.validation_cases, args.seed
    )
    train_indices = [eligible_train_indices[index] for index in local_train]
    validation_indices = [eligible_train_indices[index] for index in local_validation]
    evaluation_indices: list[int] = []
    for index in range(len(test_cases)):
        case = test_cases[index]
        if case_matches_filter(case, test_filter):
            evaluation_indices.append(index)
        del case
    evaluation_cases = CaseSubset(test_cases, evaluation_indices)
    config = vars(args).copy()
    config.update(
        {
            "training_pool_cases": len(train_cases),
            "eligible_training_cases": len(eligible_train_indices),
            "gradient_training_cases": len(train_indices),
            "validation_cases_actual": len(validation_indices),
            "untouched_test_cases": len(test_cases),
            "evaluated_test_cases": len(evaluation_cases),
            "certified_training_labels": int(sum(certified_labels[index] for index in train_indices)),
            "uncertified_training_labels": int(sum(not certified_labels[index] for index in train_indices)),
            "uncertified_label_weight": 1.0,
            "feature_contract": (
                (
                    "normalized_time_resource_target_no_interval_v4"
                    if not args.resource_nodes
                    else "normalized_resource_target_no_interval_v3"
                )
                if args.feature_variant in NORMALIZED_RESOURCE_FEATURE_VARIANTS
                else (
                    "minimal_temporal_resource_v1"
                    if args.time_nodes
                    else "minimal_resource_no_time_nodes_v1"
                )
            ),
            "ablation": (
                "independent_candidate_mlp_no_message_passing"
                if not args.message_passing
                else (
                    (
                        "remove_interceptor_and_sensor_nodes_move_ammo_to_time_nodes"
                        if not args.resource_nodes
                        else (
                            "redesigned_normalized_features_without_interval_endpoints"
                            if args.time_nodes
                            else "normalized_features_remove_both_time_node_types"
                        )
                    )
                    if args.feature_variant in NORMALIZED_RESOURCE_FEATURE_VARIANTS
                    else ("none" if args.time_nodes else "remove_both_time_node_types")
                )
            ),
            "loss": "multi_positive_log_mass",
            "optimizer": "Adam",
            "prefix_sampling": "uniform_random_unordered_teacher_prefix_per_state_v1",
            "message_passing_contract": (
                "independent_candidate_mlp_v1"
                if not args.message_passing
                else "resource_node_v1"
            ),
            "decoder_contract": (
                f"gpu_tensor_beam_k{int(args.beam_width)}"
                if args.decoder == "beam"
                else "gpu_tensor_greedy"
            ),
            "effective_train_case_filter": train_filter,
            "effective_test_case_filter": test_filter,
        }
    )
    (args.outdir / "config.json").write_text(
        json.dumps(jsonable(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(
        f"START train={len(train_indices)} validation={len(validation_indices)} "
        f"test={len(evaluation_cases)} train_filter={train_filter} "
        f"train_min_mrbch_gap_pct={args.train_min_mrbch_gap_pct} "
        f"test_filter={test_filter} time_nodes={args.time_nodes} "
        f"resource_nodes={args.resource_nodes} "
        f"message_passing={args.message_passing} "
        f"feature_variant={args.feature_variant} "
        f"decoder={args.decoder} "
        f"beam_width={args.beam_width} selection_metric={args.selection_metric} "
        f"device={device}"
    )

    log("TOPOLOGY_ON_DEMAND one case at a time; case files are streamed from disk")
    model = TensorizedTemporalHGNN(
        hidden_dim=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        aggregation_mode=args.aggregation_mode,
        include_time_nodes=args.time_nodes,
        include_resource_nodes=args.resource_nodes,
        enable_message_passing=args.message_passing,
        feature_variant=args.feature_variant,
    ).to(device)
    config["trainable_parameter_count"] = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    config["total_parameter_count"] = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    (args.outdir / "config.json").write_text(
        json.dumps(jsonable(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(
        f"MODEL_PARAMETERS trainable={config['trainable_parameter_count']} "
        f"total={config['total_parameter_count']}"
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(args.amp and device.type == "cuda")
    )
    rng = np.random.default_rng(args.seed)
    history: list[dict[str, Any]] = []
    best_gap = math.inf
    best_path = args.outdir / "best_model.pt"
    epochs_without_improvement = 0
    start_epoch = 1
    state_path = args.outdir / "training_state.pt"
    if args.resume_training and state_path.is_file():
        checkpoint = torch.load(state_path, map_location=device, weights_only=False)
        resume_contract = {
            "optimizer": "Adam",
            "prefix_sampling": "uniform_random_unordered_teacher_prefix_per_state_v1",
            "states_per_case": int(args.states_per_case),
        }
        for key, value in resume_contract.items():
            if checkpoint.get(key) != value:
                raise RuntimeError(
                    f"resume checkpoint mismatch for {key}; restart with "
                    "--no-resume-training to use the current training procedure"
                )
        expected = {
            "time_nodes": bool(args.time_nodes),
            "resource_nodes": bool(args.resource_nodes),
            "message_passing": bool(args.message_passing),
            "feature_variant": str(args.feature_variant),
            "hidden": int(args.hidden),
            "layers": int(args.layers),
        }
        for key, value in expected.items():
            if checkpoint.get(key, value) != value:
                raise RuntimeError(f"resume checkpoint mismatch for {key}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        history = list(checkpoint.get("history", []))
        best_gap = float(checkpoint.get("best_gap", math.inf))
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        start_epoch = int(checkpoint["epoch"]) + 1
        if "python_random_state" in checkpoint:
            random.setstate(checkpoint["python_random_state"])
        if "numpy_random_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_random_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if "generator_state" in checkpoint:
            rng.bit_generator.state = checkpoint["generator_state"]
        log(
            f"RESUME_TRAINING epoch={start_epoch} history={len(history)} "
            f"best_gap={best_gap:.6f}%"
        )
        if (
            int(args.early_stopping_patience) > 0
            and epochs_without_improvement >= int(args.early_stopping_patience)
        ):
            start_epoch = args.epochs + 1
    for epoch in range(start_epoch, args.epochs + 1):
        training = train_epoch(
            model,
            optimizer,
            scaler,
            train_cases,
            train_indices,
            device,
            rng,
            epoch=epoch,
            states_per_case=args.states_per_case,
            max_prefix=args.max_prefix,
            max_grad_norm=args.max_grad_norm,
            amp=args.amp,
        )
        _validation_rows, validation = evaluate_cases(
            train_cases,
            validation_indices,
            model.eval(),
            device,
            args.amp,
            decoder=args.decoder,
            beam_width=args.beam_width,
        )
        record = dict(training)
        record["validation"] = validation
        history.append(record)
        save_checkpoint(
            args.outdir / f"epoch_{epoch:02d}.pt", model, epoch, validation, args
        )
        selection_key = (
            "max_gap_to_reference_pct"
            if args.selection_metric == "max_gap"
            else "mean_gap_to_reference_pct"
        )
        current_gap = float(validation[selection_key])
        if current_gap < best_gap - float(args.early_stopping_min_delta):
            best_gap = current_gap
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, epoch, validation, args)
        else:
            epochs_without_improvement += 1
        (args.outdir / "training_history.json").write_text(
            json.dumps(jsonable(history), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        training_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": int(epoch),
            "history": history,
            "best_gap": float(best_gap),
            "epochs_without_improvement": int(epochs_without_improvement),
            "time_nodes": bool(args.time_nodes),
            "resource_nodes": bool(args.resource_nodes),
            "message_passing": bool(args.message_passing),
            "feature_variant": str(args.feature_variant),
            "hidden": int(args.hidden),
            "layers": int(args.layers),
            "optimizer": "Adam",
            "prefix_sampling": "uniform_random_unordered_teacher_prefix_per_state_v1",
            "states_per_case": int(args.states_per_case),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            ),
            "generator_state": rng.bit_generator.state,
        }
        temporary_state = state_path.with_suffix(state_path.suffix + ".tmp")
        torch.save(training_state, temporary_state)
        temporary_state.replace(state_path)
        log(
            f"EPOCH_DONE epoch={epoch} loss={training['mean_loss']:.6f} "
            f"val_delta={validation['mean_hgnn_vs_mrbch_pct']:+.4f}% "
            f"val_mean_gap={validation['mean_gap_to_reference_pct']:.4f}% "
            f"val_max_gap={validation['max_gap_to_reference_pct']:.4f}% "
            f"selection={args.selection_metric} best_gap={best_gap:.4f}% "
            f"early_stop={epochs_without_improvement}/{args.early_stopping_patience}"
        )
        if (
            int(args.early_stopping_patience) > 0
            and epochs_without_improvement >= int(args.early_stopping_patience)
        ):
            log(
                f"EARLY_STOP epoch={epoch} patience={args.early_stopping_patience} "
                f"best_gap={best_gap:.6f}%"
            )
            break

    model = load_model(best_path, device)
    if len(evaluation_cases) == 0:
        summary = {
            "mode": "training_and_validation_only",
            "best_checkpoint": str(best_path),
            "selection_metric": str(args.selection_metric),
            "best_validation_selection_value_pct": best_gap,
            "history": history,
        }
        (args.outdir / "summary.json").write_text(
            json.dumps(jsonable(summary), ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        log("COMPLETE_TRAINING_AND_VALIDATION")
        return
    rows, summary = full_test(
        evaluation_cases,
        model,
        device,
        args.amp,
        args.rerun_mrbch,
        args.outdir,
        decoder=args.decoder,
        beam_width=args.beam_width,
    )
    write_rows(args.outdir / "test_results.csv", rows)
    summary["best_checkpoint"] = str(best_path)
    summary["selection_metric"] = str(args.selection_metric)
    summary["best_validation_selection_value_pct"] = best_gap
    summary["history"] = history
    (args.outdir / "summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        args.outdir / "training_report.md",
        summary,
        history,
        args,
    )
    log("COMPLETE " + json.dumps(jsonable(summary["groups"]["all"]), ensure_ascii=False))


if __name__ == "__main__":
    main()

