"""HGNN ranking of exact-safe aggregate branching candidates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from dual_hgnn import DualAwareHGNN, record_to_tensors
from instance import PatternContext

if TYPE_CHECKING:
    from solver import Column


FEATURE_NAMES = (
    "usage",
    "fractionality",
    "target_fractional_count_share",
    "target_fractional_mass",
    "target_value_share",
    "strike_limit_share",
    "quad_probability",
    "quad_duration_share",
    "quad_begin_share",
    "quad_end_share",
    "weapon_ammo_share",
    "radar_capacity_share",
    "target_channel_demand_share",
    "resource_dual_cost_per_value",
    "target_dual_per_value",
    "singleton_reduced_cost_per_value",
    "support_column_count_share",
    "support_column_mass",
    "support_value_mean_per_value",
    "support_value_max_per_value",
)


def candidate_features(
    context: PatternContext,
    columns: list["Column"],
    x: np.ndarray,
    dual_resource: np.ndarray,
    dual_target: np.ndarray,
    candidates: list[tuple[int, int, float]],
) -> np.ndarray:
    """Build LP-state features for candidate quad branches."""

    output = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float64)
    if not candidates:
        return output
    max_value = max(1e-12, float(np.max(np.abs(context.target_value))))
    max_strike = max(1.0, float(np.max(context.strike_limit)))
    horizon_start = float(np.min(context.quad_begin)) if context.quad_count else 0.0
    horizon = max(
        1e-12,
        float(np.max(context.quad_end) - horizon_start) if context.quad_count else 1.0,
    )
    ammo = context.resource_capacity[: context.weapon_num]
    max_ammo = max(1.0, float(np.max(ammo)))
    radar_capacity = np.ones(context.radar_num, dtype=np.float64)
    for radar in range(context.radar_num):
        start = int(context.radar_segment_offsets[radar])
        stop = int(context.radar_segment_offsets[radar + 1])
        if stop > start:
            rows = context.radar_offset + np.arange(start, stop)
            radar_capacity[radar] = float(np.max(context.resource_capacity[rows]))
    max_radar = max(1.0, float(np.max(radar_capacity)))
    max_demand = max(1.0, float(np.max(context.target_channel_demand)))

    target_columns: list[list[int]] = [[] for _ in range(context.target_num)]
    for index, column in enumerate(columns):
        if x[index] > 1e-10:
            target_columns[column.target].append(index)

    for row, (target, local, usage) in enumerate(candidates):
        global_quad = int(context.target_offsets[target]) + int(local)
        value = float(context.target_value[target])
        value_scale = max(1e-12, abs(value))
        active = target_columns[target]
        local_usage = np.zeros(
            int(context.target_offsets[target + 1] - context.target_offsets[target]),
            dtype=np.float64,
        )
        support_indices: list[int] = []
        for index in active:
            column = columns[index]
            if column.pattern:
                local_usage[np.asarray(column.pattern, dtype=np.int64)] += float(x[index])
            if local in column.pattern:
                support_indices.append(index)
        fractional = (local_usage > 1e-8) & (local_usage < 1.0 - 1e-8)
        support_values = np.asarray(
            [columns[index].value for index in support_indices], dtype=np.float64
        )
        support_mass = float(sum(float(x[index]) for index in support_indices))
        resource_index, resource_value = context.local_pattern_resources(target, (local,))
        resource_cost = float(np.dot(dual_resource[resource_index], resource_value))
        probability = float(context.quad_probability[global_quad])
        singleton_rc = value * probability - resource_cost - float(dual_target[target])
        weapon = int(context.quad_weapon[global_quad])
        radar = int(context.quad_radar[global_quad])
        output[row] = (
            usage,
            4.0 * usage * (1.0 - usage),
            float(np.mean(fractional)) if fractional.size else 0.0,
            float(local_usage[fractional].sum()) if np.any(fractional) else 0.0,
            value / max_value,
            float(context.strike_limit[target]) / max_strike,
            probability,
            float(context.quad_end[global_quad] - context.quad_begin[global_quad]) / horizon,
            float(context.quad_begin[global_quad] - horizon_start) / horizon,
            float(context.quad_end[global_quad] - horizon_start) / horizon,
            float(ammo[weapon]) / max_ammo,
            float(radar_capacity[radar]) / max_radar,
            float(context.target_channel_demand[target]) / max_demand,
            resource_cost / value_scale,
            float(dual_target[target]) / value_scale,
            singleton_rc / value_scale,
            len(support_indices) / max(1, len(active)),
            support_mass,
            float(support_values.mean()) / value_scale if support_values.size else 0.0,
            float(support_values.max()) / value_scale if support_values.size else 0.0,
        )
    return output


class BranchHGNN(nn.Module):
    """Encode the full heterogeneous state before scoring branch candidates."""

    def __init__(self, hidden: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.layers_count = int(layers)
        self.backbone = DualAwareHGNN(hidden=hidden, layers=layers)
        self.branch_head = nn.Sequential(
            nn.Linear(2 * hidden + len(FEATURE_NAMES), hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        graph: dict[str, torch.Tensor],
        candidate_global: torch.Tensor,
        candidate_target: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        quad, target, _ = self.backbone.encode(graph)
        representation = torch.cat(
            (quad[candidate_global], target[candidate_target], features), dim=1
        )
        return self.branch_head(representation).squeeze(1)


@dataclass(slots=True)
class BranchRanker:
    model: BranchHGNN
    device: torch.device

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> "BranchRanker":
        target_device = torch.device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=False)
        model = BranchHGNN(
            hidden=int(payload.get("hidden", 64)), layers=int(payload.get("layers", 2))
        ).to(target_device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return cls(model=model, device=target_device)

    @torch.inference_mode()
    def predict(
        self,
        graph: dict[str, Any],
        features: np.ndarray,
        candidates: list[tuple[int, int, float]],
    ) -> np.ndarray:
        tensors = record_to_tensors(graph, self.device)
        target = torch.as_tensor(
            [item[0] for item in candidates], dtype=torch.long, device=self.device
        )
        local = torch.as_tensor(
            [item[1] for item in candidates], dtype=torch.long, device=self.device
        )
        offsets = torch.as_tensor(
            np.asarray(graph["target_offsets"], dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )
        global_quad = offsets[target] + local
        feature_tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        scores = self.model(tensors, global_quad, target, feature_tensor)
        return scores.detach().cpu().numpy().astype(np.float64, copy=False)


class BranchTrainingLogger:
    def __init__(self, path: str | Path, max_queries: int = 0) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_queries = max(0, int(max_queries))
        self.query_index = 0

    @property
    def active(self) -> bool:
        return self.max_queries <= 0 or self.query_index < self.max_queries

    def append(
        self,
        graph: dict[str, Any],
        features: np.ndarray,
        labels: np.ndarray,
        candidates: list[tuple[int, int, float]],
        *,
        node_depth: int,
        parent_bound: float,
    ) -> None:
        if not self.active or not candidates:
            return
        payload = {
            "query": self.query_index,
            "node_depth": int(node_depth),
            "parent_bound": float(parent_bound),
            "feature_names": FEATURE_NAMES,
            "graph": graph,
            "features": features.astype(np.float32).tolist(),
            "labels": np.asarray(labels, dtype=np.float64).tolist(),
            "candidates": [
                {"target": int(target), "local": int(local), "usage": float(usage)}
                for target, local, usage in candidates
            ],
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.query_index += 1
