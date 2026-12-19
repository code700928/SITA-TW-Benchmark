"""Dual-aware heterogeneous attention policy for partial pricing.

The model is deliberately independent of torch-geometric.  Each feasible
quad is incident to exactly one target, weapon, and radar, so the required
bipartite attention can be implemented with native PyTorch scatter kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from instance import PatternContext
from pricing import TargetBranch


TARGET_DIM = 10
QUAD_DIM = 15
WEAPON_DIM = 5
RADAR_DIM = 6


def _group_mean(values: np.ndarray, index: np.ndarray, size: int) -> np.ndarray:
    output = np.zeros(size, dtype=np.float64)
    count = np.zeros(size, dtype=np.float64)
    np.add.at(output, index, values)
    np.add.at(count, index, 1.0)
    return output / np.maximum(count, 1.0)


def _group_max(values: np.ndarray, index: np.ndarray, size: int) -> np.ndarray:
    output = np.full(size, -np.inf, dtype=np.float64)
    np.maximum.at(output, index, values)
    output[~np.isfinite(output)] = 0.0
    return output


def build_graph_record(
    context: PatternContext,
    dual_resource: np.ndarray,
    dual_target: np.ndarray,
    branches: list[TargetBranch],
    existing: list[set[tuple[int, ...]]],
    quad_cost: np.ndarray,
) -> dict[str, Any]:
    """Construct scale-aware static, dual, branch, and RMP-state features."""

    target_count = context.target_num
    quad_count = context.quad_count
    max_value = max(1e-12, float(np.max(np.abs(context.target_value))))
    max_strike = max(1.0, float(np.max(context.strike_limit)))
    horizon_start = float(np.min(context.quad_begin)) if quad_count else 0.0
    horizon = max(
        1e-12,
        float(np.max(context.quad_end) - horizon_start) if quad_count else 1.0,
    )
    target_quad_count = np.diff(context.target_offsets).astype(np.float64)
    target_existing = np.asarray([len(item) for item in existing], dtype=np.float64)
    forced = np.asarray([len(item.forced) for item in branches], dtype=np.float64)
    forbidden = np.asarray([len(item.forbidden) for item in branches], dtype=np.float64)
    target_features = np.column_stack(
        (
            context.target_value / max_value,
            context.strike_limit / max_strike,
            np.log1p(target_quad_count),
            target_quad_count / max(1, quad_count),
            context.target_channel_demand
            / max(1.0, float(np.max(context.target_channel_demand))),
            dual_target / np.maximum(np.abs(context.target_value), 1e-12),
            np.log1p(target_existing),
            target_existing / np.maximum(target_quad_count, 1.0),
            forced / np.maximum(context.strike_limit, 1.0),
            forbidden / np.maximum(target_quad_count, 1.0),
        )
    )

    quad_target = context.quad_target.astype(np.int64, copy=False)
    quad_weapon = context.quad_weapon.astype(np.int64, copy=False)
    quad_radar = context.quad_radar.astype(np.int64, copy=False)
    value = context.target_value[quad_target]
    value_scale = np.maximum(np.abs(value), 1e-12)
    quad_existing_frequency = np.zeros(quad_count, dtype=np.float64)
    quad_forced = np.zeros(quad_count, dtype=np.float64)
    quad_forbidden = np.zeros(quad_count, dtype=np.float64)
    for target in range(target_count):
        start = int(context.target_offsets[target])
        if existing[target]:
            for pattern in existing[target]:
                for local in pattern:
                    quad_existing_frequency[start + int(local)] += 1.0
            quad_existing_frequency[start : int(context.target_offsets[target + 1])] /= max(
                1, len(existing[target])
            )
        for local in branches[target].forced:
            quad_forced[start + int(local)] = 1.0
        for local in branches[target].forbidden:
            quad_forbidden[start + int(local)] = 1.0
    ammo = context.resource_capacity[: context.weapon_num]
    max_ammo = max(1.0, float(np.max(ammo)))
    radar_capacity = np.ones(context.radar_num, dtype=np.float64)
    radar_dual_mean = np.zeros(context.radar_num, dtype=np.float64)
    radar_dual_max = np.zeros(context.radar_num, dtype=np.float64)
    for radar in range(context.radar_num):
        start = int(context.radar_segment_offsets[radar])
        stop = int(context.radar_segment_offsets[radar + 1])
        if stop > start:
            rows = context.radar_offset + np.arange(start, stop)
            radar_capacity[radar] = float(np.max(context.resource_capacity[rows]))
            values = dual_resource[rows]
            radar_dual_mean[radar] = float(np.mean(values)) / max_value
            radar_dual_max[radar] = float(np.max(values)) / max_value
    max_radar_capacity = max(1.0, float(np.max(radar_capacity)))
    duration = context.quad_end - context.quad_begin
    singleton_proxy = value * context.quad_probability - quad_cost - dual_target[quad_target]
    quad_features = np.column_stack(
        (
            context.quad_probability,
            value / max_value,
            duration / horizon,
            (context.quad_begin - horizon_start) / horizon,
            (context.quad_end - horizon_start) / horizon,
            context.quad_launch / max(1, context.time_num - 1),
            quad_cost / value_scale,
            singleton_proxy / value_scale,
            dual_target[quad_target] / value_scale,
            quad_existing_frequency,
            quad_forced,
            quad_forbidden,
            ammo[quad_weapon] / max_ammo,
            radar_capacity[quad_radar] / max_radar_capacity,
            context.target_channel_demand[quad_target]
            / max(1.0, float(np.max(context.target_channel_demand))),
        )
    )

    weapon_q_share = np.bincount(quad_weapon, minlength=context.weapon_num) / max(
        1, quad_count
    )
    weapon_probability = _group_mean(
        context.quad_probability, quad_weapon, context.weapon_num
    )
    weapon_features = np.column_stack(
        (
            ammo / max_ammo,
            dual_resource[: context.weapon_num] / max_value,
            weapon_q_share,
            weapon_probability,
            context.weapon_launch_gap / max(1, context.time_num),
        )
    )
    radar_q_share = np.bincount(quad_radar, minlength=context.radar_num) / max(
        1, quad_count
    )
    radar_features = np.column_stack(
        (
            radar_capacity / max_radar_capacity,
            radar_dual_mean,
            radar_dual_max,
            radar_q_share,
            _group_mean(context.quad_probability, quad_radar, context.radar_num),
            _group_mean(duration / horizon, quad_radar, context.radar_num),
        )
    )
    return {
        "target_features": target_features.astype(np.float32).tolist(),
        "quad_features": quad_features.astype(np.float32).tolist(),
        "weapon_features": weapon_features.astype(np.float32).tolist(),
        "radar_features": radar_features.astype(np.float32).tolist(),
        "quad_target": quad_target.tolist(),
        "quad_weapon": quad_weapon.tolist(),
        "quad_radar": quad_radar.tolist(),
        "target_offsets": context.target_offsets.astype(np.int64).tolist(),
    }


def record_to_tensors(record: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "target": torch.as_tensor(record["target_features"], dtype=torch.float32, device=device),
        "quad": torch.as_tensor(record["quad_features"], dtype=torch.float32, device=device),
        "weapon": torch.as_tensor(record["weapon_features"], dtype=torch.float32, device=device),
        "radar": torch.as_tensor(record["radar_features"], dtype=torch.float32, device=device),
        "quad_target": torch.as_tensor(record["quad_target"], dtype=torch.long, device=device),
        "quad_weapon": torch.as_tensor(record["quad_weapon"], dtype=torch.long, device=device),
        "quad_radar": torch.as_tensor(record["quad_radar"], dtype=torch.long, device=device),
    }


def _segment_attention(
    source: torch.Tensor,
    destination: torch.Tensor,
    index: torch.Tensor,
    size: int,
    key_source: nn.Linear,
    key_destination: nn.Linear,
    value_source: nn.Linear,
) -> torch.Tensor:
    score = (key_source(source) * key_destination(destination)[index]).sum(dim=1)
    score = score / math.sqrt(source.shape[1])
    maximum = torch.full((size,), -torch.inf, device=source.device, dtype=source.dtype)
    maximum.scatter_reduce_(0, index, score, reduce="amax", include_self=True)
    weight = torch.exp(score - maximum[index])
    denominator = torch.zeros(size, device=source.device, dtype=source.dtype)
    denominator.index_add_(0, index, weight)
    weight = weight / denominator[index].clamp_min(1e-12)
    output = torch.zeros((size, source.shape[1]), device=source.device, dtype=source.dtype)
    output.index_add_(0, index, value_source(source) * weight[:, None])
    return output


class HeteroAttentionLayer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_key = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.n_key = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.q_value = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.node_update = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)) for _ in range(3)]
        )
        self.node_to_q = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.q_relation = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(3)])
        self.q_update = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )

    def forward(
        self,
        q: torch.Tensor,
        nodes: list[torch.Tensor],
        indices: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        updated_nodes: list[torch.Tensor] = []
        for relation, (node, index) in enumerate(zip(nodes, indices)):
            aggregate = _segment_attention(
                q, node, index, node.shape[0], self.q_key[relation],
                self.n_key[relation], self.q_value[relation]
            )
            updated_nodes.append(node + self.node_update[relation](torch.cat((node, aggregate), dim=1)))
        messages = torch.stack(
            [self.node_to_q[r](updated_nodes[r])[indices[r]] for r in range(3)], dim=1
        )
        relation_scores = torch.stack(
            [
                (self.q_relation[r](q) * messages[:, r]).sum(dim=1)
                / math.sqrt(q.shape[1])
                for r in range(3)
            ],
            dim=1,
        )
        aggregate_q = (torch.softmax(relation_scores, dim=1)[:, :, None] * messages).sum(dim=1)
        q = q + self.q_update(torch.cat((q, aggregate_q), dim=1))
        return q, updated_nodes


class DualAwareHGNN(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.layers_count = int(layers)
        self.target_encoder = nn.Sequential(nn.Linear(TARGET_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.quad_encoder = nn.Sequential(nn.Linear(QUAD_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.weapon_encoder = nn.Sequential(nn.Linear(WEAPON_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.radar_encoder = nn.Sequential(nn.Linear(RADAR_DIM, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([HeteroAttentionLayer(hidden) for _ in range(layers)])
        self.target_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.quad_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.initial_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def encode(self, graph: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        target = self.target_encoder(graph["target"])
        quad = self.quad_encoder(graph["quad"])
        weapon = self.weapon_encoder(graph["weapon"])
        radar = self.radar_encoder(graph["radar"])
        indices = [graph["quad_target"], graph["quad_weapon"], graph["quad_radar"]]
        nodes = [target, weapon, radar]
        for layer in self.layers:
            quad, nodes = layer(quad, nodes, indices)
        return quad, nodes[0], nodes

    def forward(self, graph: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quad, target, _ = self.encode(graph)
        return (
            self.target_head(target).squeeze(1),
            self.quad_head(quad).squeeze(1),
            self.initial_head(quad).squeeze(1),
        )


def generate_initial_patterns(
    context: PatternContext,
    quad_scores: np.ndarray,
    *,
    per_target: int = 2,
) -> list[list[tuple[int, ...]]]:
    """Turn initial-column scores into a few locally feasible patterns.

    This is only a seed generator.  The restricted master still contains
    empty/singleton safeguards and every column is checked by the exact
    solver before insertion.
    """

    patterns: list[list[tuple[int, ...]]] = []
    for target in range(context.target_num):
        start = int(context.target_offsets[target])
        stop = int(context.target_offsets[target + 1])
        local_count = stop - start
        if local_count == 0:
            patterns.append([tuple()])
            continue
        order = np.argsort(-quad_scores[start:stop], kind="stable")
        cap = min(int(context.strike_limit[target]), local_count)
        candidates: list[tuple[int, ...]] = []
        for offset in range(max(1, int(per_target))):
            selected: list[int] = []
            used_attack: set[int] = set()
            for local_raw in order[offset:]:
                local = int(local_raw)
                attack = int(context.quad_attack[start + local])
                if attack in used_attack:
                    continue
                proposed = tuple(sorted(selected + [local]))
                if not context.pattern_locally_feasible(target, proposed):
                    continue
                selected.append(local)
                used_attack.add(attack)
                if len(selected) >= cap:
                    break
            pattern = tuple(sorted(selected))
            if pattern not in candidates:
                candidates.append(pattern)
        if not candidates:
            candidates = [tuple()]
        patterns.append(candidates)
    return patterns


class DualHGNNTrainingLogger:
    """Store graph states and exact positive patterns for offline training."""

    def __init__(self, path: str | Path, *, max_queries: int = 0) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.query_index = 0
        self.max_queries = max(0, int(max_queries))

    def append(
        self,
        graph: dict[str, Any],
        target_patterns: list[list[tuple[int, ...]]],
        target_reduced_costs: list[list[float]],
        *,
        node_depth: int,
    ) -> None:
        if self.max_queries and self.query_index >= self.max_queries:
            return
        rows: list[list[dict[str, Any]]] = []
        for patterns, costs in zip(target_patterns, target_reduced_costs):
            rows.append(
                [
                    {"pattern": [int(value) for value in pattern], "rc": float(rc)}
                    for pattern, rc in zip(patterns, costs)
                    if float(rc) > 1e-8
                ]
            )
        payload = {
            "query": self.query_index,
            "node_depth": int(node_depth),
            "graph": graph,
            "target_patterns": rows,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            import json

            handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.query_index += 1


@dataclass(slots=True)
class DualHGNNPolicy:
    model: DualAwareHGNN
    device: torch.device

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> "DualHGNNPolicy":
        target_device = torch.device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=False)
        model = DualAwareHGNN(
            hidden=int(payload.get("hidden", 64)), layers=int(payload.get("layers", 2))
        ).to(target_device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return cls(model=model, device=target_device)

    @torch.inference_mode()
    def predict(self, record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tensors = record_to_tensors(record, self.device)
        target, quad, initial = self.model(tensors)
        return (
            target.detach().cpu().numpy(),
            quad.detach().cpu().numpy(),
            initial.detach().cpu().numpy(),
        )
