"""Dual-aware target features and a lightweight LightGBM pricing ranker."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from instance import PatternContext
from pricing import TargetBranch


FEATURE_NAMES = (
    "log_quad_count",
    "quad_count_share",
    "strike_limit",
    "target_value_share",
    "probability_mean",
    "probability_max",
    "probability_std",
    "duration_mean_share",
    "weapon_coverage",
    "radar_coverage",
    "dual_target_per_value",
    "singleton_proxy_max_per_value",
    "singleton_proxy_mean_per_value",
    "singleton_positive_share",
    "quad_cost_mean_per_value",
    "quad_cost_min_per_value",
    "log_existing_count",
    "existing_share",
    "forced_count",
    "forbidden_share",
)


def build_target_features(
    context: PatternContext,
    dual_target: np.ndarray,
    branches: list[TargetBranch],
    existing: list[set[tuple[int, ...]]],
    quad_cost: np.ndarray,
) -> np.ndarray:
    """Build scale-aware static and current-dual features for every target."""

    target_count = context.target_num
    total_quads = max(1, context.quad_count)
    max_value = max(1e-12, float(np.max(np.abs(context.target_value))))
    horizon = max(
        1e-12,
        float(np.max(context.quad_end) - np.min(context.quad_begin))
        if context.quad_count
        else 1.0,
    )
    features = np.zeros((target_count, len(FEATURE_NAMES)), dtype=np.float64)
    for target in range(target_count):
        target_slice = context.target_slice(target)
        start, stop = target_slice.start, target_slice.stop
        count = stop - start
        probability = context.quad_probability[target_slice]
        cost = quad_cost[target_slice]
        value = float(context.target_value[target])
        value_scale = max(1e-12, abs(value))
        if count:
            singleton_proxy = value * probability - cost - float(dual_target[target])
            duration = context.quad_end[target_slice] - context.quad_begin[target_slice]
            weapon_coverage = (
                np.unique(context.quad_weapon[target_slice]).size
                / max(1, context.weapon_num)
            )
            radar_coverage = (
                np.unique(context.quad_radar[target_slice]).size
                / max(1, context.radar_num)
            )
            probability_mean = float(probability.mean())
            probability_max = float(probability.max())
            probability_std = float(probability.std())
            duration_mean_share = float(duration.mean()) / horizon
            proxy_max = float(singleton_proxy.max()) / value_scale
            proxy_mean = float(singleton_proxy.mean()) / value_scale
            positive_share = float(np.mean(singleton_proxy > 0.0))
            cost_mean = float(cost.mean()) / value_scale
            cost_min = float(cost.min()) / value_scale
        else:
            weapon_coverage = radar_coverage = 0.0
            probability_mean = probability_max = probability_std = 0.0
            duration_mean_share = proxy_max = proxy_mean = positive_share = 0.0
            cost_mean = cost_min = 0.0
        existing_count = len(existing[target])
        branch = branches[target]
        features[target] = (
            math.log1p(count),
            count / total_quads,
            float(context.strike_limit[target]),
            value / max_value,
            probability_mean,
            probability_max,
            probability_std,
            duration_mean_share,
            weapon_coverage,
            radar_coverage,
            float(dual_target[target]) / value_scale,
            proxy_max,
            proxy_mean,
            positive_share,
            cost_mean,
            cost_min,
            math.log1p(existing_count),
            existing_count / max(1, count),
            float(len(branch.forced)),
            len(branch.forbidden) / max(1, count),
        )
    return features


@dataclass(slots=True)
class PricingRanker:
    booster: object

    @classmethod
    def load(cls, path: str | Path) -> "PricingRanker":
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=str(Path(path).resolve())))

    def predict(self, features: np.ndarray) -> np.ndarray:
        scores = np.asarray(self.booster.predict(features), dtype=np.float64)
        if scores.shape != (features.shape[0],):
            raise ValueError("pricing ranker returned an invalid score vector")
        return scores


class PricingTrainingLogger:
    """Append exact pricing queries as JSON lines for offline ranker training."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.query_index = 0

    def append(
        self,
        features: np.ndarray,
        residual_upper_bounds: np.ndarray,
        *,
        node_depth: int,
    ) -> None:
        residual = np.asarray(residual_upper_bounds, dtype=np.float64)
        if np.any(np.isnan(residual)) or np.any(np.isposinf(residual)):
            return
        finite = residual[np.isfinite(residual)]
        floor = (
            float(finite.min() - max(1.0, abs(float(finite.min()))))
            if finite.size
            else -1.0
        )
        residual = np.where(np.isneginf(residual), floor, residual)
        payload = {
            "query": self.query_index,
            "node_depth": int(node_depth),
            "feature_names": FEATURE_NAMES,
            "features": features.tolist(),
            "residual_rc": residual.tolist(),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.query_index += 1
