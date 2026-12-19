"""Opt-in adaptations of count enumeration and Bertsimas--Paskov pricing.

Every bound covers the configured column domain, including columns already in
the master. Incomplete searches fall back to the existing exact GPU oracle.
These are pricing adaptations, not reproductions of either paper's full solver.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import Counter

import numpy as np


def box_bound(value: float, probability: np.ndarray, cost: np.ndarray):
    """Upper bound on max V(1-prod(1-p)^x)-c*x, 0<=x<=1.

    Sort c/(-log(1-p)); a box optimum has a prefix of ones and at most
    one fractional pivot. Evaluate a supporting-hyperplane *dual* bound,
    rather than treating an approximate primal minimum as a lower bound.
    Returns (bound, fractional pivot or -1, relaxed solution).
    Degenerate p=1 uses the weaker, always valid saturation bound.
    """
    n = len(cost)
    x = np.zeros(n)
    if not n or value <= 0:
        x[cost < 0] = 1
        return float(-np.minimum(cost, 0).sum()), -1, x
    if np.any(probability >= 1):
        return float(value - np.minimum(cost, 0).sum()), -1, x
    weight = -np.log1p(-probability)
    fixed = cost <= 0
    x[fixed] = 1
    remainder = value * math.exp(-float(weight[fixed].sum()))
    active = np.flatnonzero((~fixed) & (weight > 0))
    order = active[np.argsort(cost[active] / weight[active], kind="stable")]
    pivot = -1
    if order.size:
        w = weight[order]
        ratio = cost[order] / w
        before = np.r_[0.0, np.cumsum(w[:-1])]
        # logs avoid underflow of exp(-sum w) during the prefix scan.
        log_r = math.log(remainder) if remainder > 0 else -math.inf
        stop = np.flatnonzero(log_r - before - w <= np.log(ratio))
        k = int(stop[0]) if stop.size else len(order)
        x[order[:k]] = 1
        if k < len(order):
            fraction = float(np.clip((log_r - before[k] - math.log(ratio[k])) / w[k], 0, 1))
            x[order[k]] = fraction
            if 0 < fraction < 1:
                pivot = int(order[k])
    y = value * math.exp(-float(np.dot(weight, x)))
    # e^z >= e^z0(1+z-z0): valid for ANY y>=0, so KKT roundoff
    # changes tightness, not the direction of the mathematical bound.
    tangent = y * (1.0 + math.log(value) - math.log(y)) if y > 0 else 0.0
    lower = tangent + float(np.minimum(0.0, cost - y * weight).sum())
    return float(value - lower), pivot, x


class PaperPricer:
    def __init__(self, context, *, mode="none", dominance=False,
                 local_cuts=False, max_nodes=512, leaf_size=2048,
                 box_cardinality=False):
        self.context = context
        self.mode = mode
        self.dominance = dominance
        self.local_cuts = local_cuts
        self.max_nodes = max_nodes
        self.leaf_size = leaf_size
        self.box_cardinality = box_cardinality
        self.stats = Counter()
        # Identity alternatives are mutually exclusive. Resource dominance is
        # additionally required when local resource feasibility is enforced.
        self.identities = []
        self.dominance_edges = []
        for j in range(context.target_num):
            attack = context.quad_attack[context.target_slice(j)]
            grouped = {}
            for q, r in enumerate(attack):
                grouped.setdefault(int(r), []).append(q)
            self.identities.append([np.asarray(v, dtype=np.int64) for v in grouped.values()])
            edge_a, edge_b = [], []
            if dominance:
                probability = context.quad_probability[context.target_slice(j)]
                resources = {}
                for group in self.identities[-1]:
                    aa, bb = np.meshgrid(group, group, indexing="ij")
                    valid = (aa != bb) & (probability[aa] >= probability[bb])
                    for a, b in zip(aa[valid], bb[valid]):
                        if local_cuts:
                            for q in (int(a), int(b)):
                                if q not in resources:
                                    idx, coeff = context.local_pattern_resources(j, (q,))
                                    resources[q] = dict(zip(idx, coeff))
                            if any(v > resources[int(b)].get(i, 0.0) for i, v in resources[int(a)].items()):
                                continue
                        edge_a.append(int(a))
                        edge_b.append(int(b))
            self.dominance_edges.append((np.asarray(edge_a, dtype=np.int64), np.asarray(edge_b, dtype=np.int64)))

    def price(self, target, costs, dual_target, branch, existing, *, max_columns,
              tolerance, allowed_local=None):
        # Import lazily to keep pricing.py's public dataclasses canonical.
        from pricing import TargetPrice
        started = time.perf_counter()
        self.stats["calls"] += 1
        ctx = self.context
        sl = ctx.target_slice(target)
        p = ctx.quad_probability[sl]
        c = costs[sl]
        attack = ctx.quad_attack[sl]
        weapons = ctx.quad_weapon[sl]
        n = len(p)
        cap = min(n, int(ctx.strike_limit[target]))
        forced = tuple(sorted(branch.forced))
        if (len(forced) > cap or branch.forced & branch.forbidden
                or any(q < 0 or q >= n for q in forced)
                or len(set(attack[list(forced)])) != len(forced)):
            return TargetPrice([], [], True, 0, -math.inf)
        if self.local_cuts and not ctx.pattern_locally_feasible(target, forced):
            return TargetPrice([], [], True, 0, -math.inf)
        keep = np.ones(n, dtype=bool) if allowed_local is None else allowed_local.copy()
        keep[list(branch.forbidden)] = False
        keep[np.isin(attack, attack[list(forced)])] = False
        if self.dominance:
            a, b = self.dominance_edges[target]
            valid = keep[a] & keep[b] & (c[a] <= c[b])
            # Strict lexicographic improvement makes simultaneous removal
            # acyclic. Every removed option has a retained dominating endpoint.
            valid &= (p[a] > p[b]) | (c[a] < c[b]) | (a < b)
            removed = np.unique(b[valid])
            keep[removed] = False
            self.stats["dominated_candidates"] += len(removed)
        available = np.flatnonzero(keep)
        value = float(ctx.target_value[target])
        u0 = float(np.prod(1 - p[list(forced)]))
        c0 = float(c[list(forced)].sum())
        slots = cap - len(forced)
        # Outward margin for finite precision; this is not interval arithmetic.
        guard = 128 * np.finfo(float).eps * (n + 1) * (1 + abs(value) + abs(dual_target) + float(np.max(np.abs(c), initial=0)) * max(1, cap))
        heap = []
        evaluated = set()
        evaluations = 0
        all_upper = -math.inf
        nodes = 0
        pending = []
        serial = itertools.count()

        def threshold():
            return max(tolerance, heap[0][0] if len(heap) >= max_columns else tolerance)

        def consider(pattern, score=None, *, counted=False):
            nonlocal evaluations, all_upper
            pattern = tuple(sorted(pattern))
            if pattern in evaluated:
                return
            evaluated.add(pattern)
            if self.local_cuts and not ctx.pattern_locally_feasible(target, pattern):
                return
            if not counted:
                evaluations += 1
            if score is None:
                idx = list(pattern)
                score = value * (1 - float(np.prod(1 - p[idx]))) - float(c[idx].sum()) - dual_target
            # Includes existing columns deliberately: dominant representatives
            # can be existing even when dominated columns are unseen.
            all_upper = max(all_upper, score + guard)
            if score <= tolerance or pattern in existing:
                return
            if len(heap) < max_columns:
                heapq.heappush(heap, (score, pattern))
            elif (score, pattern) > heap[0]:
                heapq.heapreplace(heap, (score, pattern))

        def push(upper, payload):
            nonlocal all_upper
            upper += guard
            if upper <= threshold():
                all_upper = max(all_upper, upper)
                self.stats["bound_prunes"] += 1
            else:
                heapq.heappush(pending, (-upper, next(serial), payload))

        consider(forced)
        base = value * (1 - u0) - c0 - dual_target
        if self.mode in {"weapon", "enumerate"}:
            # Each root is an exact weapon-count vector. Independent largest p
            # and smallest costs give an optimistic bound for the entire root.
            by_weapon = [available[weapons[available] == w] for w in np.unique(weapons[available])]
            for size in range(1, slots + 1):
                for chosen in itertools.combinations_with_replacement(range(len(by_weapon)), size):
                    counts = Counter(chosen)
                    if any(len(by_weapon[w]) < k for w, k in counts.items()):
                        continue
                    survival = 1.0
                    cheap = 0.0
                    for w, k in counts.items():
                        ids = by_weapon[w]
                        survival *= float(np.prod(1 - np.sort(p[ids])[-k:]))
                        cheap += float(np.sort(c[ids])[:k].sum())
                    upper = base + value * u0 * (1 - survival) - cheap
                    self.stats["count_blocks"] += 1
                    domains = tuple(by_weapon[w] for w in chosen)
                    # enumerate is the same implementation without count bounds,
                    # serving as the implementation-control ablation.
                    push(upper if self.mode == "weapon" else math.inf, domains)

            while pending and nodes < self.max_nodes:
                neg, _, domains = heapq.heappop(pending)
                upper = -neg
                if upper <= threshold():
                    all_upper = max(all_upper, upper)
                    self.stats["bound_prunes"] += 1
                    continue
                nodes += 1
                size = len(domains)
                product = math.prod(len(d) for d in domains)
                if product <= self.leaf_size:
                    combos = np.stack(np.meshgrid(*domains, indexing="ij"), axis=-1).reshape(-1, size)
                    legal = np.ones(len(combos), dtype=bool)
                    for a in range(size):
                        for b in range(a + 1, size):
                            legal &= attack[combos[:, a]] != attack[combos[:, b]]
                            if weapons[domains[a][0]] == weapons[domains[b][0]]:
                                legal &= combos[:, a] < combos[:, b]
                    combos = combos[legal]
                    scores = base + value * u0 * (1 - np.prod(1 - p[combos], axis=1)) - c[combos].sum(axis=1)
                    # Count vectorized evaluations too; consider only relevant
                    # candidates, but retain the maximum of every legal leaf.
                    evaluations += len(combos)
                    if not self.local_cuts and scores.size:
                        all_upper = max(all_upper, float(scores.max()) + guard)
                    for at in np.argsort(-scores, kind="stable"):
                        if scores[at] <= threshold() and not self.local_cuts:
                            break
                        consider(forced + tuple(int(q) for q in combos[at]), float(scores[at]), counted=True)
                    continue
                axis = int(np.argmax([len(d) for d in domains]))
                mid = len(domains[axis]) // 2
                for part in (domains[axis][:mid], domains[axis][mid:]):
                    child = list(domains)
                    child[axis] = part
                    survival = math.prod(1 - float(p[d].max()) for d in child)
                    cheap = sum(float(c[d].min()) for d in child)
                    bound = base + value * u0 * (1 - survival) - cheap
                    push(bound if self.mode == "weapon" else math.inf, tuple(child))
        elif self.mode == "box":
            # True variable branching, including when the box optimum violates
            # the retained attempt/identity/local-capacity constraints.
            def add_node(selected, ids, survival, used_cost):
                nonlocal evaluations, all_upper
                remaining = cap - len(selected)
                current = value * (1 - survival) - used_cost - dual_target
                if remaining == 0 or not ids.size:
                    consider(selected, current)
                    return
                # With only one attempt left, evaluating the remaining
                # singletons is linear, and avoids branching on a deliberately
                # relaxed box which ignores the one-attempt constraint.
                if remaining == 1:
                    consider(selected, current)
                    scores = current + value * survival * p[ids] - c[ids]
                    evaluations += len(ids)
                    if not self.local_cuts:
                        all_upper = max(all_upper, float(scores.max()) + guard)
                    for at in np.argsort(-scores, kind="stable"):
                        if scores[at] <= threshold() and not self.local_cuts:
                            break
                        consider(selected + (int(ids[at]),), float(scores[at]), counted=True)
                    self.stats["one_attempt_leaves"] += 1
                    return
                bound, pivot, relaxed = box_bound(value * survival, p[ids], c[ids])
                self.stats["box_calls"] += 1
                if self.box_cardinality:
                    marginal = np.maximum(0.0, value * survival * p[ids] - c[ids])
                    additive = float(np.sort(marginal)[-remaining:].sum())
                    bound = min(bound, additive)
                    self.stats["cardinality_bounds"] += 1
                push(current + bound, (selected, ids, survival, used_cost, pivot, relaxed))
            add_node(forced, available, u0, c0)
            while pending and nodes < self.max_nodes:
                neg, _, node = heapq.heappop(pending)
                upper = -neg
                if upper <= threshold():
                    all_upper = max(all_upper, upper)
                    self.stats["bound_prunes"] += 1
                    continue
                nodes += 1
                selected, ids, survival, used_cost, pivot, relaxed = node
                consider(selected)
                if pivot < 0:
                    # Even an integral relaxed optimum may violate local m_j.
                    # Branch instead of declaring that pattern feasible.
                    choices = np.flatnonzero(relaxed > 0)
                    if not choices.size:
                        choices = np.arange(len(ids))
                    marginal = value * survival * p[ids[choices]] - c[ids[choices]]
                    pivot = int(choices[int(np.argmax(marginal))])
                q = int(ids[pivot])
                rest = np.delete(ids, pivot)
                chosen = selected + (q,)
                if not self.local_cuts or ctx.pattern_locally_feasible(target, chosen):
                    compatible = rest[attack[rest] != attack[q]]
                    add_node(chosen, compatible, survival * (1 - p[q]), used_cost + c[q])
                add_node(selected, rest, survival, used_cost)
        else:
            raise ValueError(self.mode)

        complete = not pending
        if pending:
            all_upper = max(all_upper, -pending[0][0])
            self.stats["node_limit_calls"] += 1
        # With existing representatives, a loose positive bound alone is not a
        # certificate. Let the unmodified full GPU pricer resolve this case.
        if not heap and all_upper > tolerance:
            complete = False
        if allowed_local is not None and not np.all(allowed_local):
            complete = False
            all_upper = math.inf
        self.stats["search_nodes"] += nodes
        self.stats["evaluations"] += evaluations
        self.stats["seconds"] += time.perf_counter() - started
        ordered = sorted(heap, reverse=True)
        return TargetPrice([t for _, t in ordered], [v for v, _ in ordered],
                           complete, evaluations, float(all_upper))
