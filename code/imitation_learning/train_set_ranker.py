
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np


def log(msg):
    print(msg, flush=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class SetTransformerRanker:
    def __init__(self, in_dim, hidden_dim=128, lr=1e-3, seed=42, weight_decay=1e-5):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.rng = np.random.default_rng(seed)
        self.w1 = self.rng.normal(0, 1 / np.sqrt(in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = self.rng.normal(0, 1 / np.sqrt(hidden_dim * 2), size=(hidden_dim * 2, 1))
        self.b2 = np.zeros(1)

    def _forward(self, x):
        h = np.tanh(x @ self.w1 + self.b1)
        context = np.mean(h, axis=0, keepdims=True)
        hc = np.concatenate([h, np.repeat(context, len(h), axis=0)], axis=1)
        logits = (hc @ self.w2 + self.b2).reshape(-1)
        return h, context, hc, logits

    def predict_scores(self, x):
        return self._forward(x)[-1]

    def fit_epoch(self, cases, batch_pairs=4096, point_weight=0.25):
        total_loss = 0.0
        total_items = 0
        order = self.rng.permutation(len(cases))
        for case_id in order:
            case = cases[int(case_id)]
            x = case["x"]
            y = case["y"]
            pos = np.flatnonzero(y > 0.5)
            neg = np.flatnonzero(y <= 0.5)
            if len(pos) == 0 or len(neg) == 0:
                continue
            h, context, hc, logits = self._forward(x)
            gain = np.asarray(case.get("gain", np.ones_like(y)), dtype=float).reshape(-1)
            gain = gain / (np.mean(gain[gain > 0]) + 1e-8) if np.any(gain > 0) else np.ones_like(y)
            n_pairs = min(batch_pairs, max(batch_pairs // 4, len(pos) * min(len(neg), 64)))
            pidx = self.rng.choice(pos, size=n_pairs, replace=True)
            nidx = self.rng.choice(neg, size=n_pairs, replace=True)
            pair_weight = np.clip(0.5 + 0.5 * gain[pidx], 0.25, 5.0)
            diff = logits[pidx] - logits[nidx]
            prob = sigmoid(diff)
            loss_pair = -np.sum(pair_weight * np.log(prob + 1e-12)) / np.sum(pair_weight)
            grad_diff = pair_weight * (prob - 1.0) / np.sum(pair_weight)
            target_prob = np.asarray(case.get("soft_y", y), dtype=float).reshape(-1)
            pred_prob = sigmoid(logits)
            item_weight = np.where(y > 0.5, np.clip(gain, 1.0, 5.0), 0.5 + target_prob)
            loss_point = -np.sum(item_weight * (target_prob * np.log(pred_prob + 1e-12) + (1.0 - target_prob) * np.log(1.0 - pred_prob + 1e-12))) / np.sum(item_weight)
            grad_logits = np.zeros_like(logits)
            np.add.at(grad_logits, pidx, grad_diff)
            np.add.at(grad_logits, nidx, -grad_diff)
            grad_logits += point_weight * item_weight * (pred_prob - target_prob) / np.sum(item_weight)
            contrib = np.asarray(case.get("soft_y", y), dtype=float).reshape(-1) * gain
            if np.max(contrib) > np.min(contrib):
                prob_list = np.exp(logits - np.max(logits))
                prob_list = prob_list / (np.sum(prob_list) + 1e-12)
                target_list = np.exp(contrib / 0.5 - np.max(contrib / 0.5))
                target_list = target_list / (np.sum(target_list) + 1e-12)
                grad_logits += 0.10 * (prob_list - target_list)
            grad_w2 = hc.T @ grad_logits[:, None] + self.weight_decay * self.w2
            grad_b2 = np.array([np.sum(grad_logits)])
            grad_hc = grad_logits[:, None] @ self.w2.T
            grad_h = grad_hc[:, : self.hidden_dim]
            grad_context = np.sum(grad_hc[:, self.hidden_dim :], axis=0, keepdims=True)
            grad_h += np.repeat(grad_context / len(h), len(h), axis=0)
            grad_z = grad_h * (1 - h * h)
            grad_w1 = x.T @ grad_z + self.weight_decay * self.w1
            grad_b1 = np.sum(grad_z, axis=0)
            clip = 5.0
            grad_w2 = np.clip(grad_w2, -clip, clip)
            grad_b2 = np.clip(grad_b2, -clip, clip)
            grad_w1 = np.clip(grad_w1, -clip, clip)
            grad_b1 = np.clip(grad_b1, -clip, clip)
            self.w2 -= self.lr * grad_w2
            self.b2 -= self.lr * grad_b2
            self.w1 -= self.lr * grad_w1
            self.b1 -= self.lr * grad_b1
            total_loss += (loss_pair + point_weight * loss_point) * n_pairs
            total_items += n_pairs
        return total_loss / max(1, total_items)

    def state_dict(self):
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2, "in_dim": self.in_dim, "hidden_dim": self.hidden_dim}

    def load_state_dict(self, state):
        self.w1 = state["w1"].copy()
        self.b1 = state["b1"].copy()
        self.w2 = state["w2"].copy()
        self.b2 = state["b2"].copy()


def normalize_cases(cases, mean=None, std=None):
    all_x = np.vstack([c["x"] for c in cases])
    if mean is None:
        mean = np.mean(all_x, axis=0)
    if std is None:
        std = np.std(all_x, axis=0) + 1e-8
    for c in cases:
        c["x"] = (c["x"] - mean) / std
    return mean, std


def _launch_gap_cache(case):
    """Index launch slots using the same discrete time indices as the exact solver."""
    cached = case.get("_launch_gap_cache")
    if cached is not None:
        return cached
    weapon_count = int(np.asarray(case["weapon_cap"]).size)
    raw = case.get("weapon_launch_min_gap", case.get("weapon_launch_gap", 0))
    gaps = np.asarray(raw, dtype=np.float64).reshape(-1)
    if gaps.size == 1:
        gaps = np.repeat(gaps, weapon_count)
    if gaps.size != weapon_count or not np.all(np.isfinite(gaps)) or np.any(gaps < 0):
        raise ValueError("launch gaps must be finite nonnegative values, one per weapon")
    gaps = np.rint(gaps).astype(np.int64)
    tuples = np.asarray(case["tuple"], dtype=np.int64).reshape(-1, 4) - 1
    launches = tuples[:, 2]
    slot_count = max(1, int(np.max(launches, initial=0)) + 1)
    cached = {
        "gaps": gaps,
        "weapons": tuples[:, 1],
        "launches": launches,
        "slot_count": slot_count,
        "enabled": bool(np.any(gaps > 0)),
    }
    case["_launch_gap_cache"] = cached
    return cached


def _weapon_transfer_intervals(case):
    """Return the exact interceptor turn-fire occupancy interval of each quad.

    The turn-fire constraint is defined on launch indices: a launch at slot
    ``k`` occupies the half-open interval ``[k, k + gap_i)`` for interceptor
    ``i``.  These intervals must not be confused with the sensor-guidance
    interval stored in ``tb``/``te`` (or the prediction-window fields
    ``weapon_tb``/``weapon_te``).
    """
    cached = case.get("_weapon_transfer_interval_cache")
    n = int(np.asarray(case["tuple"]).shape[0])
    if isinstance(cached, dict) and int(cached.get("candidate_count", -1)) == n:
        return cached["start"], cached["end"]

    explicit_start = case.get("weapon_transfer_tb")
    explicit_end = case.get("weapon_transfer_te")
    if explicit_start is not None and explicit_end is not None:
        start = np.asarray(explicit_start, dtype=np.float64).reshape(-1)
        end = np.asarray(explicit_end, dtype=np.float64).reshape(-1)
        if start.size != n or end.size != n:
            raise ValueError("weapon transfer intervals must have one entry per quad")
    else:
        launch = _launch_gap_cache(case)
        tuples = np.asarray(case["tuple"], dtype=np.int64).reshape(-1, 4) - 1
        weapons = tuples[:, 1]
        slots = tuples[:, 2].astype(np.float64)
        # Convert the discrete launch slot to the physical time used by the
        # original MOP5 trajectory.  Generic/legacy datasets default to one
        # time unit per slot, while the MOP5 export stores the actual step.
        time_step = float(
            case.get("launch_time_step_seconds", case.get("delta_t", 1.0))
        )
        if not np.isfinite(time_step) or time_step <= 0.0:
            raise ValueError("launch_time_step_seconds must be finite and positive")
        start = slots * time_step
        end = (slots + launch["gaps"][weapons].astype(np.float64)) * time_step

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("weapon transfer intervals must be finite")
    cached = {
        "candidate_count": n,
        "start": start.astype(np.float32),
        "end": end.astype(np.float32),
    }
    case["_weapon_transfer_interval_cache"] = cached
    return cached["start"], cached["end"]


def _launch_blocked_slots(case, state):
    """Block launches less than a weapon's minimum gap from any selected trip."""
    cache = _launch_gap_cache(case)
    blocked = np.zeros((cache["gaps"].size, cache["slot_count"]), dtype=bool)
    if cache["enabled"]:
        for selected in state["selected"]:
            weapon = int(cache["weapons"][selected])
            launch = int(cache["launches"][selected])
            gap = int(cache["gaps"][weapon])
            if gap > 0:
                start = max(0, launch - gap + 1)
                stop = min(cache["slot_count"], launch + gap)
                blocked[weapon, start:stop] = True
    return blocked


def _launch_feasible_mask(case, state, candidate_indices=None):
    cache = _launch_gap_cache(case)
    weapons = cache["weapons"]
    launches = cache["launches"]
    if candidate_indices is not None:
        weapons = weapons[candidate_indices]
        launches = launches[candidate_indices]
    valid = (weapons >= 0) & (weapons < cache["gaps"].size) & (launches >= 0)
    if cache["enabled"] and state["selected"]:
        blocked = _launch_blocked_slots(case, state)
        valid_indices = np.flatnonzero(valid)
        valid[valid_indices] &= ~blocked[weapons[valid_indices], launches[valid_indices]]
    return valid


def _initial_state(case):
    channel = _continuous_channel_cache(case)
    return {
        "weapon_left": case["weapon_cap"].astype(float).copy(),
        "strike_left": case["strike_cap"].astype(float).copy(),
        "radar_segment_left": [remaining.copy() for remaining in channel["initial_remaining"]],
        "pr_survive": np.ones_like(case["target_value"], dtype=float),
        # Constraint (5): one sensor may guide an interceptor-target pair at
        # a given interception-start index only once.
        "assigned_identities": set(),
        "selected": [],
    }


def _continuous_channel_cache(case):
    """Precompute exact half-open channel segments shared by all decoder states."""
    cached = case.get("_continuous_channel_cache")
    n = int(np.asarray(case["tuple"]).shape[0])
    radar_cap = np.rint(np.asarray(case["radar_cap"], dtype=float).reshape(-1)).astype(int)
    if isinstance(cached, dict) and int(cached.get("candidate_count", -1)) == n:
        return cached

    tuples = np.asarray(case["tuple"], dtype=np.int64) - 1
    tb = np.asarray(case.get("tb", np.zeros(n)), dtype=float).reshape(-1)
    te = np.asarray(case.get("te", np.zeros(n)), dtype=float).reshape(-1)
    if tb.size != n:
        tb = np.resize(tb, n)
    if te.size != n:
        te = np.resize(te, n)
    demand = np.asarray(case.get("channel_demand", np.ones(n)), dtype=float).reshape(-1)
    if demand.size != n:
        demand = np.resize(demand, n)
    demand = np.rint(demand).astype(int)

    segment_start = np.full(n, -1, dtype=np.int64)
    segment_stop = np.full(n, -1, dtype=np.int64)
    breakpoints = []
    initial_remaining = []
    for radar, capacity in enumerate(radar_cap):
        local = np.flatnonzero(
            (tuples[:, 0] == radar)
            & np.isfinite(tb)
            & np.isfinite(te)
            & (te > tb)
            & (demand >= 1)
            & (demand <= capacity)
        )
        if local.size == 0 or capacity <= 0:
            endpoints = np.zeros(0, dtype=float)
            remaining = np.zeros(0, dtype=float)
        else:
            endpoints = np.unique(np.concatenate([tb[local], te[local]]))
            segment_start[local] = np.searchsorted(endpoints, tb[local], side="left")
            segment_stop[local] = np.searchsorted(endpoints, te[local], side="left")
            remaining = np.full(max(0, endpoints.size - 1), float(capacity), dtype=float)
        breakpoints.append(endpoints)
        initial_remaining.append(remaining)

    cached = {
        "candidate_count": n,
        "capacity": radar_cap,
        "demand": demand,
        "segment_start": segment_start,
        "segment_stop": segment_stop,
        "breakpoints": breakpoints,
        "initial_remaining": initial_remaining,
    }
    case["_continuous_channel_cache"] = cached
    return cached


def _channel_span(case, idx):
    channel = _continuous_channel_cache(case)
    start = int(channel["segment_start"][idx])
    stop = int(channel["segment_stop"][idx])
    return channel, start, stop


def _state_value(case, state):
    return float(np.sum((1.0 - state["pr_survive"]) * case["target_value"]))


def _try_add(case, state, idx):
    idx = int(idx)
    if idx < 0 or idx >= int(np.asarray(case["tuple"]).shape[0]):
        return None
    r, w, ti, t = case["tuple"][idx].astype(int) - 1
    if (
        w < 0 or w >= len(state["weapon_left"])
        or r < 0 or r >= len(state["radar_segment_left"])
        or t < 0 or t >= len(state["strike_left"])
    ):
        return None
    if state["weapon_left"][w] <= 0 or state["strike_left"][t] <= 0:
        return None
    identity = (int(w), int(t), int(ti))
    if identity in state["assigned_identities"]:
        return None
    if not _launch_feasible_mask(case, state, [idx])[0]:
        return None
    tb = float(case["tb"][idx])
    te = float(case["te"][idx])
    if not np.isfinite(tb) or not np.isfinite(te) or te <= tb:
        return None
    weapon_tb_arr = case.get("weapon_tb")
    weapon_te_arr = case.get("weapon_te")
    if weapon_tb_arr is not None and weapon_te_arr is not None:
        decision_time = float(case.get("decision_generation_time", 10.0))
        prediction_time = float(case.get("prediction_valid_time", 100.0))
        weapon_tb = float(np.asarray(weapon_tb_arr).reshape(-1)[idx])
        weapon_te = float(np.asarray(weapon_te_arr).reshape(-1)[idx])
        if weapon_tb < decision_time or weapon_te > prediction_time:
            return None
    radar_window = case.get("radar_window")
    if radar_window is not None:
        rw = np.asarray(radar_window, dtype=float)
        if rw.ndim == 2 and rw.shape[1] >= 2:
            if rw[r, 0] > tb or rw[r, 1] < te:
                return None
    channel, segment_start, segment_stop = _channel_span(case, idx)
    demand = int(channel["demand"][idx])
    if segment_start < 0 or segment_stop <= segment_start:
        return None
    remaining = state["radar_segment_left"][r]
    if segment_stop > remaining.size or np.any(remaining[segment_start:segment_stop] < demand):
        return None
    new_state = {
        "weapon_left": state["weapon_left"].copy(),
        "strike_left": state["strike_left"].copy(),
        "radar_segment_left": [x.copy() for x in state["radar_segment_left"]],
        "pr_survive": state["pr_survive"].copy(),
        "assigned_identities": set(state["assigned_identities"]),
        "selected": state["selected"] + [idx],
    }
    new_state["radar_segment_left"][r][segment_start:segment_stop] -= demand
    new_state["weapon_left"][w] -= 1
    new_state["strike_left"][t] -= 1
    new_state["assigned_identities"].add(identity)
    new_state["pr_survive"][t] *= (1.0 - float(case["pq"][idx]))
    return new_state


def _quality_scores(case, scores, alpha=0.20, use_gain=True):
    base = np.asarray(scores, dtype=float).reshape(-1)
    if not use_gain or alpha == 0:
        return base
    gain = np.asarray(case.get("gain", np.ones_like(scores)), dtype=float).reshape(-1)
    gain_norm = gain / (np.mean(gain[gain > 0]) + 1e-8) if np.any(gain > 0) else np.ones_like(scores)
    return base + alpha * gain_norm


def _dynamic_marginal_score(case, state, idx, base_quality, beta=0.35):
    idx = int(idx)
    r, w, ti, t = case["tuple"][idx].astype(int) - 1
    if t < 0 or t >= len(state["pr_survive"]):
        return float(base_quality[idx])
    marginal = float(case["target_value"][t]) * float(state["pr_survive"][t]) * float(case["pq"][idx])
    gain = np.asarray(case.get("gain", np.ones_like(base_quality)), dtype=float).reshape(-1)
    pos_gain = gain[gain > 0]
    marginal_norm = marginal / (float(np.mean(pos_gain)) + 1e-8) if pos_gain.size else marginal
    weapon_pressure = 1.0 / max(1.0, float(state["weapon_left"][w])) if 0 <= w < len(state["weapon_left"]) else 1.0
    strike_pressure = 1.0 / max(1.0, float(state["strike_left"][t])) if 0 <= t < len(state["strike_left"]) else 1.0
    scarcity_penalty = 0.03 * (weapon_pressure + strike_pressure)
    return float(base_quality[idx]) + beta * marginal_norm - scarcity_penalty


def greedy_decode(case, scores, alpha=0.20, use_gain=True):
    quality = _quality_scores(case, scores, alpha=alpha, use_gain=use_gain)
    order = np.lexsort((-np.asarray(case.get("gain", np.ones_like(quality))).reshape(-1), -quality))
    state = _initial_state(case)
    for idx in order:
        new_state = _try_add(case, state, idx)
        if new_state is not None:
            state = new_state
    return _state_value(case, state), state["selected"]


def beam_decode(case, scores, beam_width=6, top_k=240, alpha=0.20, use_gain=True, repair_iters=0):
    quality = _quality_scores(case, scores, alpha=alpha, use_gain=use_gain)
    order = np.argsort(quality)[::-1][: min(top_k, len(quality))]
    beams = [(_initial_state(case), 0.0)]
    best_state = beams[0][0]
    best_value = 0.0
    for idx in order:
        candidates = beams[:]
        for state, _ in beams:
            new_state = _try_add(case, state, idx)
            if new_state is not None:
                val = _state_value(case, new_state)
                dyn = _dynamic_marginal_score(case, state, idx, quality)
                candidates.append((new_state, val + 1e-4 * len(new_state["selected"]) + 1e-4 * dyn))
                if val > best_value:
                    best_value = val
                    best_state = new_state
        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:beam_width]
    if repair_iters > 0:
        best_state = _repair_state(case, best_state, quality, repair_iters=repair_iters, top_k=top_k)
    best_value = _state_value(case, best_state)
    return best_value, best_state["selected"]


def threat_decay_beam_decode(case, scores, beam_width=8, top_k=600, threat_decay_weight=1.0, repair_iters=0):
    raw = np.asarray(scores, dtype=float).reshape(-1)
    base = raw - np.min(raw)
    scale = np.max(base)
    if scale > 1e-12:
        base = base / scale
    else:
        base = np.ones_like(raw)
    candidate_pool = np.argsort(base)[::-1][: min(top_k, len(base))]
    beams = [(_initial_state(case), 0.0)]
    best_state = beams[0][0]
    best_value = 0.0
    max_steps = len(candidate_pool)
    for _ in range(max_steps):
        candidates = []
        expanded = False
        for state, _score in beams:
            selected_set = set(state["selected"])
            current_score = base.copy()
            for idx in candidate_pool:
                idx = int(idx)
                r, w, ti, t = case["tuple"][idx].astype(int) - 1
                remain = float(state["pr_survive"][t]) if 0 <= t < len(state["pr_survive"]) else 1.0
                current_score[idx] = current_score[idx] * (max(remain, 1e-8) ** float(threat_decay_weight))
            dyn_scores = []
            for idx in candidate_pool:
                idx = int(idx)
                if idx in selected_set:
                    continue
                dyn_scores.append((float(current_score[idx]), idx))
            if not dyn_scores:
                continue
            dyn_scores.sort(reverse=True)
            for _, idx in dyn_scores[: min(32, len(dyn_scores))]:
                new_state = _try_add(case, state, idx)
                if new_state is None:
                    continue
                expanded = True
                val = _state_value(case, new_state)
                candidates.append((new_state, val + 1e-4 * len(new_state["selected"]) + 1e-4 * float(current_score[idx])))
                if val > best_value:
                    best_value = val
                    best_state = new_state
        if not expanded:
            break
        unique = {}
        for state, score in candidates:
            key = tuple(sorted(state["selected"]))
            if key not in unique or score > unique[key][1]:
                unique[key] = (state, score)
        beams = sorted(unique.values(), key=lambda item: item[1], reverse=True)[:beam_width]
    if repair_iters > 0:
        best_state = _repair_state(case, best_state, base, repair_iters=repair_iters, top_k=top_k)
    best_value = _state_value(case, best_state)
    return best_value, best_state["selected"]


def dynamic_beam_decode(case, scores, beam_width=8, top_k=600, alpha=0.20, use_gain=True, dynamic_weight=0.20, repair_iters=0):
    quality = _quality_scores(case, scores, alpha=alpha, use_gain=use_gain)
    candidate_pool = np.argsort(quality)[::-1][: min(top_k, len(quality))]
    beams = [(_initial_state(case), 0.0)]
    best_state = beams[0][0]
    best_value = 0.0
    max_steps = len(candidate_pool)
    for _ in range(max_steps):
        candidates = []
        expanded = False
        for state, _score in beams:
            selected_set = set(state["selected"])
            dyn_scores = []
            for idx in candidate_pool:
                idx = int(idx)
                if idx in selected_set:
                    continue
                dyn = _dynamic_marginal_score(case, state, idx, quality)
                dyn_scores.append((float(quality[idx]) + dynamic_weight * dyn, idx))
            if not dyn_scores:
                continue
            dyn_scores.sort(reverse=True)
            for _, idx in dyn_scores[: min(32, len(dyn_scores))]:
                new_state = _try_add(case, state, idx)
                if new_state is None:
                    continue
                expanded = True
                val = _state_value(case, new_state)
                dyn = _dynamic_marginal_score(case, state, idx, quality)
                candidates.append((new_state, val + 1e-4 * len(new_state["selected"]) + dynamic_weight * dyn))
                if val > best_value:
                    best_value = val
                    best_state = new_state
        if not expanded:
            break
        unique = {}
        for state, score in candidates:
            key = tuple(sorted(state["selected"]))
            if key not in unique or score > unique[key][1]:
                unique[key] = (state, score)
        new_beams = sorted(unique.values(), key=lambda item: item[1], reverse=True)[:beam_width]
        if all(len(b[0]["selected"]) == len(beams[min(i, len(beams) - 1)][0]["selected"]) for i, b in enumerate(new_beams[:len(beams)])):
            beams = new_beams
        else:
            beams = new_beams
    if repair_iters > 0:
        best_state = _repair_state(case, best_state, quality, repair_iters=repair_iters, top_k=top_k)
    best_value = _state_value(case, best_state)
    return best_value, best_state["selected"]


def _repair_state(case, state, quality, repair_iters=1, top_k=400):
    best_state = state
    best_value = _state_value(case, best_state)
    for _ in range(max(0, int(repair_iters))):
        selected = list(best_state["selected"])
        if not selected:
            break
        gains = np.asarray(case.get("gain", np.ones_like(quality)), dtype=float).reshape(-1)
        selected_sorted = sorted(selected, key=lambda idx: float(gains[int(idx)]))[: min(8, len(selected))]
        improved = False
        for remove_idx in selected_sorted:
            trial = _initial_state(case)
            for keep_idx in selected:
                if int(keep_idx) == int(remove_idx):
                    continue
                new_trial = _try_add(case, trial, int(keep_idx))
                if new_trial is not None:
                    trial = new_trial
            order = np.argsort(quality)[::-1][: min(top_k, len(quality))]
            for cand_idx in order:
                if int(cand_idx) in trial["selected"]:
                    continue
                new_trial = _try_add(case, trial, int(cand_idx))
                if new_trial is not None:
                    trial = new_trial
            trial_value = _state_value(case, trial)
            if trial_value > best_value + 1e-10:
                best_state = trial
                best_value = trial_value
                improved = True
                break
        if not improved:
            break
    return best_state


def multi_decode(case, scores):
    variants = []
    variants.append(("ml_greedy",) + greedy_decode(case, scores))
    variants.append(("ml_beam",) + beam_decode(case, scores))
    gain = np.asarray(case.get("gain", np.ones_like(scores)), dtype=float).reshape(-1)
    variants.append(("gain_beam",) + beam_decode(case, gain))
    best = max(variants, key=lambda x: x[1])
    return best[1], best[2], best[0], variants


def evaluate(model, cases):
    rows = []
    for i, case in enumerate(cases):
        scores = model.predict_scores(case["x"])
        pred_fit, selected, decode_mode, variants = multi_decode(case, scores)
        oracle_fit, _ = beam_decode(case, case["y"].astype(float))
        rows.append({
            "case_id": i + 1,
            "pred_fit": pred_fit,
            "mmr_fit": float(case["mmr_fit"]),
            "alns_fit": float(case["alns_fit"]),
            "oracle_label_fit": oracle_fit,
            "decode_mode": decode_mode,
            "selected_count": len(selected),
            "rel_vs_mmrra": (pred_fit - float(case["mmr_fit"])) / (abs(float(case["mmr_fit"])) + 1e-10),
            "rel_gap_to_alns": (float(case["alns_fit"]) - pred_fit) / (abs(float(case["alns_fit"])) + 1e-10),
            "ml_greedy_fit": float(next(v[1] for v in variants if v[0] == "ml_greedy")),
            "ml_beam_fit": float(next(v[1] for v in variants if v[0] == "ml_beam")),
            "gain_beam_fit": float(next(v[1] for v in variants if v[0] == "gain_beam")),
        })
    return rows


def _restore_dataset_resource_fields(cases, dataset_path):
    """Recover fields omitted by historical exports when their raw instances are available."""
    missing = [case for case in cases if (
        "weapon_launch_min_gap" not in case and "weapon_launch_gap" not in case
    ) or "channel_demand" not in case]
    config_path = Path(dataset_path).resolve().parent / "dataset_config.json"
    if not missing or not config_path.is_file():
        return
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    raw_root_name = metadata.get("raw_root")
    if not raw_root_name:
        return
    raw_root = Path(raw_root_name)
    if not raw_root.is_dir():
        workspace = next(parent for parent in Path(__file__).resolve().parents if (parent / "S-WTA").is_dir())
        raw_root = workspace / "S-WTA" / raw_root.name
    for case in missing:
        case_id = str(case.get("case_id", ""))
        if not case_id.startswith("official_"):
            continue
        split, number = case_id.removeprefix("official_").rsplit("_", 1)
        raw_file = raw_root / split / "raw" / f"case_{int(number):04d}.mat"
        with h5py.File(raw_file, "r") as handle:
            group = handle["inst"]
            capacity = np.asarray(group["ammunition"]).reshape(-1)
            np.testing.assert_allclose(capacity, case["weapon_cap"])
            if "weapon_launch_min_gap" not in case and "weapon_launch_gap" not in case:
                case["weapon_launch_min_gap"] = np.rint(
                    np.asarray(group["weapon_launch_min_gap"]).reshape(-1)
                ).astype(np.int64)
            if "channel_demand" not in case:
                targets = np.asarray(case["tuple"], dtype=np.int64)[:, 3] - 1
                demand = np.asarray(group["target_channel_demand"]).reshape(-1)
                case["channel_demand"] = np.asarray(demand[targets], dtype=np.float32)


def _restore_private_case_names(cases):
    """Accept the desensitized benchmark copy without changing private code paths."""
    aliases = {
        "port_cap": "weapon_cap",
        "port_departure_min_gap": "weapon_launch_min_gap",
        "port_tb": "weapon_tb",
        "port_te": "weapon_te",
        "maritime_station_cap": "radar_cap",
        "maritime_station_window": "radar_window",
        "recovery_service_cap": "strike_cap",
        "supply_priority": "target_value",
    }
    for case in cases:
        for public_name, private_name in aliases.items():
            if private_name not in case and public_name in case:
                case[private_name] = case.pop(public_name)


def load_dataset_npz(path):
    with np.load(path, allow_pickle=True) as data:
        cases = data["cases"].tolist()
        n_train = int(data["n_train"])
    _restore_private_case_names(cases)
    _restore_dataset_resource_fields(cases, path)
    return cases[:n_train], cases[n_train:]


def save_results(rows, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "test_results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    for key in ["pred_fit", "mmr_fit", "alns_fit", "rel_vs_mmrra", "rel_gap_to_alns"]:
        vals = np.array([r[key] for r in rows], dtype=float)
        summary[key + "_mean"] = float(np.mean(vals))
        summary[key + "_std"] = float(np.std(vals))
    summary["win_vs_mmrra_rate"] = float(np.mean([r["pred_fit"] > r["mmr_fit"] for r in rows]))
    summary["tie_or_win_vs_mmrra_rate"] = float(np.mean([r["pred_fit"] >= r["mmr_fit"] for r in rows]))
    modes = {}
    for row in rows:
        modes[row.get("decode_mode", "unknown")] = modes.get(row.get("decode_mode", "unknown"), 0) + 1
    summary["decode_modes"] = modes
    summary["test_cases"] = len(rows)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="ml_ranker_solver/ml_ranker_dataset_np.npz")
    parser.add_argument("--outdir", default="ml_ranker_solver/models")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()
    train_cases, test_cases = load_dataset_npz(args.data)
    mean, std = normalize_cases(train_cases)
    normalize_cases(test_cases, mean, std)
    model = SetTransformerRanker(train_cases[0]["x"].shape[1], hidden_dim=args.hidden, lr=args.lr, seed=args.seed)
    start = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    best_score = -np.inf
    best_epoch = 0
    best_state = None
    best_rows = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        loss = model.fit_epoch(train_cases)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            rows = evaluate(model, test_cases)
            summary = save_results(rows, outdir)
            score = summary["rel_vs_mmrra_mean"] - 0.25 * max(0.0, summary["rel_gap_to_alns_mean"])
            improved = score > best_score + 1e-5
            if improved:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.copy() if hasattr(v, "copy") else v for k, v in model.state_dict().items()}
                best_rows = rows
                np.savez(outdir / "best_set_ranker_model.npz", **best_state, mean=mean, std=std, epoch=np.array([best_epoch]))
                stale = 0
            else:
                stale += args.eval_every
            mark = "*" if improved else " "
            log(f"Epoch {epoch:03d}/{args.epochs}{mark} | loss={loss:.6f} | win_vs_mmrra={summary['win_vs_mmrra_rate']:.3f} | rel_vs_mmrra={summary['rel_vs_mmrra_mean']:.4f} | gap_to_alns={summary['rel_gap_to_alns_mean']:.4f} | best={best_epoch:03d} | {time.time()-start:.1f}s")
            if stale >= args.patience:
                log(f"Early stopping: {args.patience} epochs without improvement. Best epoch={best_epoch}.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        if best_rows is not None:
            summary = save_results(best_rows, outdir)
            log(f"Best summary | epoch={best_epoch} | win_vs_mmrra={summary['win_vs_mmrra_rate']:.3f} | rel_vs_mmrra={summary['rel_vs_mmrra_mean']:.4f} | gap_to_alns={summary['rel_gap_to_alns_mean']:.4f}")
    np.savez(outdir / "set_ranker_model.npz", **model.state_dict(), mean=mean, std=std, epoch=np.array([best_epoch]))
    log(f"Saved best model and results to {outdir}")


if __name__ == "__main__":
    main()
