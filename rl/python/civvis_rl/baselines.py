"""Simple, deterministic Python policies operating strictly on the RL interface
(`observe()` + `legal_actions()` -> `action_idx`), used for smoke tests,
benchmarking the Python RL loop, and Phase 0 baseline evaluation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from civvis_rl import KIND_TO_INDEX


class EndTurnOnlyPolicy:
    """Always ends turn immediately (resolving mandatory prompts if EndTurn is blocked)."""

    name = "end_turn_only"

    def act(self, obs: Dict[str, Any], legal: Dict[str, Any]) -> int:
        et = int(legal["end_turn_idx"])
        if et >= 0:
            return et
        return 0


class RandomLegalPolicy:
    """Seeded uniform random policy over legal actions, with a small `end_turn_prob`
    bias so episodes progress cleanly without hitting action caps every turn."""

    name = "random_legal"

    def __init__(self, seed: int = 0, end_turn_prob: float = 0.15):
        self.rng = np.random.default_rng(seed)
        self.end_turn_prob = end_turn_prob

    def act(self, obs: Dict[str, Any], legal: Dict[str, Any]) -> int:
        count = int(legal["count"])
        if count <= 1:
            return 0
        et = int(legal["end_turn_idx"])
        if et >= 0 and self.rng.random() < self.end_turn_prob:
            return et
        return int(self.rng.integers(0, count))


# Lightweight priority table for a sanity-check heuristic operating purely on
# the RL action kinds (no strategic heuristics — purely Phase 0 plumbing check).
_PRIORITY_KINDS = [
    "keep_city",
    "found_city",
    "research",
    "civic",
    "choose_pantheon",
    "choose_dedication",
    "government",
    "slot_policy",
    "produce",
    "promote",
    "upgrade_unit",
    "city_strike",
    "ranged",
    "attack",
    "pillage",
    "improve",
    "move",
]
_PRIORITY_IDS = [KIND_TO_INDEX[k] for k in _PRIORITY_KINDS if k in KIND_TO_INDEX]
_END_TURN_KIND = KIND_TO_INDEX["end_turn"]


# Kinds that remain legal after execution (switching research/civic/production
# mid-turn), so a stateless baseline should only pick each once per (turn, entity).
_ONCE_PER_ENTITY_KINDS = {
    KIND_TO_INDEX[k]
    for k in ("research", "civic", "produce", "government", "slot_policy", "unslot_policy")
    if k in KIND_TO_INDEX
}


class SimplePriorityPolicy:
    """Minimal policy selecting the first legal action by coarse kind priority
    (found/research/produce/attack/move -> end_turn), taking toggleable
    decisions at most once per (turn, entity) so it never loops."""

    name = "simple_priority"

    def __init__(self, seed: int = 0, max_moves_per_turn: int = 12):
        self.rng = np.random.default_rng(seed)
        self.max_moves_per_turn = max_moves_per_turn
        self._last_turn = -1
        self._moves_this_turn = 0
        self._taken_once: set[tuple[int, int]] = set()

    def act(self, obs: Dict[str, Any], legal: Dict[str, Any]) -> int:
        turn = int(obs["turn"])
        if turn != self._last_turn:
            self._last_turn = turn
            self._moves_this_turn = 0
            self._taken_once.clear()

        kinds = legal["kinds"]
        kind_mask = legal["kind_mask"]
        entity_ids = legal["entity_ids"]
        et = int(legal["end_turn_idx"])

        for k in _PRIORITY_IDS:
            if not kind_mask[k]:
                continue
            if k == KIND_TO_INDEX["move"] and self._moves_this_turn >= self.max_moves_per_turn:
                continue
            idxs = np.flatnonzero(kinds == k)
            if len(idxs) == 0:
                continue
            if k in _ONCE_PER_ENTITY_KINDS:
                fresh = [int(i) for i in idxs if (k, int(entity_ids[i])) not in self._taken_once]
                if not fresh:
                    continue
                choice = fresh[int(self.rng.integers(0, len(fresh)))]
                self._taken_once.add((k, int(entity_ids[choice])))
                return choice
            if k == KIND_TO_INDEX["move"]:
                self._moves_this_turn += 1
            return int(idxs[int(self.rng.integers(0, len(idxs)))])

        if et >= 0:
            return et
        return 0
