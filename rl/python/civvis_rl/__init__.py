"""Deterministic Python RL interface for CIVVIS (Phase 0)."""

from dataclasses import dataclass, field
from typing import List, Optional

from civvis_rl._native import (
    ACTION_FEATURE_WIDTH,
    ACTION_KINDS,
    CITY_FEATURE_DIM,
    ENTITY_TYPES,
    PLANES,
    UNIT_FEATURE_DIM,
    CivvisEnv,
    CivvisVecEnv,
    run_builtin_matches,
)

KIND_TO_INDEX = {name: i for i, name in enumerate(ACTION_KINDS)}
PLANE_TO_INDEX = {name: i for i, name in enumerate(PLANES)}


@dataclass
class EnvConfig:
    """Reusable configuration for `CivvisEnv`, `CivvisVecEnv`, and eval scripts."""

    players: int = 2
    width: Optional[int] = None
    height: Optional[int] = None
    city_states: Optional[int] = None
    barbarians: bool = True
    map_script: str = "pangaea"
    map_topology: str = "flat"
    speed: str = "online"
    turn_structure: str = "sequential"
    difficulty: str = "prince"
    opponent_ai: str = "stock"
    rl_seat: int = 0
    max_turns: Optional[int] = None
    civs: Optional[List[str]] = None
    randomize_civs: bool = False
    max_actions_per_turn: int = 256
    include_action_features: bool = True

    def make_env(self, seed: int = 0) -> CivvisEnv:
        return CivvisEnv(
            seed=seed,
            players=self.players,
            width=self.width,
            height=self.height,
            city_states=self.city_states,
            barbarians=self.barbarians,
            map_script=self.map_script,
            map_topology=self.map_topology,
            speed=self.speed,
            turn_structure=self.turn_structure,
            difficulty=self.difficulty,
            opponent_ai=self.opponent_ai,
            rl_seat=self.rl_seat,
            max_turns=self.max_turns,
            civs=self.civs,
            randomize_civs=self.randomize_civs,
            max_actions_per_turn=self.max_actions_per_turn,
            include_action_features=self.include_action_features,
        )

    def make_vec_env(self, num_envs: int, seeds: Optional[List[int]] = None) -> CivvisVecEnv:
        return CivvisVecEnv(
            num_envs=num_envs,
            seeds=seeds,
            players=self.players,
            width=self.width,
            height=self.height,
            city_states=self.city_states,
            barbarians=self.barbarians,
            map_script=self.map_script,
            map_topology=self.map_topology,
            speed=self.speed,
            turn_structure=self.turn_structure,
            difficulty=self.difficulty,
            opponent_ai=self.opponent_ai,
            rl_seat=self.rl_seat,
            max_turns=self.max_turns,
            civs=self.civs,
            randomize_civs=self.randomize_civs,
            max_actions_per_turn=self.max_actions_per_turn,
            include_action_features=self.include_action_features,
        )


__all__ = [
    "ACTION_FEATURE_WIDTH",
    "ACTION_KINDS",
    "CITY_FEATURE_DIM",
    "ENTITY_TYPES",
    "EnvConfig",
    "KIND_TO_INDEX",
    "PLANES",
    "PLANE_TO_INDEX",
    "UNIT_FEATURE_DIM",
    "CivvisEnv",
    "CivvisVecEnv",
    "run_builtin_matches",
]
