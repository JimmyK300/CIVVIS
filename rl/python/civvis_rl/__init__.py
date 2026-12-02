"""Deterministic Python RL interface for CIVVIS (Phase 0-2)."""

from dataclasses import dataclass
from typing import List, Optional

from civvis_rl._native import (
    ACTION_FEATURE_WIDTH,
    ACTION_KINDS,
    CHOICE_BUCKETS,
    CHOICE_EXTRA_DIM,
    CITY_FEATURE_DIM,
    ENTITY_TYPES,
    GLOBAL_DIM,
    PLANES,
    UNIT_FEATURE_DIM,
    CivvisEnv,
    CivvisVecEnv,
    ExpertRecorderPool,
    activate_mods,
    active_mods,
    record_expert_episodes,
    run_builtin_matches,
)

KIND_TO_INDEX = {name: i for i, name in enumerate(ACTION_KINDS)}
PLANE_TO_INDEX = {name: i for i, name in enumerate(PLANES)}


@dataclass
class EnvConfig:
    """Reusable configuration for `CivvisEnv`, `CivvisVecEnv`, BC recording, and eval."""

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
    # Victory condition toggles (defaults match VictoryConditions::default())
    victory_science: bool = True
    victory_culture: bool = True
    victory_religious: bool = True
    victory_diplomatic: bool = True
    victory_domination: bool = True
    victory_score: bool = True
    # Phase 2 Tactical Arena & Era setup knobs
    start_era: int = 0
    tactics_cities: Optional[int] = None
    tactics_production: Optional[int] = None
    tactics_gold: Optional[int] = None
    tactics_turns_per_tech: Optional[int] = None
    tactics_fog: Optional[bool] = None
    tactics_flag: Optional[bool] = None
    tactics_heal: Optional[bool] = None
    tactics_era: Optional[str] = None
    tactics_unique_units: Optional[bool] = None

    @classmethod
    def tactics_arena(
        cls,
        *,
        map_script: str = "battlefield",
        width: int = 20,
        height: int = 20,
        max_turns: int = 25,
        opponent_ai: str = "stock",
        turn_structure: str = "simultaneous",
        tactics_cities: int = 0,
        tactics_flag: bool = True,
        tactics_fog: bool = True,
        tactics_heal: bool = True,
        tactics_era: str = "random",
        tactics_production: int = 0,
        tactics_gold: int = 0,
        tactics_turns_per_tech: int = 0,
        tactics_unique_units: bool = False,
        rl_seat: int = 0,
    ) -> "EnvConfig":
        """Convenience factory for Phase 2 tactical combat arenas (`battlefield`, `tactics_planet`, `tactics_ocean`)."""
        return cls(
            players=2,
            width=width,
            height=height,
            city_states=0,
            barbarians=False,
            map_script=map_script,
            map_topology="flat" if map_script == "battlefield" else "globe",
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent_ai,
            rl_seat=rl_seat,
            max_turns=max_turns,
            randomize_civs=True,
            max_actions_per_turn=128,
            include_action_features=True,
            tactics_cities=tactics_cities,
            tactics_production=tactics_production,
            tactics_gold=tactics_gold,
            tactics_turns_per_tech=tactics_turns_per_tech,
            tactics_fog=tactics_fog,
            tactics_flag=tactics_flag,
            tactics_heal=tactics_heal,
            tactics_era=tactics_era,
            tactics_unique_units=tactics_unique_units,
        )

    def _native_kwargs(self) -> dict:
        return dict(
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
            start_era=self.start_era,
            tactics_cities=self.tactics_cities,
            tactics_production=self.tactics_production,
            tactics_gold=self.tactics_gold,
            tactics_turns_per_tech=self.tactics_turns_per_tech,
            tactics_fog=self.tactics_fog,
            tactics_flag=self.tactics_flag,
            tactics_heal=self.tactics_heal,
            tactics_era=self.tactics_era,
            tactics_unique_units=self.tactics_unique_units,
            victory_science=self.victory_science,
            victory_culture=self.victory_culture,
            victory_religious=self.victory_religious,
            victory_diplomatic=self.victory_diplomatic,
            victory_domination=self.victory_domination,
            victory_score=self.victory_score,
        )

    def make_env(self, seed: int = 0) -> CivvisEnv:
        return CivvisEnv(seed=seed, **self._native_kwargs())

    def make_vec_env(self, num_envs: int, seeds: Optional[List[int]] = None) -> CivvisVecEnv:
        return CivvisVecEnv(num_envs=num_envs, seeds=seeds, **self._native_kwargs())

    def record_expert(
        self,
        seeds: List[int],
        ai_spec: str = "jack",
        num_workers: int = 4,
        max_samples_per_ep: int = 4096,
    ) -> list:
        kw = self._native_kwargs()
        kw.pop("include_action_features", None)
        return record_expert_episodes(
            seeds=seeds,
            ai_spec=ai_spec,
            num_workers=num_workers,
            max_samples_per_ep=max_samples_per_ep,
            **kw,
        )


__all__ = [
    "ACTION_FEATURE_WIDTH",
    "ACTION_KINDS",
    "CITY_FEATURE_DIM",
    "ENTITY_TYPES",
    "EnvConfig",
    "GLOBAL_DIM",
    "KIND_TO_INDEX",
    "PLANES",
    "PLANE_TO_INDEX",
    "UNIT_FEATURE_DIM",
    "CivvisEnv",
    "CivvisVecEnv",
    "ExpertRecorderPool",
    "activate_mods",
    "active_mods",
    "record_expert_episodes",
    "run_builtin_matches",
]
