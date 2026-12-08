"""Gymnasium env backed by the Gen 1 simulator. Same observation, action space,
action masking and reward as the emulator env (pbrl/env.py), so a policy trained here
can be evaluated on the real game later."""
from __future__ import annotations

import random
from typing import Optional

import gymnasium as gym
import numpy as np

from ..features import N_ACTIONS, OBS_DIM, action_mask, encode
from ..ram import BattleState, MonState
from ..reward import turn_reward
from .mechanics import Battle, Mon, Side
from .scenarios import ScenarioPool, enemy_choice

MAX_TURNS = 100


def _mon_state(mon: Mon, side: Side) -> MonState:
    return MonState(species=mon.id, hp=mon.hp, max_hp=mon.max_hp, level=mon.level,
                    status=mon.status, types=mon.types, moves=list(mon.moves), pp=list(mon.pp),
                    stats=mon.stats, stat_mods=[st + 7 for st in side.vol.stages])


def battle_state(b: Battle) -> BattleState:
    p, e = b.sides
    return BattleState(
        battle_type=1 if b.wild else 2,
        player=_mon_state(p.mon, p), enemy=_mon_state(e.mon, e),
        player_slot=p.active,
        party_hp=[m.hp for m in p.party], party_max_hp=[m.max_hp for m in p.party],
        enemy_party_hp=[] if b.wild else [m.hp for m in e.party],
        enemy_slot=e.active,
    )


class SimBattleEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, split: str = "train", max_level: int = 25, trainer_frac: float = 0.4,
                 max_party: int = 3, max_turns: int = MAX_TURNS, render_mode: Optional[str] = None):
        self.pool = ScenarioPool(split, max_level, trainer_frac, max_party)
        self.max_turns = max_turns
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(-2.0, 2.0, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.rng = random.Random()
        self.battle: Optional[Battle] = None
        self._state: Optional[BattleState] = None

    def action_masks(self) -> np.ndarray:
        return action_mask(self._state)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        player, enemy, wild, desc = self.pool.sample(self.rng)
        self.battle = Battle(player, enemy, wild, self.rng)
        self.turns = 0
        self.desc = desc
        self._state = battle_state(self.battle)
        return encode(self._state), {"scenario": desc}

    def step(self, action: int):
        before = self._state
        mask = action_mask(before)
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])
        self.battle.turn(int(action), enemy_choice(self.battle, self.rng))
        self.turns += 1
        after = battle_state(self.battle)
        outcome = self.battle.ended or "decision"
        reward = turn_reward(before, after, outcome)
        terminated = self.battle.ended is not None
        truncated = not terminated and self.turns >= self.max_turns
        self._state = after
        info = {"outcome": outcome if terminated else ("timeout" if truncated else "decision"),
                "turns": self.turns, "action": int(action), "scenario": self.desc}
        return encode(after), float(reward), terminated, truncated, info

    def render(self):
        p, e = self.battle.sides
        return (f"turn {self.turns}: {p.mon.species} L{p.mon.level} {p.mon.hp}/{p.mon.max_hp} vs "
                f"{e.mon.species} L{e.mon.level} {e.mon.hp}/{e.mon.max_hp}")
