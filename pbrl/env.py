"""Gymnasium environment: one episode = one Pokémon Red battle.

Each step is one turn: the agent picks a move slot (0-3), the game plays out the
turn, and the env stops at the next "FIGHT/PKMN/ITEM/RUN" menu or the end of battle.
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import gymnasium as gym
import numpy as np

from . import ram
from .driver import BattleDriver, Outcome, at_battle_menu
from .emulator import fast_tick, make_emulator
from .features import N_ACTIONS, OBS_DIM, action_mask, encode

WIN_REWARD = 1.0
LOSS_REWARD = -1.0
TURN_PENALTY = 0.01
MAX_TURNS = 100


def _hp_fracs(s: ram.BattleState):
    """Total remaining HP fraction for each side (0..1)."""
    ours = sum(s.party_hp) / max(sum(s.party_max_hp), 1)
    if s.battle_type == 2 and s.enemy_party_hp:
        # Enemy max HP for benched mons isn't in the party struct until sent out,
        # so use the active mon's HP fraction plus the count of other mons alive.
        alive_others = sum(1 for i, h in enumerate(s.enemy_party_hp) if h > 0 and i != s.enemy_slot)
        active = s.enemy.hp / max(s.enemy.max_hp, 1)
        theirs = (active + alive_others) / len(s.enemy_party_hp)
    else:
        theirs = s.enemy.hp / max(s.enemy.max_hp, 1)
    return ours, theirs


class RedBattleEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, rom_path: str, states_dir: str, render_mode: Optional[str] = None,
                 max_turns: int = MAX_TURNS):
        self.rom_path = rom_path
        self.states = sorted(glob.glob(os.path.join(states_dir, "*.state")))
        if not self.states:
            raise FileNotFoundError(f"No .state files in {states_dir}. See scripts/capture_battles.py")
        self.render_mode = render_mode
        self.max_turns = max_turns
        self.observation_space = gym.spaces.Box(-2.0, 2.0, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.emu = None
        self.driver = None
        self._state = None
        self.turns = 0
        self.state_path = None

    # -- helpers ---------------------------------------------------------------
    def _ensure_emu(self):
        if self.emu is None:
            self.emu = make_emulator(self.rom_path)
            self.driver = BattleDriver(self.emu)

    def action_masks(self) -> np.ndarray:
        """Used by sb3-contrib MaskablePPO."""
        return action_mask(self._state)

    # -- gym API ---------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._ensure_emu()
        idx = int(self.np_random.integers(len(self.states)))
        if options and "state" in options:
            self.state_path = options["state"]
        else:
            self.state_path = self.states[idx]
        self.emu.load_state(self.state_path)
        # Burn a random number of frames so the battle RNG differs between episodes.
        fast_tick(self.emu, int(self.np_random.integers(0, 60)))
        if not at_battle_menu(self.emu):
            out = self.driver.advance()
            if out is not Outcome.DECISION:
                raise RuntimeError(f"{self.state_path} is not at a battle menu ({out})")
        self._state = ram.read_battle_state(self.emu)
        self.turns = 0
        return encode(self._state), {"state_file": os.path.basename(self.state_path)}

    def step(self, action: int):
        before = self._state
        mask = action_mask(before)
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])   # illegal pick -> first legal move
        self.driver.choose_move(int(action))
        outcome = self.driver.advance()
        after = ram.read_battle_state(self.emu)
        self.turns += 1

        ours0, theirs0 = _hp_fracs(before)
        ours1, theirs1 = _hp_fracs(after)
        reward = (theirs0 - theirs1) - (ours0 - ours1) - TURN_PENALTY

        terminated = outcome in (Outcome.WON, Outcome.LOST, Outcome.ENDED)
        truncated = outcome is Outcome.TIMEOUT or self.turns >= self.max_turns
        if outcome is Outcome.WON:
            reward += WIN_REWARD
        elif outcome is Outcome.LOST:
            reward += LOSS_REWARD

        self._state = after
        info = {"outcome": outcome.value, "turns": self.turns, "action": int(action)}
        return encode(after), float(reward), terminated, truncated, info

    def render(self):
        if self.emu is not None:
            return np.asarray(self.emu.get_screen())[:, :, :3]

    def close(self):
        if self.emu is not None:
            self.emu.close()
            self.emu = None
