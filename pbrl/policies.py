"""Baseline policies to compare the trained agent against."""
from __future__ import annotations

import numpy as np

from .features import action_mask, expected_damage_score
from .ram import BattleState


def random_policy(state: BattleState, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(action_mask(state))))


def greedy_policy(state: BattleState, rng: np.random.Generator) -> int:
    """Pick the move with the highest power x accuracy x STAB x effectiveness."""
    mask = action_mask(state)
    scores = [expected_damage_score(m, state.player, state.enemy) if mask[i] else -np.inf
              for i, m in enumerate(state.player.moves)]
    return int(np.argmax(scores))
