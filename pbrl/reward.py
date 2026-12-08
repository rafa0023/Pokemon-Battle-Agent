"""Reward shared by the emulator env and the simulator env."""
from __future__ import annotations

from .ram import BattleState

WIN_REWARD = 1.0
LOSS_REWARD = -1.0
TURN_PENALTY = 0.01


def hp_fracs(s: BattleState):
    """Remaining HP fraction for each side (0..1), counting the whole party."""
    ours = sum(s.party_hp) / max(sum(s.party_max_hp), 1)
    if s.battle_type == 2 and s.enemy_party_hp:
        # Benched enemy max HP isn't in RAM until sent out, so count each other mon alive as 1.
        alive_others = sum(1 for i, h in enumerate(s.enemy_party_hp) if h > 0 and i != s.enemy_slot)
        active = s.enemy.hp / max(s.enemy.max_hp, 1)
        theirs = (active + alive_others) / len(s.enemy_party_hp)
    else:
        theirs = s.enemy.hp / max(s.enemy.max_hp, 1)
    return ours, theirs


def turn_reward(before: BattleState, after: BattleState, outcome: str) -> float:
    ours0, theirs0 = hp_fracs(before)
    ours1, theirs1 = hp_fracs(after)
    r = (theirs0 - theirs1) - (ours0 - ours1) - TURN_PENALTY
    if outcome == "won":
        r += WIN_REWARD
    elif outcome == "lost":
        r += LOSS_REWARD
    return r
