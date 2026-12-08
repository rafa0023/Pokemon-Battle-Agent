"""Turns a BattleState into a fixed-length float vector and an action mask."""
from __future__ import annotations

import numpy as np

from .gen1_data import MOVES, TYPE_CHART, TYPE_IDS
from .ram import BattleState, MonState

TYPE_LIST = sorted(set(TYPE_IDS.values()))           # 15 real types
TYPE_INDEX = {t: i for i, t in enumerate(TYPE_LIST)}
N_TYPES = len(TYPE_LIST)
N_ACTIONS = 4

MON_DIM = N_TYPES + 2 + 1 + 6 + 6           # types, hp frac + max hp, level, status, stat mods
MOVE_DIM = 1 + N_TYPES + 3 + 2 + 2          # present, type, power/acc/pp, effectiveness, stab, status move
OBS_DIM = 2 * MON_DIM + 4 * MOVE_DIM + 1 + 2


def type_multiplier(move_type: int, defender_types) -> float:
    m = 1.0
    for t in dict.fromkeys(defender_types):   # dual types count once each
        m *= TYPE_CHART.get((move_type, t), 1.0)
    return m


def _types(types) -> np.ndarray:
    v = np.zeros(N_TYPES, np.float32)
    for t in types:
        if t in TYPE_INDEX:
            v[TYPE_INDEX[t]] = 1.0
    return v


def _status(byte: int) -> np.ndarray:
    # OK, SLP, PSN, BRN, FRZ, PAR
    v = np.zeros(6, np.float32)
    if byte & 0x07:
        v[1] = 1
    elif byte & 0x08:
        v[2] = 1
    elif byte & 0x10:
        v[3] = 1
    elif byte & 0x20:
        v[4] = 1
    elif byte & 0x40:
        v[5] = 1
    else:
        v[0] = 1
    return v


def encode_mon(m: MonState) -> np.ndarray:
    hp_frac = m.hp / m.max_hp if m.max_hp else 0.0
    mods = (np.asarray(m.stat_mods, np.float32) - 7.0) / 6.0
    return np.concatenate([
        _types(m.types),
        [hp_frac, m.max_hp / 400.0],
        [m.level / 100.0],
        _status(m.status),
        mods,
    ]).astype(np.float32)


def encode_move(move_id: int, pp: int, user: MonState, target: MonState) -> np.ndarray:
    if move_id == 0 or move_id not in MOVES:
        return np.zeros(MOVE_DIM, np.float32)
    _, effect, power, mtype, acc, max_pp = MOVES[move_id]
    eff = type_multiplier(mtype, target.types)
    stab = 1.0 if mtype in user.types else 0.0
    return np.concatenate([
        [1.0],
        _types([mtype]),
        [power / 250.0, acc / 100.0, pp / max(max_pp, 1)],
        [eff / 4.0, 1.0 if eff == 0 else 0.0],
        [stab, 1.0 if power == 0 else 0.0],
    ]).astype(np.float32)


def encode(s: BattleState) -> np.ndarray:
    moves = [encode_move(m, p, s.player, s.enemy) for m, p in zip(s.player.moves, s.player.pp)]
    alive = sum(1 for h in s.party_hp if h > 0) / 6.0
    enemy_alive = (sum(1 for h in s.enemy_party_hp if h > 0) / 6.0) if s.enemy_party_hp else 1 / 6
    vec = np.concatenate([encode_mon(s.player), encode_mon(s.enemy), *moves,
                          [1.0 if s.battle_type == 2 else 0.0], [alive, enemy_alive]])
    assert vec.shape == (OBS_DIM,), vec.shape
    return vec.astype(np.float32)


def action_mask(s: BattleState) -> np.ndarray:
    mask = np.array([m != 0 and p > 0 for m, p in zip(s.player.moves, s.player.pp)], bool)
    if not mask.any():
        mask[0] = True   # no PP anywhere: the game uses Struggle whatever we pick
    return mask


def expected_damage_score(move_id: int, user: MonState, target: MonState) -> float:
    """Power x accuracy x STAB x type effectiveness. Used by the greedy baseline."""
    if move_id == 0 or move_id not in MOVES:
        return -1.0
    _, _, power, mtype, acc, _ = MOVES[move_id]
    stab = 1.5 if mtype in user.types else 1.0
    return power * acc / 100.0 * stab * type_multiplier(mtype, target.types)
