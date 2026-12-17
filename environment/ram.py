"""Pokémon Red RAM addresses and battle-state reader.

Addresses come from pret/pokered's symbol file (symbols branch, pokered.sym).
We read the *battle structs* (wBattleMon / wEnemyMon) rather than party slot 1,
because those hold the Pokémon that is actually on the field, including in wild
battles where wEnemyMons is not used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol

# --- battle flags ------------------------------------------------------------
W_IS_IN_BATTLE = 0xD057          # 0 none, 1 wild, 2 trainer, 0xFF lost
W_PLAYER_MON_NUMBER = 0xCC2F     # party index of the mon on the field
W_ENEMY_MON_PARTY_POS = 0xCFE8   # enemy party index of the mon on the field (trainer)

# --- battle structs ----------------------------------------------------------
W_BATTLE_MON = 0xD014
W_ENEMY_MON = 0xCFE5
BATTLE_STRUCT_SIZE = 0x1D        # species..PP, see macros/ram.asm battle_struct

# --- stat stages (7 = neutral): attack, defense, speed, special, accuracy, evasion
W_PLAYER_MON_STAT_MODS = 0xCD1A
W_ENEMY_MON_STAT_MODS = 0xCD2E

# --- parties -----------------------------------------------------------------
W_PARTY_COUNT = 0xD163
W_PARTY_MONS = 0xD16B
W_ENEMY_PARTY_COUNT = 0xD89C
W_ENEMY_MONS = 0xD8A4
PARTY_STRUCT_SIZE = 44

# --- menus / screen ----------------------------------------------------------
W_TILE_MAP = 0xC3A0              # 20x18 tiles currently on screen
W_TOP_MENU_ITEM_Y = 0xCC24
W_TOP_MENU_ITEM_X = 0xCC25
W_CURRENT_MENU_ITEM = 0xCC26
W_MAX_MENU_ITEM = 0xCC28

TILE_CURSOR = 0xED      # ▶
TILE_DOWN_ARROW = 0xEE  # ▼ (text waiting for a button press)


class Memory(Protocol):
    def read_u8(self, addr: int) -> int: ...
    def read_range(self, addr: int, size: int) -> bytes: ...


@dataclass
class MonState:
    species: int
    hp: int
    max_hp: int
    level: int
    status: int          # raw status byte: bits 0-2 sleep counter, 3 PSN, 4 BRN, 5 FRZ, 6 PAR
    types: tuple         # (type1, type2) in-game type ids
    moves: List[int]     # 4 move ids, 0 = empty
    pp: List[int]        # 4 current PP values (low 6 bits)
    stats: tuple         # (attack, defense, speed, special)
    stat_mods: List[int] = field(default_factory=lambda: [7] * 6)


@dataclass
class BattleState:
    battle_type: int                 # 1 wild, 2 trainer
    player: MonState
    enemy: MonState
    player_slot: int
    party_hp: List[int]              # current HP for each of our party slots
    party_max_hp: List[int]
    enemy_party_hp: List[int]        # empty for wild battles
    enemy_slot: int


def _u16(b: bytes, i: int) -> int:
    return (b[i] << 8) | b[i + 1]


def parse_battle_struct(b: bytes, stat_mods: bytes) -> MonState:
    # offsets: 0 species, 1-2 HP, 3 party pos/box level, 4 status, 5-6 types, 7 catch rate,
    # 8-11 moves, 12-13 DVs, 14 level, 15-16 max HP, 17-24 atk/def/spd/spc, 25-28 PP
    return MonState(
        species=b[0],
        hp=_u16(b, 1),
        max_hp=_u16(b, 15),
        level=b[14],
        status=b[4],
        types=(b[5], b[6]),
        moves=list(b[8:12]),
        pp=[x & 0x3F for x in b[25:29]],
        stats=(_u16(b, 17), _u16(b, 19), _u16(b, 21), _u16(b, 23)),
        stat_mods=list(stat_mods[:6]),
    )


def _party_hp(mem: Memory, base: int, count: int):
    hp, max_hp = [], []
    for i in range(min(count, 6)):
        d = mem.read_range(base + i * PARTY_STRUCT_SIZE, PARTY_STRUCT_SIZE)
        hp.append(_u16(d, 1))
        max_hp.append(_u16(d, 34))
    return hp, max_hp


def read_battle_state(mem: Memory) -> BattleState:
    player = parse_battle_struct(
        mem.read_range(W_BATTLE_MON, BATTLE_STRUCT_SIZE),
        mem.read_range(W_PLAYER_MON_STAT_MODS, 6),
    )
    enemy = parse_battle_struct(
        mem.read_range(W_ENEMY_MON, BATTLE_STRUCT_SIZE),
        mem.read_range(W_ENEMY_MON_STAT_MODS, 6),
    )
    battle_type = mem.read_u8(W_IS_IN_BATTLE)
    player_slot = mem.read_u8(W_PLAYER_MON_NUMBER)
    party_hp, party_max = _party_hp(mem, W_PARTY_MONS, mem.read_u8(W_PARTY_COUNT))
    # The battle struct is the live copy for the active mon.
    if player_slot < len(party_hp):
        party_hp[player_slot] = player.hp
    enemy_party_hp: List[int] = []
    enemy_slot = 0
    if battle_type == 2:
        enemy_party_hp, _ = _party_hp(mem, W_ENEMY_MONS, mem.read_u8(W_ENEMY_PARTY_COUNT))
        enemy_slot = mem.read_u8(W_ENEMY_MON_PARTY_POS)
        if enemy_slot < len(enemy_party_hp):
            enemy_party_hp[enemy_slot] = enemy.hp
    return BattleState(battle_type, player, enemy, player_slot, party_hp, party_max,
                       enemy_party_hp, enemy_slot)


def player_lost(s: BattleState) -> bool:
    return all(h == 0 for h in s.party_hp)


def player_won(s: BattleState) -> bool:
    if s.enemy.hp != 0:
        return False
    if s.battle_type == 2:
        return all(h == 0 for h in s.enemy_party_hp)
    return True


def tile(mem: Memory, x: int, y: int) -> int:
    return mem.read_u8(W_TILE_MAP + y * 20 + x)
