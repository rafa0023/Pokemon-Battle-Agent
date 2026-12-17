"""Gen 1 battle mechanics.

Faithful: stat formula with DVs, damage formula (incl. the >255 stat scaling, 997 cap,
random 217-255), STAB, dual-type effectiveness, physical/special split by type, crits
based on base Speed (high-crit moves x8, crits ignore stat stages), Gen 1 stage table,
accuracy with the 1/256 miss, sleep (1-7 turns, can't act on waking turn), freeze (until
hit by Fire), paralysis (25% full para, Speed /4), burn (Attack /2, 1/16 per turn),
poison and Toxic, confusion, flinch, side-effect chances, type immunities to side
effects, multi-hit moves, recoil, drain, OHKO, fixed-damage moves, Super Fang, Recover /
Rest, Reflect / Light Screen, Hyper Beam recharge, two-turn moves, Leech Seed, Explosion,
Haze, Quick Attack priority, Struggle.

Simplified: Bide, Thrash/Petal Dance (plain damage), Wrap-style trapping (2-5 hits in one
turn), Fly/Dig (two-turn move without invulnerability), Counter, Disable, Mimic,
Metronome, Mirror Move, Transform, Conversion, Substitute, Mist, Rage, Pay Day bonus.
Moves with unsupported effects either deal their normal damage or do nothing.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import List, Optional

from ..gen1_data import MOVES, TYPE_CHART, TYPE_IDS
from ..sim_data import HIGH_CRIT_MOVES, MOVE_IDS, SPECIES

STRUGGLE = MOVE_IDS["STRUGGLE"]
QUICK_ATTACK = MOVE_IDS["QUICK_ATTACK"]
COUNTER = MOVE_IDS["COUNTER"]
HIGH_CRIT = set(HIGH_CRIT_MOVES)
SPECIAL_TYPES_FROM = 20          # type ids >= 20 use the Special stat
STAGE_RATIOS = [(25, 100), (28, 100), (33, 100), (40, 100), (50, 100), (66, 100), (1, 1),
                (15, 10), (2, 1), (25, 10), (3, 1), (35, 10), (4, 1)]
ATK, DEF, SPD, SPC, ACC, EVA = range(6)

# status byte layout matches the game's RAM: bits 0-2 sleep counter, then PSN, BRN, FRZ, PAR
PSN, BRN, FRZ, PAR = 0x08, 0x10, 0x20, 0x40
SLP_MASK = 0x07

T = TYPE_IDS
FIXED_DAMAGE = {MOVE_IDS["SONICBOOM"]: 20, MOVE_IDS["DRAGON_RAGE"]: 40}
LEVEL_DAMAGE = {MOVE_IDS["SEISMIC_TOSS"], MOVE_IDS["NIGHT_SHADE"]}
PSYWAVE = MOVE_IDS["PSYWAVE"]
REST = MOVE_IDS["REST"]
TOXIC = MOVE_IDS["TOXIC"]


def stat_value(base: int, dv: int, level: int, stat_exp: int = 0, is_hp: bool = False) -> int:
    bonus = math.ceil(math.sqrt(stat_exp)) // 4
    v = ((base + dv) * 2 + bonus) * level // 100
    return v + level + 10 if is_hp else v + 5


def apply_stage(value: int, stage: int) -> int:
    n, d = STAGE_RATIOS[stage + 6]
    return max(1, min(999, value * n // d))


def type_mult(move_type: int, defender_types) -> float:
    m = 1.0
    for t in dict.fromkeys(defender_types):
        m *= TYPE_CHART.get((move_type, t), 1.0)
    return m


@dataclass
class Mon:
    species: str
    level: int
    moves: List[int]
    dvs: tuple = (8, 8, 8, 8)          # atk, def, spd, spc
    hp: int = 0
    pp: List[int] = field(default_factory=list)
    status: int = 0

    def __post_init__(self):
        sp = SPECIES[self.species]
        self.id = sp["id"]
        self.base = sp["base"]
        self.types = sp["types"]
        a, d, s, c = self.dvs
        hp_dv = ((a & 1) << 3) | ((d & 1) << 2) | ((s & 1) << 1) | (c & 1)
        self.max_hp = stat_value(self.base[0], hp_dv, self.level, is_hp=True)
        self.stats = tuple(stat_value(b, dv, self.level) for b, dv in zip(self.base[1:], self.dvs))
        if not self.hp:
            self.hp = self.max_hp
        self.moves = (list(self.moves) + [0, 0, 0, 0])[:4]
        if not self.pp:
            self.pp = [MOVES[m][5] if m else 0 for m in self.moves]

    @property
    def fainted(self) -> bool:
        return self.hp <= 0


@dataclass
class Volatile:
    """Per-battler state that resets on switch."""
    stages: List[int] = field(default_factory=lambda: [0] * 6)
    confused: int = 0
    toxic: int = 0
    leech_seed: bool = False
    reflect: bool = False
    light_screen: bool = False
    recharge: bool = False
    charging: int = 0               # move id being charged
    focus_energy: bool = False
    flinched: bool = False


class Side:
    def __init__(self, party: List[Mon]):
        self.party = party
        self.active = 0
        self.vol = Volatile()

    @property
    def mon(self) -> Mon:
        return self.party[self.active]

    def switch_to(self, i: int):
        self.active = i
        self.vol = Volatile()          # stat stages, confusion, Toxic counter etc. reset

    def first_alive(self) -> Optional[int]:
        for i, m in enumerate(self.party):
            if not m.fainted:
                return i
        return None


class Battle:
    """Two sides; side 0 is the agent. `turn(move_slot_p0, move_slot_p1)` plays one turn,
    `switch_turn(party_index, move_slot_p1)` plays a turn where side 0 switches instead.

    player_picks_replacement: if False (default), a fainted player Pokémon is replaced by
    the first healthy one automatically. If True, the battle waits instead
    (`needs_replacement` becomes True) until `replace(party_index)` is called.
    """

    def __init__(self, player: List[Mon], enemy: List[Mon], wild: bool, rng: random.Random,
                 player_picks_replacement: bool = False):
        self.sides = [Side(player), Side(enemy)]
        self.wild = wild
        self.rng = rng
        self.player_picks_replacement = player_picks_replacement
        self.needs_replacement = False
        self.ended: Optional[str] = None      # "won", "lost", "ended"
        self.log: List[str] = []

    # ---------------------------------------------------------------- helpers
    def _rand(self) -> int:
        return self.rng.randrange(256)

    def _eff_speed(self, side: Side) -> int:
        s = apply_stage(side.mon.stats[SPD], side.vol.stages[SPD])
        if side.mon.status & PAR:
            s = max(1, s // 4)
        return s

    def usable_moves(self, side_idx: int) -> List[int]:
        m = self.sides[side_idx].mon
        return [i for i in range(4) if m.moves[i] and m.pp[i] > 0]

    def _chosen_move(self, idx: int, slot: int):
        """(slot, move id) actually used: a charging move continues, no PP means Struggle."""
        side = self.sides[idx]
        if side.vol.charging:
            return None, side.vol.charging
        if not self.usable_moves(idx):
            return None, STRUGGLE
        return slot, side.mon.moves[slot]

    # ---------------------------------------------------------------- turn
    def turn(self, slot0: int, slot1: int) -> None:
        assert not self.needs_replacement, "call replace() first"
        moves = [self._chosen_move(0, slot0), self._chosen_move(1, slot1)]
        order = self._order(moves[0][1], moves[1][1])
        for i, who in enumerate(order):
            if self.ended:
                return
            atk, dfn = self.sides[who], self.sides[1 - who]
            if atk.mon.fainted:
                continue
            slot, move = moves[who]
            self._act(who, atk, dfn, slot, move, moves_second=(i == 1))
            if self._any_fainted():
                self._resolve_faints()     # a faint ends the turn, as in Gen 1
                return
        self._end_of_turn()

    def switch_turn(self, new_index: int, slot1: int) -> None:
        """Side 0 switches to party member `new_index` (switching goes first, as in the
        game), then side 1 uses move slot `slot1` against the Pokémon that came in."""
        assert not self.needs_replacement, "call replace() first"
        player = self.sides[0]
        assert new_index != player.active and not player.party[new_index].fainted
        player.switch_to(new_index)
        slot, move = self._chosen_move(1, slot1)
        self._act(1, self.sides[1], player, slot, move, moves_second=True)
        if self._any_fainted():
            self._resolve_faints()
            return
        self._end_of_turn()

    def replace(self, new_index: int) -> None:
        """Send in party member `new_index` after the player's Pokémon fainted
        (only with player_picks_replacement=True). Takes no turn."""
        assert self.needs_replacement and not self.sides[0].party[new_index].fainted
        self.sides[0].switch_to(new_index)
        self.needs_replacement = False

    def _end_of_turn(self) -> None:
        for who in (0, 1):   # end-of-turn residual damage
            self._residual(self.sides[who], self.sides[1 - who])
        if self._any_fainted():
            self._resolve_faints()
            return
        for s in self.sides:
            s.vol.flinched = False

    def _priority(self, move: int) -> int:
        return 1 if move == QUICK_ATTACK else (-1 if move == COUNTER else 0)

    def _order(self, m0: int, m1: int):
        p0, p1 = self._priority(m0), self._priority(m1)
        if p0 != p1:
            return (0, 1) if p0 > p1 else (1, 0)
        s0, s1 = self._eff_speed(self.sides[0]), self._eff_speed(self.sides[1])
        if s0 == s1:
            return (0, 1) if self.rng.random() < 0.5 else (1, 0)
        return (0, 1) if s0 > s1 else (1, 0)

    # ---------------------------------------------------------------- actions
    def _can_act(self, atk: Side) -> bool:
        mon, vol = atk.mon, atk.vol
        if mon.status & SLP_MASK:
            mon.status -= 1
            return False                     # Gen 1: no move on the waking turn either
        if mon.status & FRZ:
            return False
        if vol.recharge:
            vol.recharge = False
            return False
        if vol.flinched:
            vol.flinched = False
            return False
        if vol.confused:
            vol.confused -= 1
            if vol.confused and self._rand() < 128:
                dmg = self._damage_raw(mon.level, 40, mon.stats[ATK], mon.stats[DEF])
                mon.hp = max(0, mon.hp - dmg)
                return False
        if mon.status & PAR and self._rand() < 63:
            return False
        return True

    def _act(self, who, atk: Side, dfn: Side, slot, move, moves_second: bool):
        if not self._can_act(atk):
            atk.vol.charging = 0
            return
        name, effect, power, mtype, acc, _ = MOVES[move]
        # two-turn moves: first turn charges
        if effect in ("CHARGE_EFFECT", "FLY_EFFECT") and atk.vol.charging != move:
            atk.vol.charging = move
            if slot is not None:
                atk.mon.pp[slot] -= 1
            return
        if atk.vol.charging == move:
            atk.vol.charging = 0
        elif slot is not None:
            atk.mon.pp[slot] -= 1

        if effect == "SWITCH_AND_TELEPORT_EFFECT":     # Whirlwind, Roar, Teleport
            if self.wild:
                self.ended = "ended"
            return
        if effect == "OHKO_EFFECT" and self._eff_speed(atk) < self._eff_speed(dfn):
            return
        if effect == "DREAM_EATER_EFFECT" and not dfn.mon.status & SLP_MASK:
            return
        if not self._hits(atk, dfn, acc, effect):
            if effect == "JUMP_KICK_EFFECT":
                atk.mon.hp = max(0, atk.mon.hp - 1)
            return

        if power == 0 and move not in FIXED_DAMAGE and move not in LEVEL_DAMAGE \
                and move != PSYWAVE and effect != "SUPER_FANG_EFFECT":
            self._status_move(atk, dfn, move, effect, mtype)
            return

        hits = 1
        if effect in ("TWO_TO_FIVE_ATTACKS_EFFECT", "TRAPPING_EFFECT"):
            hits = self.rng.choice([2, 2, 2, 3, 3, 3, 4, 5])
        elif effect in ("ATTACK_TWICE_EFFECT", "TWINEEDLE_EFFECT"):
            hits = 2
        total = 0
        for _ in range(hits):
            dmg = self._move_damage(atk, dfn, move, effect, power, mtype)
            if dmg == 0:
                break
            dmg = min(dmg, dfn.mon.hp)
            dfn.mon.hp -= dmg
            total += dmg
            if dfn.mon.fainted:
                break
        if total == 0:
            return
        if mtype == T["FIRE"] and dfn.mon.status & FRZ:
            dfn.mon.status &= ~FRZ
        if effect in ("DRAIN_HP_EFFECT", "DREAM_EATER_EFFECT"):
            atk.mon.hp = min(atk.mon.max_hp, atk.mon.hp + max(1, total // 2))
        elif effect == "RECOIL_EFFECT":
            atk.mon.hp = max(0, atk.mon.hp - max(1, total // (2 if move == STRUGGLE else 4)))
        elif effect == "EXPLODE_EFFECT":
            atk.mon.hp = 0
        elif effect == "HYPER_BEAM_EFFECT" and not dfn.mon.fainted:
            atk.vol.recharge = True
        if not dfn.mon.fainted:
            self._side_effect(atk, dfn, effect, mtype, moves_second)

    def _hits(self, atk: Side, dfn: Side, acc: int, effect: str) -> bool:
        if effect == "SWIFT_EFFECT":
            return True
        threshold = acc * 255 // 100
        threshold = apply_stage(threshold, atk.vol.stages[ACC]) if atk.vol.stages[ACC] else threshold
        if dfn.vol.stages[EVA]:
            threshold = apply_stage(threshold, -dfn.vol.stages[EVA])
        threshold = min(threshold, 255)
        return self._rand() < threshold              # 1/256 miss even at 100%

    @staticmethod
    def _damage_raw(level: int, power: int, a: int, d: int) -> int:
        if a > 255 or d > 255:
            a, d = max(1, (a // 4) & 0xFF), max(1, (d // 4) & 0xFF)
        dmg = (2 * level // 5 + 2) * power * a // max(d, 1) // 50
        return min(dmg, 997) + 2

    def _move_damage(self, atk: Side, dfn: Side, move, effect, power, mtype) -> int:
        a_mon, d_mon = atk.mon, dfn.mon
        if move in FIXED_DAMAGE:
            return FIXED_DAMAGE[move] if type_mult(mtype, d_mon.types) else 0
        if move in LEVEL_DAMAGE:
            return a_mon.level if type_mult(mtype, d_mon.types) else 0
        if move == PSYWAVE:
            return self.rng.randint(1, max(1, a_mon.level * 3 // 2 - 1))
        if effect == "SUPER_FANG_EFFECT":
            return max(1, d_mon.hp // 2) if type_mult(mtype, d_mon.types) else 0
        eff = type_mult(mtype, d_mon.types)
        if eff == 0:
            return 0
        if effect == "OHKO_EFFECT":
            return d_mon.hp
        special = mtype >= SPECIAL_TYPES_FROM
        ai, di = (SPC, SPC) if special else (ATK, DEF)
        crit = self._crit(atk, move)
        level = a_mon.level * (2 if crit else 1)
        a, d = a_mon.stats[ai], d_mon.stats[di]
        if not crit:
            a = apply_stage(a, atk.vol.stages[ai])
            d = apply_stage(d, dfn.vol.stages[di])
            if not special and a_mon.status & BRN:
                a = max(1, a // 2)
            if (dfn.vol.light_screen if special else dfn.vol.reflect):
                d = min(1023, d * 2)
        if effect == "EXPLODE_EFFECT":
            d = max(1, d // 2)
        dmg = self._damage_raw(level, power, a, d)
        if mtype in a_mon.types:
            dmg += dmg // 2
        for t in dict.fromkeys(d_mon.types):
            m = TYPE_CHART.get((mtype, t), 1.0)
            dmg = int(dmg * m)
        if dmg > 1:
            dmg = dmg * self.rng.randint(217, 255) // 255
        return max(dmg, 1)

    def _crit(self, atk: Side, move: int) -> bool:
        b = atk.mon.base[3] // 2
        b = b // 2 if atk.vol.focus_energy else min(255, b * 2)   # Gen 1 Focus Energy bug
        b = min(255, b * 4) if move in HIGH_CRIT else b // 2
        return self._rand() < b

    # ---------------------------------------------------------------- effects
    def _inflict(self, dfn: Side, status: int, mtype: int) -> bool:
        mon = dfn.mon
        if mon.status or mon.fainted:
            return False
        if status == BRN and T["FIRE"] in mon.types:
            return False
        if status == FRZ and T["ICE"] in mon.types:
            return False
        if status == PSN and T["POISON"] in mon.types:
            return False
        if status == PAR and mtype in mon.types:   # e.g. Body Slam can't paralyze Normal types
            return False
        mon.status = status
        return True

    def _side_effect(self, atk: Side, dfn: Side, effect: str, mtype: int, moves_second: bool):
        r = self._rand()
        chance1, chance2 = 26, 77            # ~10% and ~30%
        table = {
            "POISON_SIDE_EFFECT1": (PSN, 52), "POISON_SIDE_EFFECT2": (PSN, 103),
            "BURN_SIDE_EFFECT1": (BRN, chance1), "BURN_SIDE_EFFECT2": (BRN, chance2),
            "FREEZE_SIDE_EFFECT1": (FRZ, chance1), "FREEZE_SIDE_EFFECT2": (FRZ, chance2),
            "PARALYZE_SIDE_EFFECT1": (PAR, chance1), "PARALYZE_SIDE_EFFECT2": (PAR, chance2),
            "TWINEEDLE_EFFECT": (PSN, 52),
        }
        if effect in table:
            st, ch = table[effect]
            if r < ch:
                self._inflict(dfn, st, mtype)
        elif effect in ("FLINCH_SIDE_EFFECT1", "FLINCH_SIDE_EFFECT2"):
            if not moves_second and r < (chance1 if effect.endswith("1") else chance2):
                dfn.vol.flinched = True
        elif effect == "CONFUSION_SIDE_EFFECT" and r < chance1 and not dfn.vol.confused:
            dfn.vol.confused = self.rng.randint(2, 5)
        elif effect.endswith("_DOWN_SIDE_EFFECT") and r < 85:
            stat = ["ATTACK", "DEFENSE", "SPEED", "SPECIAL"].index(effect.split("_")[0])
            dfn.vol.stages[stat] = max(-6, dfn.vol.stages[stat] - 1)

    def _status_move(self, atk: Side, dfn: Side, move: int, effect: str, mtype: int):
        m = re.match(r"(ATTACK|DEFENSE|SPEED|SPECIAL|ACCURACY|EVASION)_(UP|DOWN)(\d)_EFFECT", effect)
        if m:
            stat = ["ATTACK", "DEFENSE", "SPEED", "SPECIAL", "ACCURACY", "EVASION"].index(m.group(1))
            amount = int(m.group(3)) * (1 if m.group(2) == "UP" else -1)
            target = atk if amount > 0 else dfn
            target.vol.stages[stat] = max(-6, min(6, target.vol.stages[stat] + amount))
            return
        if effect == "SLEEP_EFFECT":
            if not dfn.mon.status:
                dfn.mon.status = self.rng.randint(1, 7)
        elif effect == "POISON_EFFECT":
            if self._inflict(dfn, PSN, mtype) and move == TOXIC:
                dfn.vol.toxic = 1
        elif effect == "PARALYZE_EFFECT":
            if type_mult(mtype, dfn.mon.types) and not (T["ELECTRIC"] == mtype and T["GROUND"] in dfn.mon.types):
                self._inflict(dfn, PAR, -1)
        elif effect == "CONFUSION_EFFECT":
            if not dfn.vol.confused:
                dfn.vol.confused = self.rng.randint(2, 5)
        elif effect == "HEAL_EFFECT":
            mon = atk.mon
            if mon.hp == mon.max_hp:
                return
            if move == REST:
                mon.status = 2
                mon.hp = mon.max_hp
            else:
                mon.hp = min(mon.max_hp, mon.hp + mon.max_hp // 2)
        elif effect == "REFLECT_EFFECT":
            atk.vol.reflect = True
        elif effect == "LIGHT_SCREEN_EFFECT":
            atk.vol.light_screen = True
        elif effect == "FOCUS_ENERGY_EFFECT":
            atk.vol.focus_energy = True
        elif effect == "LEECH_SEED_EFFECT":
            if T["GRASS"] not in dfn.mon.types:
                dfn.vol.leech_seed = True
        elif effect == "HAZE_EFFECT":
            for s in self.sides:
                s.vol.stages = [0] * 6
        # everything else: no effect in this simulator

    def _residual(self, side: Side, other: Side):
        mon = side.mon
        if mon.fainted:
            return
        if mon.status & (PSN | BRN):
            n = side.vol.toxic if side.vol.toxic else 1
            mon.hp = max(0, mon.hp - max(1, mon.max_hp // 16) * n)
            if side.vol.toxic:
                side.vol.toxic += 1
        if side.vol.leech_seed and not mon.fainted and not other.mon.fainted:
            d = min(mon.hp, max(1, mon.max_hp // 16))
            mon.hp -= d
            other.mon.hp = min(other.mon.max_hp, other.mon.hp + d)

    # ---------------------------------------------------------------- faints
    def _any_fainted(self) -> bool:
        return any(s.mon.fainted for s in self.sides)

    def _resolve_faints(self) -> None:
        """Send in replacements or end the battle."""
        player, enemy = self.sides
        if player.mon.fainted and player.first_alive() is None:
            self.ended = "lost"
            return
        if enemy.mon.fainted:
            nxt = None if self.wild else enemy.first_alive()
            if nxt is None:
                self.ended = "won"
                return
            enemy.switch_to(nxt)
        if player.mon.fainted:
            if self.player_picks_replacement:
                self.needs_replacement = True
            else:
                player.switch_to(player.first_alive())   # same rule as the emulator driver
        for s in self.sides:
            s.vol.flinched = False

