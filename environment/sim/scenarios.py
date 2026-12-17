"""Random battle matchups built from the game's own wild-encounter and trainer data."""
from __future__ import annotations

import random
from typing import List, Tuple

from ..gen1_data import MOVES
from ..sim_data import SPECIES, TRAINERS, WILD
from .mechanics import Mon

# Held out from training, used to measure generalization.
TEST_WILD_MAPS = {"Route24", "Route25", "Route8", "Route9"}
TEST_TRAINER_CLASSES = {"Lass", "Hiker", "Brock", "Misty", "Rocket"}
STARTERS = ["BULBASAUR", "CHARMANDER", "SQUIRTLE"]


def moves_at_level(species: str, level: int) -> List[int]:
    """The game's rule for wild/trainer movesets: last four moves learned by this level."""
    sp = SPECIES[species]
    moves = list(sp["start_moves"])
    for lvl, mv in sp["learnset"]:
        if lvl <= level and mv not in moves:
            moves.append(mv)
    return moves[-4:]


def random_dvs(rng: random.Random):
    return tuple(rng.randrange(16) for _ in range(4))


TRAINER_DVS = (9, 8, 8, 8)   # Gen 1 trainer mons always have DVs $98 $88


class ScenarioPool:
    def __init__(self, split: str = "train", max_level: int = 25, trainer_frac: float = 0.4,
                 max_party: int = 3):
        assert split in ("train", "test", "all")
        self.split, self.trainer_frac, self.max_party = split, trainer_frac, max_party

        def keep(name, test_set):
            return split == "all" or ((name in test_set) == (split == "test"))

        self.wild = {m: v for m, v in WILD.items()
                     if keep(m, TEST_WILD_MAPS) and max(l for l, _ in v) <= max_level}
        self.trainers = [(c, p) for c, parties in TRAINERS.items() if keep(c, TEST_TRAINER_CLASSES)
                         for p in parties if p and max(l for l, _ in p) <= max_level]
        # Our side is drawn from starters plus anything catchable on the allowed maps.
        own = set(STARTERS)
        for v in self.wild.values():
            own.update(s for _, s in v)
        self.own_species = sorted(own)

    def _player_party(self, rng: random.Random, level: int) -> List[Mon]:
        n = rng.randint(1, self.max_party)
        party = []
        for i in range(n):
            sp = rng.choice(STARTERS) if i == 0 and rng.random() < 0.5 else rng.choice(self.own_species)
            lv = max(2, level + (0 if i == 0 else rng.randint(-3, 0)))
            party.append(Mon(sp, lv, moves_at_level(sp, lv), random_dvs(rng)))
        return party

    def sample(self, rng: random.Random) -> Tuple[List[Mon], List[Mon], bool, str]:
        """Returns (player party, enemy party, is_wild, description)."""
        if self.trainers and rng.random() < self.trainer_frac:
            cls, party = rng.choice(self.trainers)
            enemy = [Mon(s, l, moves_at_level(s, l), TRAINER_DVS) for l, s in party]
            top = max(m.level for m in enemy)
            player = self._player_party(rng, top + rng.randint(-1, 4))
            return player, enemy, False, f"{cls}: " + ", ".join(f"{m.species} L{m.level}" for m in enemy)
        mp = rng.choice(sorted(self.wild))
        lv, sp = rng.choice(self.wild[mp])
        enemy = [Mon(sp, lv, moves_at_level(sp, lv), random_dvs(rng))]
        player = self._player_party(rng, lv + rng.randint(-1, 3))
        return player, enemy, True, f"wild {sp} L{lv} on {mp}"


def enemy_choice(battle, rng: random.Random) -> int:
    """Gen 1 opponent move choice. Wild mons pick uniformly. Trainers use the game's
    AI modifiers 1 and 3: avoid status moves on an already-statused target, prefer
    super-effective moves and avoid not-very-effective ones. Ties are broken randomly."""
    from .mechanics import type_mult
    usable = battle.usable_moves(1)
    if not usable:
        return 0
    if battle.wild:
        return rng.choice(usable)
    me, foe = battle.sides[1].mon, battle.sides[0].mon
    scores = {}
    for i in usable:
        _, effect, power, mtype, _, _ = MOVES[me.moves[i]]
        s = 10
        if foe.status and power == 0 and effect in ("SLEEP_EFFECT", "POISON_EFFECT", "PARALYZE_EFFECT"):
            s += 5
        m = type_mult(mtype, foe.types)
        if power > 0:
            if m > 1:
                s -= 1
            elif m < 1:
                s += 1
        scores[i] = s
    best = min(scores.values())
    return rng.choice([i for i, s in scores.items() if s == best])
