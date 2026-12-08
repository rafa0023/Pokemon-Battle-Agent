import random

import numpy as np

from pbrl.features import OBS_DIM
from pbrl.sim.env import SimBattleEnv
from pbrl.sim.mechanics import (ATK, BRN, PAR, Battle, Mon, apply_stage, stat_value,
                                type_mult)
from pbrl.sim.scenarios import moves_at_level
from pbrl.sim_data import MOVE_IDS as M, SPECIES
from pbrl.gen1_data import TYPE_IDS as T


def battle(p, e, seed=0, wild=True):
    return Battle([p], [e], wild, random.Random(seed))


def test_stat_formula():
    # Base 100, DV 15, L100, no stat exp: (115*2)*100/100 + 5 = 235; HP: 230 + 110 = 340
    assert stat_value(100, 15, 100) == 235
    assert stat_value(100, 15, 100, is_hp=True) == 340


def test_damage_formula():
    # floor(floor((2*10/5+2) * 40 * 20 / 20) / 50) + 2 = 6
    assert Battle._damage_raw(10, 40, 20, 20) == 6
    assert Battle._damage_raw(100, 250, 999, 1) == 999   # capped at 997 + 2


def test_stage_table():
    assert apply_stage(100, 2) == 200 and apply_stage(100, -1) == 66 and apply_stage(100, 6) == 400


def test_learnset_rule():
    assert moves_at_level("SQUIRTLE", 5) == [M["TACKLE"], M["TAIL_WHIP"]]
    assert moves_at_level("SQUIRTLE", 8) == [M["TACKLE"], M["TAIL_WHIP"], M["BUBBLE"]]
    assert len(moves_at_level("PIDGEOT", 50)) == 4


def test_immunity_and_effectiveness():
    assert type_mult(T["NORMAL"], SPECIES["GASTLY"]["types"]) == 0
    p = Mon("RATTATA", 10, [M["TACKLE"]])
    e = Mon("GASTLY", 10, [M["LICK"]])
    b = battle(p, e)
    for _ in range(5):
        b.turn(0, 0)
    assert e.hp == e.max_hp            # Tackle never hurts a Ghost


def test_supereffective_beats_neutral_on_average():
    dmg = {}
    for move in ("WATER_GUN", "TACKLE"):
        total = 0
        for seed in range(300):
            p = Mon("SQUIRTLE", 20, [M[move]])
            e = Mon("GEODUDE", 20, [M["DEFENSE_CURL"]])
            battle(p, e, seed).turn(0, 0)
            total += e.max_hp - e.hp
        dmg[move] = total
    assert dmg["WATER_GUN"] > 3 * dmg["TACKLE"]


def test_thunder_wave_fails_on_ground():
    p = Mon("PIKACHU", 20, [M["THUNDER_WAVE"]])
    e = Mon("SANDSHREW", 20, [M["DEFENSE_CURL"]])
    b = battle(p, e)
    for _ in range(5):
        b.turn(0, 0)
    assert not e.status & PAR


def test_sleep_blocks_moves():
    p = Mon("ODDISH", 20, [M["SLEEP_POWDER"]])
    e = Mon("RATTATA", 20, [M["TACKLE"]])
    e.status = 3
    b = battle(p, e)
    b.turn(0, 0)
    assert p.hp == p.max_hp


def test_burn_halves_physical_damage():
    def avg(burned):
        tot = 0
        for seed in range(300):
            p = Mon("RATTATA", 20, [M["TACKLE"]], dvs=(8, 8, 15, 8))
            e = Mon("RATTATA", 20, [M["GROWL"]], dvs=(8, 8, 0, 8))
            if burned:
                p.status = BRN
            b = battle(p, e, seed)
            b.turn(0, 0)
            tot += e.max_hp - e.hp
        return tot
    assert avg(True) < 0.75 * avg(False)   # +2 constant and crits keep it above 0.5


def test_explosion_faints_user():
    p = Mon("GEODUDE", 20, [M["SELFDESTRUCT"]])
    e = Mon("ONIX", 30, [M["HARDEN"]])
    battle(p, e, seed=1).turn(0, 0)
    assert p.hp == 0


def test_trainer_sends_next_mon_and_win():
    p = Mon("MANKEY", 30, [M["KARATE_CHOP"]])
    e1, e2 = Mon("PIDGEY", 2, [M["GUST"]]), Mon("RATTATA", 2, [M["TACKLE"]])
    b = Battle([p], [e1, e2], False, random.Random(0))
    for _ in range(10):
        if b.ended:
            break
        b.turn(0, 0)
    assert b.ended == "won" and e1.hp == 0 and e2.hp == 0


def test_env_runs_and_is_reproducible():
    env = SimBattleEnv("train")
    obs, info = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)
    first = info["scenario"]
    traj = []
    done = False
    while not done:
        a = int(np.flatnonzero(env.action_masks())[0])
        obs, r, term, trunc, info = env.step(a)
        traj.append(r)
        done = term or trunc
    env2 = SimBattleEnv("train")
    _, info2 = env2.reset(seed=42)
    assert info2["scenario"] == first


def test_train_and_test_splits_disjoint():
    tr, te = SimBattleEnv("train").pool, SimBattleEnv("test").pool
    assert not set(tr.wild) & set(te.wild)
    assert not {c for c, _ in tr.trainers} & {c for c, _ in te.trainers}
