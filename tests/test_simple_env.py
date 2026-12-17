import numpy as np
import pytest

from environment.simple_env import (N_INPUTS, SimpleBattleEnv, random_move, strongest_move,
                             win_rate)


def test_state_shape_and_range():
    env = SimpleBattleEnv(seed=0)
    s = env.reset()
    assert s.shape == (N_INPUTS,) == (46,)
    assert len(env.state_names()) == 46
    assert s.dtype == np.float32 and (s >= 0).all() and (s <= 1).all()
    assert s[:15].sum() in (1, 2) and s[15:30].sum() in (1, 2)   # one or two types each
    assert s[30] == 1.0 and s[31] == 1.0                          # full HP at start


def test_state_always_in_range():
    env = SimpleBattleEnv(max_level=100, seed=3)
    for _ in range(300):
        s = env.reset()
        assert (s >= 0).all() and (s <= 1).all()


def test_full_battle_and_rewards():
    env = SimpleBattleEnv(seed=1)
    for _ in range(50):
        env.reset()
        done, total = False, 0.0
        while not done:
            state, reward, done, info = env.step(random_move(env))
            total += reward
        assert info["result"] in ("won", "lost", "draw")
        assert total == {"won": 1.0, "lost": -1.0, "draw": 0.0}[info["result"]]
        with pytest.raises(RuntimeError):
            env.step(0)


def test_illegal_move_rejected():
    env = SimpleBattleEnv(seed=2)
    env.reset()
    legal = env.legal_moves()
    if not legal.all():
        with pytest.raises(ValueError):
            env.step(int(np.flatnonzero(~legal)[0]))


def test_same_seed_same_battles():
    a, b = SimpleBattleEnv(seed=5), SimpleBattleEnv(seed=5)
    assert all((a.reset() == b.reset()).all() for _ in range(10))


def test_strongest_beats_random():
    r = win_rate(SimpleBattleEnv(seed=0), random_move, 800)
    s = win_rate(SimpleBattleEnv(seed=0), strongest_move, 800)
    assert s > r
