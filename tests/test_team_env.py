import random

import numpy as np
import pytest

from agent.team_network import ActionScorerNet
from agent.team_train import evaluate, make_net, play_battle, returns
from environment.sim.mechanics import Battle, Mon
from environment.sim_data import MOVE_IDS as M
from environment.team_env import (N_ACTIONS, N_INPUTS, SWITCH, TeamBattleEnv, random_action,
                           smart_switcher, strongest_move, win_rate)


def test_state_shape_and_range():
    env = TeamBattleEnv(seed=0)
    s = env.reset()
    assert s.shape == (N_INPUTS,) == (64,) and len(env.state_names()) == 64
    assert s.dtype == np.float32 and (s >= 0).all() and (s <= 1).all()
    assert s[50:62].reshape(3, 4)[:, 1].tolist() == [1, 0, 0]     # team member 0 starts
    assert s[62] == 1.0 and s[63] == 0.0
    assert len(env.team) == len(env.enemy_team) == 3


def test_legal_actions_at_start():
    env = TeamBattleEnv(seed=0)
    env.reset()
    legal = env.legal_actions()
    assert legal.shape == (N_ACTIONS,)
    assert legal[SWITCH:].tolist() == [False, True, True]       # not to the one already out


def test_switch_changes_active_and_enemy_gets_a_free_hit():
    env = TeamBattleEnv(seed=2)
    env.reset()
    _, _, done, info = env.step(SWITCH + 1)
    assert info["switched"] and env.battle.sides[0].active == 1 and env.turn == 1
    assert env.get_state()[50 + 4 + 1] == 1.0                    # team1_active


def test_forced_switch_only_allows_switches():
    env = TeamBattleEnv(seed=0)
    seen = 0
    for _ in range(100):
        env.reset()
        done = False
        while not done:
            legal = env.legal_actions()
            if env.forced_switch:
                seen += 1
                assert not legal[:SWITCH].any() and legal[SWITCH:].any()
                assert env.get_state()[63] == 1.0
                active = env.battle.sides[0].active
                assert not legal[SWITCH + active] and env.me.fainted
                turn = env.turn
                _, _, done, _ = env.step(random_action(env))
                assert env.turn == turn and not env.me.fainted     # no turn is played
            else:
                _, _, done, _ = env.step(random_action(env))
            assert (env.get_state() >= 0).all() and (env.get_state() <= 1).all()
    assert seen > 50


def test_illegal_action_raises():
    env = TeamBattleEnv(seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(SWITCH + 0)


def test_battle_rewards_and_results():
    env = TeamBattleEnv(seed=1)
    for _ in range(50):
        env.reset()
        done, total = False, 0.0
        while not done:
            _, r, done, info = env.step(strongest_move(env))
            total += r
        assert info["result"] in ("won", "lost", "draw")
        assert total == {"won": 1.0, "lost": -1.0, "draw": 0.0}[info["result"]]
        if info["result"] == "won":
            assert all(m.fainted for m in env.enemy_team)
        if info["result"] == "lost":
            assert all(m.fainted for m in env.team)


def test_same_seed_same_teams_for_every_player():
    a, b = TeamBattleEnv(seed=5), TeamBattleEnv(seed=5)
    for _ in range(5):
        a.reset(), b.reset()
        assert a.description == b.description
        while not a.done:
            a.step(random_action(a))


def test_baselines_run_and_heuristics_beat_random():
    r = win_rate(TeamBattleEnv(seed=0), random_action, 300)
    s = win_rate(TeamBattleEnv(seed=0), strongest_move, 300)
    m = win_rate(TeamBattleEnv(seed=0), smart_switcher, 300)
    assert s > r and m > r


def test_sim_replace_and_switch_turn():
    p = [Mon("RATTATA", 10, [M["TACKLE"]]), Mon("PIDGEY", 10, [M["GUST"]])]
    e = [Mon("RATTATA", 10, [M["TACKLE"]])]
    b = Battle(p, e, False, random.Random(0), player_picks_replacement=True)
    b.switch_turn(1, 0)
    assert b.sides[0].active == 1 and p[1].hp < p[1].max_hp and p[0].hp == p[0].max_hp
    p[1].hp = 1
    while not b.needs_replacement and not b.ended:
        b.turn(0, 0)
    if b.needs_replacement:
        b.replace(0)
        assert b.sides[0].active == 0


@pytest.mark.parametrize("kind", ["scorer", "plain"])
def test_training_pieces(kind):
    assert returns([0.1, 0.3, 1.0]) == pytest.approx([1.4, 1.3, 1.0])
    assert returns([0.1, 0.3, 1.0], gamma=0.5) == pytest.approx([0.5, 0.8, 1.0])
    net = make_net(kind, seed=0)
    grads, rewards, result = play_battle(net, TeamBattleEnv(seed=0))
    assert len(grads) == len(rewards) and result in ("won", "lost", "draw")
    assert 0 <= evaluate(net, battles=20) <= 1


def test_scorer_gradient_matches_numerical_estimate():
    net = ActionScorerNet(seed=1)
    env = TeamBattleEnv(seed=0)
    state, legal = env.reset(), env.legal_actions()
    action = int(np.flatnonzero(legal)[-1])
    probs, cache = net.forward(state, legal)
    assert probs[~legal].sum() == 0 and probs.sum() == pytest.approx(1)
    grad = net.gradient(state, cache, probs, action)
    rng = np.random.default_rng(0)
    for name, w in net.params.items():
        for _ in range(5):
            idx = tuple(rng.integers(0, n) for n in w.shape)
            old = w[idx]
            w[idx] = old + 1e-5
            up = np.log(net.forward(state, legal)[0][action])
            w[idx] = old - 1e-5
            down = np.log(net.forward(state, legal)[0][action])
            w[idx] = old
            assert grad[name][idx] == pytest.approx((up - down) / 2e-5, abs=1e-6)
