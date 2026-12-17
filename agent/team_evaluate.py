"""Score a trained 3v3 network against the baselines on the test routes.

All players face exactly the same teams (same seed), so the comparison is fair.
Also reports how often each player switches by choice.

    python -m agent.team_evaluate                        # loads team_policy.npz
    python -m agent.team_evaluate --model my.npz --battles 5000
"""
from __future__ import annotations

import argparse

import numpy as np

from agent.team_train import greedy, make_net
from environment.team_env import (SWITCH, TeamBattleEnv, random_action, smart_switcher,
                           strongest_move)


def play(choose_action, battles: int, split: str = "test", seed: int = 7):
    """Returns (win rate, draw rate, voluntary switches per battle)."""
    env = TeamBattleEnv(split=split, seed=seed)
    wins = draws = switches = 0
    for _ in range(battles):
        env.reset()
        done = False
        while not done:
            forced = env.forced_switch
            action = choose_action(env)
            switches += action >= SWITCH and not forced
            _, _, done, info = env.step(action)
        wins += info["result"] == "won"
        draws += info["result"] == "draw"
    return wins / battles, draws / battles, switches / battles


def load(path: str):
    """Load a saved network; which kind it is follows from its weights."""
    with np.load(path) as f:
        kind = "scorer" if "w2" in f else "plain"
        net = make_net(kind, n_hidden=f["W1"].shape[1])
    net.load(path)
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="team_policy.npz")
    parser.add_argument("--battles", type=int, default=5000)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    players = [("your network", greedy(load(args.model))),
               ("random action", random_action),
               ("strongest move", strongest_move),
               ("smart switcher", smart_switcher)]
    print(f"{args.battles} battles on the {args.split} routes\n")
    print(f"{'player':16s} {'win rate':>9s} {'draws':>7s} {'switches/battle':>16s}")
    for name, choose in players:
        win, draw, sw = play(choose, args.battles, args.split)
        print(f"{name:16s} {win:9.1%} {draw:7.1%} {sw:16.2f}")
