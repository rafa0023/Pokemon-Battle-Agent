"""Win rates of the two baseline players in the simple 1v1 environment.
Your agent should beat "random" and try to beat "strongest move".

    python environment/scripts/baselines.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from environment.simple_env import SimpleBattleEnv, random_move, strongest_move, win_rate  # noqa: E402

for split in ("train", "test"):
    for name, fn in (("random", random_move), ("strongest move", strongest_move)):
        env = SimpleBattleEnv(split=split, seed=0)
        print(f"{split:5s} | {name:14s} | win rate {win_rate(env, fn, 3000):.1%}")
