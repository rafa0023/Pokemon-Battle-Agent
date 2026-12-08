"""Measure win rate of a policy over many battles.

    python scripts/evaluate.py --rom red.gb --states states/battles --policy greedy --episodes 200
    python scripts/evaluate.py --rom red.gb --states states/battles --model runs/ppo/final.zip
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pbrl.env import RedBattleEnv  # noqa: E402
from pbrl.policies import greedy_policy, random_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--policy", choices=["random", "greedy"], default="random")
    ap.add_argument("--model", help="path to a MaskablePPO .zip; overrides --policy")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    env = RedBattleEnv(a.rom, a.states)
    rng = np.random.default_rng(a.seed)
    model = None
    if a.model:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(a.model)

    outcomes = collections.Counter()
    turns, returns = [], []
    obs, _ = env.reset(seed=a.seed)
    for ep in range(a.episodes):
        if ep:
            obs, _ = env.reset()
        done, ret = False, 0.0
        while not done:
            if model is not None:
                act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            elif a.policy == "greedy":
                act = greedy_policy(env._state, rng)
            else:
                act = random_policy(env._state, rng)
            obs, r, term, trunc, info = env.step(int(act))
            ret += r
            done = term or trunc
        outcomes[info["outcome"]] += 1
        turns.append(info["turns"])
        returns.append(ret)
    n = a.episodes
    name = a.model or a.policy
    print(f"{name}: win rate {outcomes['won'] / n:.1%} | outcomes {dict(outcomes)} | "
          f"avg turns {np.mean(turns):.1f} | avg return {np.mean(returns):.3f}")
    env.close()


if __name__ == "__main__":
    main()
