"""Measure the win rate of a policy.

    python scripts/evaluate.py --policy greedy --split test --episodes 2000
    python scripts/evaluate.py --model runs/ppo/best_model.zip --split test --episodes 2000
    python scripts/evaluate.py --backend emu --rom red.gb --states states/heldout --policy greedy
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pbrl.policies import greedy_policy, random_policy  # noqa: E402


def run(env, act_fn, episodes, seed):
    outcomes = collections.Counter()
    turns, returns = [], []
    obs, _ = env.reset(seed=seed)
    for ep in range(episodes):
        if ep:
            obs, _ = env.reset()
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(act_fn(env, obs))
            ret += r
            done = term or trunc
        outcomes[info["outcome"]] += 1
        turns.append(info["turns"])
        returns.append(ret)
    return outcomes, float(np.mean(turns)), float(np.mean(returns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "emu"], default="sim")
    ap.add_argument("--split", choices=["train", "test", "all"], default="test", help="sim only")
    ap.add_argument("--rom")
    ap.add_argument("--states", help="emu only")
    ap.add_argument("--policy", choices=["random", "greedy"], default="greedy")
    ap.add_argument("--model", help="MaskablePPO .zip; overrides --policy")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    if a.backend == "sim":
        from pbrl.sim.env import SimBattleEnv
        env = SimBattleEnv(split=a.split)
    else:
        from pbrl.env import RedBattleEnv
        env = RedBattleEnv(a.rom, a.states)

    rng = np.random.default_rng(a.seed)
    if a.model:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(a.model, device="cpu")

        def act_fn(env, obs):
            act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            return int(act)
        name = a.model
    else:
        pol = greedy_policy if a.policy == "greedy" else random_policy

        def act_fn(env, obs):
            return pol(env._state, rng)
        name = a.policy

    outcomes, turns, ret = run(env, act_fn, a.episodes, a.seed)
    n = a.episodes
    print(f"{name}: win rate {outcomes['won'] / n:.1%} | {dict(outcomes)} | "
          f"avg turns {turns:.1f} | avg return {ret:.3f}")
    env.close()


if __name__ == "__main__":
    main()
