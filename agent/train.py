"""Milestone 2: teach the policy network with REINFORCE (plain NumPy).

The idea in one sentence: play a battle, and if you won, make every move you
played a bit more likely next time; if you lost, make them a bit less likely.

How "a bit more likely" works:
    net.choose_move() returns, with each move, a gradient: the direction to change
    every weight so that move becomes more likely in that state. Add up those
    gradients over the battle, then
        weights += learning_rate * advantage * total_gradient
    After a win (advantage > 0) the weights move toward the moves you played;
    after a loss (advantage < 0) they move away from them.

The baseline trick: some matchups are easy wins whatever you do. To learn from
*surprising* results, subtract the average reward so far ("baseline") from the
reward. A win when you usually win then counts for little; a win when you usually
lose counts for a lot. This makes training much more stable.

Everything is written except the lines marked TODO (4 lines in total).

What to expect: the test win rate climbs from about 40% (random) to about 50%
after 60,000 battles. It goes up and down by a few points between checks, which
is normal. A learning rate much above 0.01 tends to make training collapse. Beating 55% (the "strongest
move" rule) is the tuning step: more battles, other learning rates, or rewarding
HP damage each turn instead of only win/loss.

Run it with:
    python -m agent.train                 # about 1-2 minutes
    python -m agent.train --battles 2000  # quicker test run
"""
from __future__ import annotations

import argparse

import numpy as np

from agent.policy import PolicyNet
from environment.simple_env import SimpleBattleEnv, win_rate


def play_battle(net: PolicyNet, env: SimpleBattleEnv):
    """Play one battle by sampling moves from the network.

    Returns (grads, reward): a list with one gradient dict per move played, and the
    final reward (+1 won, -1 lost, 0 draw). Only the last step gives a reward.
    """
    state = env.reset()
    grads = []
    done = False
    while not done:
        move, grad = net.choose_move(state, env.legal_moves())
        grads.append(grad)
        state, reward, done, info = env.step(move)
    return grads, reward


def evaluate(net: PolicyNet, battles: int = 500) -> float:
    """Win rate on the test routes, always playing the network's favourite move."""
    env = SimpleBattleEnv(split="test", seed=123)
    return win_rate(env, lambda e: net.best_move(e.get_state(), e.legal_moves()), battles)


def train(battles: int = 60000, lr: float = 0.003, eval_every: int = 5000, seed: int = 0):
    env = SimpleBattleEnv(split="train", seed=seed)
    net = PolicyNet(seed=seed)
    baseline = 0.0          # running average of the reward
    recent = []             # results of the last battles, to print a training win rate

    first_weights = net.params["W1"].copy()
    print(f"before training: test win rate {evaluate(net):.1%}")
    for battle in range(1, battles + 1):
        grads, reward = play_battle(net, env)
        recent.append(reward == 1)

        # TODO 1: how much better or worse than usual was this battle?
        #         advantage = reward minus the baseline
        advantage = ...

        # TODO 2: update the baseline so it slowly follows the average reward.
        #         A moving average: keep 99% of the old baseline and add 1% of reward.
        baseline = ...

        for name in net.params:
            # TODO 3: add up the gradients of every move in this battle for this weight.
            #         grads is a list of dicts: grads[0][name], grads[1][name], ...
            #         Hint: sum(g[name] for g in grads)
            total = ...

            # TODO 4: nudge the weight:  learning rate * advantage * total
            #         (use +=, we want to go UP the gradient)
            net.params[name] = net.params[name]  # <- replace this line

        if battle == 1:   # friendly checks that the TODOs are filled in
            assert isinstance(advantage, float), "fill in TODO 1 and 2 first"
            assert not np.array_equal(first_weights, net.params["W1"]), \
                "the weights didn't change: fill in TODO 3 and 4"

        if battle % eval_every == 0:
            print(f"battle {battle:6d} | training win rate (last {len(recent)}) "
                  f"{sum(recent) / len(recent):.1%} | test win rate {evaluate(net):.1%}")
            recent = []

    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--battles", type=int, default=60000)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="policy.npz")
    args = parser.parse_args()

    net = train(args.battles, args.lr, seed=args.seed)
    net.save(args.out)
    print(f"saved the trained network to {args.out}")
    print("baselines on test routes: random 42.4%, strongest move 55.4%")
