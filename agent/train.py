"""Milestone 2: teach the policy network with REINFORCE.

The idea in one sentence: play a battle, and if you won, make every move you
played a bit more likely next time; if you lost, make them a bit less likely.

How "a bit more likely" works:
    choose_move() gives you log_prob = log(probability of the move you picked).
    If we minimise   loss = -reward * (sum of log_probs in the battle)
    then after a win (reward +1) the optimizer pushes those log_probs UP,
    and after a loss (reward -1) it pushes them DOWN.

The baseline trick: some matchups are easy wins whatever you do. To learn from
*surprising* results, subtract the average reward so far ("baseline") from the
reward. A win when you usually win then counts for little; a win when you usually
lose counts for a lot. This makes training much more stable.

Everything is written except the lines marked TODO (5 lines in total).
What to expect: the test win rate climbs from about 41% (random) to about 50%
after 20,000 battles. It goes up and down by a few points between checks, which
is normal: 500 test battles is a noisy measurement. Beating 55% (the "strongest
move" rule) is the tuning step: more battles, other learning rates, or rewarding
HP damage each turn instead of only win/loss.

Run it with:
    python -m agent.train                 # about 2 minutes
    python -m agent.train --battles 2000  # quicker test run
"""
from __future__ import annotations

import argparse

import torch

from agent.policy import PolicyNet, best_move, choose_move
from pbrl.simple_env import SimpleBattleEnv, win_rate


def play_battle(net: PolicyNet, env: SimpleBattleEnv):
    """Play one battle by sampling moves from the network.

    Returns (log_probs, reward): the log-probability of every move we played, and
    the final reward (+1 won, -1 lost, 0 draw). Only the last step gives a reward.
    """
    state = env.reset()
    log_probs = []
    done = False
    while not done:
        move, log_prob = choose_move(net, state, env.legal_moves())
        log_probs.append(log_prob)
        state, reward, done, info = env.step(move)
    return log_probs, reward


def evaluate(net: PolicyNet, battles: int = 500) -> float:
    """Win rate on the test routes, always playing the network's favourite move."""
    env = SimpleBattleEnv(split="test", seed=123)
    return win_rate(env, lambda e: best_move(net, e.get_state(), e.legal_moves()), battles)


def train(battles: int = 20000, lr: float = 1e-3, eval_every: int = 2000, seed: int = 0):
    torch.manual_seed(seed)
    env = SimpleBattleEnv(split="train", seed=seed)
    net = PolicyNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    baseline = 0.0          # running average of the reward
    recent = []             # results of the last battles, to print a training win rate

    first_weights = net.layers[0].weight.detach().clone()
    print(f"before training: test win rate {evaluate(net):.1%}")
    for battle in range(1, battles + 1):
        log_probs, reward = play_battle(net, env)
        recent.append(reward == 1)

        # TODO 1: how much better or worse than usual was this battle?
        #         advantage = reward minus the baseline
        advantage = ...

        # TODO 2: update the baseline so it slowly follows the average reward.
        #         A moving average: keep 99% of the old baseline and add 1% of reward.
        baseline = ...

        # TODO 3: the REINFORCE loss. Add up the log_probs (torch.stack(log_probs).sum())
        #         and multiply by -advantage (minus, because the optimizer MINIMISES).
        loss = ...

        # TODO 4 and 5: the standard PyTorch update, three calls:
        #         clear old gradients, compute new ones from the loss, take a step.
        #         (optimizer.zero_grad(), loss.backward(), optimizer.step())
        ...

        if battle == 1:   # friendly checks that the TODOs are filled in
            assert isinstance(loss, torch.Tensor), "fill in TODO 1-3 first"
            assert not torch.equal(first_weights, net.layers[0].weight), \
                "the weights didn't change: fill in TODO 4 and 5"

        if battle % eval_every == 0:
            print(f"battle {battle:6d} | training win rate (last {len(recent)}) "
                  f"{sum(recent) / len(recent):.1%} | test win rate {evaluate(net):.1%}")
            recent = []

    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--battles", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="policy.pt")
    args = parser.parse_args()

    net = train(args.battles, args.lr, seed=args.seed)
    torch.save(net.state_dict(), args.out)
    print(f"saved the trained network to {args.out}")
    print("baselines on test routes: random 42.4%, strongest move 55.4%")
