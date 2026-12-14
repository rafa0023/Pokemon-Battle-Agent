"""Milestone 1: the policy network.

The network looks at the 46-number battle state and outputs one score per move
slot (4 scores). We turn the scores into probabilities with softmax and pick a
move by sampling from them. Moves you can't use right now (empty slot, no PP)
get their score set to -infinity first, so their probability becomes exactly 0.

    46 inputs  ->  64 hidden neurons (ReLU)  ->  4 outputs (one per move)

Right now the weights are random, so the agent plays about as well as picking a
random move. Milestone 2 (REINFORCE) is what makes it learn.

Run this file to watch the untrained network play:
    python -m agent.policy
"""
from __future__ import annotations

import torch
import torch.nn as nn

from pbrl.simple_env import SimpleBattleEnv, win_rate


class PolicyNet(nn.Module):
    def __init__(self, n_inputs: int = 46, n_hidden: int = 64, n_actions: int = 4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),   # 46*64 weights + 64 biases
            nn.ReLU(),                       # keep positives, zero out negatives
            nn.Linear(n_hidden, n_actions),  # 64*4 weights + 4 biases
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: tensor of 46 numbers -> 4 raw scores ("logits"), one per move."""
        return self.layers(state)


def move_distribution(net: PolicyNet, state, legal) -> torch.distributions.Categorical:
    """Turn a state into a probability distribution over the 4 moves.

    state: the numpy array from env.reset() / env.step()
    legal: the boolean array from env.legal_moves()
    """
    logits = net(torch.as_tensor(state, dtype=torch.float32))
    logits = logits.masked_fill(~torch.as_tensor(legal), float("-inf"))  # block illegal moves
    return torch.distributions.Categorical(logits=logits)                # softmax inside


def choose_move(net: PolicyNet, state, legal) -> tuple[int, torch.Tensor]:
    """Sample a move. Returns (move, log_prob).

    log_prob = log(probability of the move we picked). You don't need it to play,
    but REINFORCE (milestone 2) uses it: after a win it pushes log_prob up for every
    move played in that battle, after a loss it pushes it down.
    """
    dist = move_distribution(net, state, legal)
    move = dist.sample()
    return int(move), dist.log_prob(move)


def best_move(net: PolicyNet, state, legal) -> int:
    """Pick the most likely move (no randomness). Use this to evaluate a trained agent."""
    with torch.no_grad():
        return int(move_distribution(net, state, legal).probs.argmax())


if __name__ == "__main__":
    torch.manual_seed(0)
    net = PolicyNet()
    print(f"PolicyNet has {sum(p.numel() for p in net.parameters())} weights\n")

    # Play one battle and show what the network thinks each turn.
    env = SimpleBattleEnv(seed=1)
    state = env.reset()
    print(env.description)
    done = False
    while not done:
        legal = env.legal_moves()
        with torch.no_grad():
            probs = move_distribution(net, state, legal).probs
        move, _ = choose_move(net, state, legal)
        print(env.render())
        shown = ", ".join(f"{n} {float(p):.2f}" for n, p in zip(env.move_names(), probs))
        print(f"   probabilities: {shown} -> picks slot {move} ({env.move_names()[move]})")
        state, reward, done, info = env.step(move)
    print(f"result: {info['result']} (reward {reward:+.0f})\n")

    # Score the untrained network the same way the baselines are scored.
    test_env = SimpleBattleEnv(split="test", seed=0)
    rate = win_rate(test_env, lambda e: best_move(net, e.get_state(), e.legal_moves()), 1000)
    print(f"untrained network, test routes: {rate:.1%} "
          f"(random 42.4%, strongest move 55.4%)")
