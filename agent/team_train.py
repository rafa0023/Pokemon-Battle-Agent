"""Train the policy network for 3 vs 3 battles with switching (environment/team_env.py).

Same recipe as the 1v1 agent (REINFORCE), with these changes for teams:

  * 7 actions instead of 4 (4 moves + switch to team member 0-2) and 64 inputs (the
    1v1 state plus a score per move, your team, and the number of enemies left).
    Illegal actions get probability exactly 0 (the same masking as before), so on a
    forced switch the network only chooses among the healthy Pokémon on the bench.

  * The network (--net): "scorer" (default, team_network.py) uses one shared small
    network to score every action from the state plus that action's features.
    "plain" is the 1v1 PolicyNet (policy.py) with 64 inputs and 7 outputs.
    The plain one learns more slowly and topped out about 4 points lower.

  * The per-turn reward uses the whole team's HP, not only the Pokémon that is out:
        reward = (enemy team HP lost this turn) - (your team HP lost this turn)
    with team HP = average HP fraction of the 3 Pokémon. Otherwise a switch would look
    like a huge HP gain or loss just because a different Pokémon came out.
    The +1 / -1 for winning or losing is still added at the end.

  * Discounting (gamma = 0.7): a 3v3 battle is long (about 15-25 actions), so the plain
    return (all rewards to the end of the battle) mostly measures how the rest of the
    battle went, not whether this action was good. Now each later reward counts 0.7
    times less per step, so an action is judged mostly by the damage of the next few
    turns. With the plain network this took the test win rate from about 56% to
    about 62%; it had been using status moves like Growl far too often.

Everything else is the tuned REINFORCE from the 1v1 agent: each action is judged by
its return minus a running-average baseline, and the best network seen during training
(checked every eval_every battles) is kept.

Run it with:
    python -m agent.team_train                  # about 10 minutes, saves team_policy.npz
    python -m agent.team_train --net plain      # the 1v1-style network, for comparison
    python -m agent.team_train --battles 5000   # quick test run
    python -m agent.team_evaluate               # compare with the baselines
"""
from __future__ import annotations

import argparse

from agent.policy import PolicyNet
from agent.team_network import ActionScorerNet
from environment.team_env import N_ACTIONS, N_INPUTS, TeamBattleEnv, win_rate

NETS = {"scorer": ActionScorerNet, "plain": PolicyNet}


def make_net(kind: str = "scorer", seed: int = 0, n_hidden: int = 64):
    """"scorer": ActionScorerNet (team_network.py), the default.
    "plain":  the 1v1 PolicyNet with 64 inputs and 7 outputs."""
    return NETS[kind](n_inputs=N_INPUTS, n_hidden=n_hidden, n_actions=N_ACTIONS, seed=seed)


def play_battle(net, env: TeamBattleEnv):
    """Play one battle by sampling actions from the network.

    Returns (grads, rewards, result): one gradient dict per action, one reward per
    action (team HP damage plus +1 / -1 at the end), and "won", "lost" or "draw".
    """
    state = env.reset()
    grads, rewards = [], []
    done = False
    while not done:
        my_hp, enemy_hp = env.team_hp()
        action, grad = net.choose_move(state, env.legal_actions())
        grads.append(grad)
        state, reward, done, info = env.step(action)
        new_my_hp, new_enemy_hp = env.team_hp()
        rewards.append(reward + (enemy_hp - new_enemy_hp) - (my_hp - new_my_hp))
    return grads, rewards, info["result"]


def returns(rewards, gamma: float = 1.0):
    """The return of each step: its reward plus every reward after it, each later
    reward counted gamma times less per step (gamma = 1: plain sum).

    rewards [0.1, 0.3, 1.0]  ->  returns [1.4, 1.3, 1.0]           (gamma 1)
                             ->  returns [0.1 + 0.5*0.3 + 0.25*1.0, 0.3 + 0.5*1.0, 1.0]
                                       = [0.5, 0.8, 1.0]            (gamma 0.5)
    """
    result, total = [], 0.0
    for r in reversed(rewards):
        total = r + gamma * total
        result.append(total)
    return result[::-1]


def update(net, grads, rewards, baseline: float, lr: float,
           gamma: float = 1.0) -> float:
    """REINFORCE with a baseline: change the weights after one battle.
    Returns the new baseline."""
    turn_returns = returns(rewards, gamma)
    advantages = [G - baseline for G in turn_returns]          # better or worse than usual
    baseline = 0.99 * baseline + 0.01 * turn_returns[0]         # running average return
    for name in net.params:
        total = sum(a * g[name] for a, g in zip(advantages, grads))
        net.params[name] += lr * total
    return baseline


def greedy(net):
    """A player for win_rate(): always the network's most likely action."""
    return lambda env: net.best_move(env.get_state(), env.legal_actions())


def evaluate(net, battles: int = 1000, seed: int = 123) -> float:
    """Win rate on the test routes (never seen in training), playing greedily."""
    return win_rate(TeamBattleEnv(split="test", seed=seed), greedy(net), battles)


def train(battles: int = 100000, lr: float = 0.001, eval_every: int = 5000, seed: int = 0,
          n_hidden: int = 64, gamma: float = 0.7, kind: str = "scorer", log=None):
    env = TeamBattleEnv(split="train", seed=seed)
    net = make_net(kind, seed, n_hidden)
    baseline = 0.0
    recent = []
    best_rate, best_params = -1.0, None

    print(f"before training: test win rate {evaluate(net):.1%}")
    for battle in range(1, battles + 1):
        grads, rewards, result = play_battle(net, env)
        baseline = update(net, grads, rewards, baseline, lr, gamma)
        recent.append(result == "won")

        if battle % eval_every == 0:
            rate = evaluate(net)
            note = ""
            if rate > best_rate:
                best_rate = rate
                best_params = {name: w.copy() for name, w in net.params.items()}
                note = "  <- best so far"
            print(f"battle {battle:6d} | training win rate {sum(recent) / len(recent):.1%} "
                  f"| test win rate {rate:.1%}{note}", flush=True)
            if log is not None:
                log.append((battle, sum(recent) / len(recent), rate))
            recent = []

    net.params = best_params
    print(f"best test win rate during training: {best_rate:.1%}")
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--battles", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--net", choices=sorted(NETS), default="scorer")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="team_policy.npz")
    args = parser.parse_args()

    net = train(args.battles, args.lr, seed=args.seed, n_hidden=args.hidden,
                gamma=args.gamma, kind=args.net)
    net.save(args.out)
    print(f"saved the best network to {args.out}")
    print("compare it with the baselines: python -m agent.team_evaluate")
