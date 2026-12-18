"""Train the policy network for 3 vs 3 battles with switching (environment/team_env.py)."""
from __future__ import annotations

from agent.policy import PolicyNet
from agent.team_network import ActionScorerNet
from environment.team_env import N_ACTIONS, N_INPUTS, TeamBattleEnv, win_rate

NETS = {"scorer": ActionScorerNet, "plain": PolicyNet}

# create net network with random weigths
def make_net(kind: str = "scorer", seed: int = 0, n_hidden: int = 64):
    return NETS[kind](n_inputs=N_INPUTS, n_hidden=n_hidden, n_actions=N_ACTIONS, seed=seed)

# returns rewards for a battle
def play_battle(net, env: TeamBattleEnv):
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

# caculates how well a battle went after each turn 
def returns(rewards, gamma: float = 1.0):
    result, total = [], 0.0
    for r in reversed(rewards):
        total = r + gamma * total
        result.append(total)
    return result[::-1]

# update weights
def update(net, grads, rewards, baseline: float, lr: float, gamma: float = 1.0) -> float:
    turn_returns = returns(rewards, gamma)
    advantages = [G - baseline for G in turn_returns]          # better or worse than usual
    baseline = 0.99 * baseline + 0.01 * turn_returns[0]         # running average return
    for name in net.params:
        total = sum(a * g[name] for a, g in zip(advantages, grads))
        net.params[name] += lr * total
    return baseline


def greedy(net):
    return lambda env: net.best_move(env.get_state(), env.legal_actions())


def evaluate(net, battles: int = 1000, seed: int = 123) -> float:
    return win_rate(TeamBattleEnv(split="test", seed=seed), greedy(net), battles)

#training loop 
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
    BATTLES = 100000
    LR = 0.001
    GAMMA = 0.7
    HIDDEN = 64
    SEED = 0
    NET = "scorer"          
    OUT = "team_policy.npz"

    net = train(BATTLES, LR, seed=SEED, n_hidden=HIDDEN, gamma=GAMMA, kind=NET)
    net.save(OUT)
    print(f"saved the best network to {OUT}")
    print("compare it with the baselines: python -m agent.team_evaluate")