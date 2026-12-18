from __future__ import annotations

import numpy as np

from environment.simple_env import SimpleBattleEnv, win_rate


class PolicyNet:
    def __init__(self, n_inputs: int = 46, n_hidden: int = 64, n_actions: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        # Small random starting weights 
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(n_inputs), (n_inputs, n_hidden)),
            "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_actions)),
            "b2": np.zeros(n_actions),
        }
        self.rng = rng

    def forward(self, state, legal):
        p = self.params
        hidden = np.maximum(0, state @ p["W1"] + p["b1"])   # ReLU: negatives become 0
        scores = hidden @ p["W2"] + p["b2"]                  # one score per move
        scores = np.where(legal, scores, -np.inf)            # block illegal moves
        exp = np.exp(scores - scores[legal].max())           # softmax (minus max avoids overflow)
        probs = exp / exp.sum()
        return probs, hidden

    def gradient(self, state, hidden, probs, move):
    
        p = self.params
        d_scores = -probs.copy()            # softmax + log: d log(prob[move]) / d scores
        d_scores[move] += 1.0               #   = one_hot(move) - probs
        d_hidden = p["W2"] @ d_scores       # back through the second layer
        d_hidden[hidden <= 0] = 0.0         # back through ReLU (no gradient where it was 0)
        return {
            "W1": np.outer(state, d_hidden),
            "b1": d_hidden,
            "W2": np.outer(hidden, d_scores),
            "b2": d_scores,
        }

    def choose_move(self, state, legal):
        probs, hidden = self.forward(state, legal)
        move = int(self.rng.choice(len(probs), p=probs))
        return move, self.gradient(state, hidden, probs, move)

    def best_move(self, state, legal) -> int:
        probs, _ = self.forward(state, legal)
        return int(np.argmax(probs))

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        with np.load(path) as f:
            self.params = {k: f[k] for k in self.params}


if __name__ == "__main__":
    net = PolicyNet(seed=0)
    print(f"PolicyNet has {sum(w.size for w in net.params.values())} weights\n")

    # Play one battle and show what the network thinks each turn.
    env = SimpleBattleEnv(seed=1)
    state = env.reset()
    print(env.description)
    done = False
    while not done:
        legal = env.legal_moves()
        probs, _ = net.forward(state, legal)
        move, _ = net.choose_move(state, legal)
        print(env.render())
        shown = ", ".join(f"{n} {p:.2f}" for n, p in zip(env.move_names(), probs))
        print(f"   probabilities: {shown} -> picks slot {move} ({env.move_names()[move]})")
        state, reward, done, info = env.step(move)
    print(f"result: {info['result']} (reward {reward:+.0f})\n")

    # Score the untrained network the same way the baselines are scored.
    test_env = SimpleBattleEnv(split="test", seed=0)
    rate = win_rate(test_env, lambda e: net.best_move(e.get_state(), e.legal_moves()), 1000)
    print(f"untrained network, test routes: {rate:.1%} "
          f"(random 42.4%, strongest move 55.4%)")
