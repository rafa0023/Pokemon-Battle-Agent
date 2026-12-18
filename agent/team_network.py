from __future__ import annotations

import numpy as np

from environment.team_env import N_ACTIONS, N_INPUTS, N_MOVES, TEAM_SIZE

N_FEATURES = 10
MOVES_AT, TEAM_AT = 34, 50        # where the move and team numbers start in the state


def action_features(state):
    f = np.zeros((N_ACTIONS, N_FEATURES))
    for k in range(N_MOVES):
        f[k, 0] = 1.0
        f[k, 2:6] = state[MOVES_AT + 4 * k: MOVES_AT + 4 * k + 4]
    for k in range(TEAM_SIZE):
        f[N_MOVES + k, 1] = 1.0
        f[N_MOVES + k, 6:10] = state[TEAM_AT + 4 * k: TEAM_AT + 4 * k + 4]
    return f


class ActionScorerNet:
    def __init__(self, n_inputs: int = N_INPUTS, n_hidden: int = 64,
                 n_actions: int = N_ACTIONS, seed: int = 0):
        rng = np.random.default_rng(seed)
        n = n_inputs + N_FEATURES
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(n), (n, n_hidden)),
            "b1": np.zeros(n_hidden),
            "w2": rng.normal(0, 1 / np.sqrt(n_hidden), n_hidden),
        }
        self.n_actions = n_actions
        self.rng = rng

    def forward(self, state, legal):
        p = self.params
        X = np.hstack([np.tile(state, (self.n_actions, 1)), action_features(state)])
        hidden = np.maximum(0, X @ p["W1"] + p["b1"])          # (7, 64), one row per action
        scores = np.where(legal, hidden @ p["w2"], -np.inf)     # one score per action
        exp = np.exp(scores - scores[legal].max())
        return exp / exp.sum(), (X, hidden)

    def gradient(self, state, cache, probs, action):
        X, hidden = cache
        d_scores = -probs.copy()
        d_scores[action] += 1.0
        d_hidden = np.outer(d_scores, self.params["w2"]) * (hidden > 0)   # (7, 64)
        return {
            "W1": X.T @ d_hidden,
            "b1": d_hidden.sum(axis=0),
            "w2": hidden.T @ d_scores,
        }

    def choose_move(self, state, legal):
        probs, cache = self.forward(state, legal)
        action = int(self.rng.choice(len(probs), p=probs))
        return action, self.gradient(state, cache, probs, action)

    def best_move(self, state, legal) -> int:
        probs, _ = self.forward(state, legal)
        return int(np.argmax(probs))

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        with np.load(path) as f:
            self.params = {k: f[k] for k in self.params}
