"""An action-scoring policy network for the 3v3 environment, in plain NumPy.

The 1v1 PolicyNet (policy.py) has one output per action slot, so it must learn
separately for slot 0, slot 1, slot 2 ... that "a strong, super-effective move is
good". In 3v3 that was the main weakness: it kept using status moves like Growl.

This network instead uses ONE small network to give every action a score, from the
battle state plus a few numbers describing that action:

    for each action a:   [state (64 numbers), features of a (10 numbers)]
                          --W1, b1-->  64 hidden (ReLU)  --w2-->  score of a
    softmax over the scores of the legal actions  -->  probabilities

    features of a move:    [1, 0, power, effectiveness, usable, score, 0, 0, 0, 0]
    features of a switch:  [0, 1, 0, 0, 0, 0, HP, is out now, attack, danger]

(all taken from the state, see environment/team_env.py). What it learns about one move
("high score is good, power 0 is usually bad") now applies to every move slot, and
what it learns about one switch applies to every team member.

It has the same methods as PolicyNet (forward, gradient, choose_move, best_move,
save, load), so the training loop doesn't change.
"""
from __future__ import annotations

import numpy as np

from environment.team_env import N_ACTIONS, N_INPUTS, N_MOVES, TEAM_SIZE

N_FEATURES = 10
MOVES_AT, TEAM_AT = 34, 50        # where the move and team numbers start in the state


def action_features(state):
    """A (7, 10) array: one row of numbers describing each action."""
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
        """state + legal (7 True/False) -> (probabilities, cache for gradient()).

        Each row of X is the input for one action: the state followed by its features.
        """
        p = self.params
        X = np.hstack([np.tile(state, (self.n_actions, 1)), action_features(state)])
        hidden = np.maximum(0, X @ p["W1"] + p["b1"])          # (7, 64), one row per action
        scores = np.where(legal, hidden @ p["w2"], -np.inf)     # one score per action
        exp = np.exp(scores - scores[legal].max())
        return exp / exp.sum(), (X, hidden)

    def gradient(self, state, cache, probs, action):
        """Gradient of log(probability of `action`) for every weight (backpropagation).

        Same first step as PolicyNet: d log prob / d scores = one_hot(action) - probs.
        Then each action's score goes back through the shared weights, and the
        contributions of the 7 actions are added up.
        """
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
        """Sample an action. Returns (action, gradient for that action)."""
        probs, cache = self.forward(state, legal)
        action = int(self.rng.choice(len(probs), p=probs))
        return action, self.gradient(state, cache, probs, action)

    def best_move(self, state, legal) -> int:
        """The most likely action (no randomness), for evaluation."""
        probs, _ = self.forward(state, legal)
        return int(np.argmax(probs))

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        with np.load(path) as f:
            self.params = {k: f[k] for k in self.params}
