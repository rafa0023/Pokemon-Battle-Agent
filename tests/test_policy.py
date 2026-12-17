import numpy as np

from agent.policy import PolicyNet
from environment.simple_env import SimpleBattleEnv


def test_probabilities_and_masking():
    net = PolicyNet()
    legal = np.array([True, False, True, False])
    probs, hidden = net.forward(np.random.rand(46), legal)
    assert probs.shape == (4,) and hidden.shape == (64,)
    assert probs[1] == 0 and probs[3] == 0
    assert np.isclose(probs.sum(), 1.0)


def test_gradient_matches_numerical_estimate():
    """The hand-written gradient agrees with nudging each weight a tiny bit."""
    net = PolicyNet(seed=1)
    rng = np.random.default_rng(0)
    state, legal, move = rng.random(46), np.array([True, True, False, True]), 3
    probs, hidden = net.forward(state, legal)
    grad = net.gradient(state, hidden, probs, move)
    eps = 1e-6
    for name, idx in [("W1", (5, 7)), ("b1", (3,)), ("W2", (10, 3)), ("b2", (0,))]:
        old = net.params[name][idx]
        net.params[name][idx] = old + eps
        up = np.log(net.forward(state, legal)[0][move])
        net.params[name][idx] = old - eps
        down = np.log(net.forward(state, legal)[0][move])
        net.params[name][idx] = old
        assert np.isclose(grad[name][idx], (up - down) / (2 * eps), atol=1e-5)


def test_plays_full_battles_with_legal_moves():
    net = PolicyNet()
    env = SimpleBattleEnv(seed=0)
    for _ in range(20):
        state, done = env.reset(), False
        while not done:
            legal = env.legal_moves()
            move, grad = net.choose_move(state, legal)
            assert legal[move] and legal[net.best_move(state, legal)]
            assert all(grad[k].shape == net.params[k].shape for k in net.params)
            state, _, done, _ = env.step(move)


def test_save_and_load(tmp_path):
    a, b = PolicyNet(seed=0), PolicyNet(seed=1)
    a.save(tmp_path / "p.npz")
    b.load(tmp_path / "p.npz")
    assert all(np.array_equal(a.params[k], b.params[k]) for k in a.params)
