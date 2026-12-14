import numpy as np
import torch

from agent.policy import PolicyNet, best_move, choose_move, move_distribution
from pbrl.simple_env import SimpleBattleEnv


def test_output_shape():
    net = PolicyNet()
    assert net(torch.zeros(46)).shape == (4,)
    assert net(torch.zeros(8, 46)).shape == (8, 4)   # also works on a batch


def test_illegal_moves_get_zero_probability():
    net = PolicyNet()
    legal = np.array([True, False, True, False])
    probs = move_distribution(net, np.random.rand(46).astype(np.float32), legal).probs
    assert probs[1] == 0 and probs[3] == 0
    assert torch.isclose(probs.sum(), torch.tensor(1.0))


def test_plays_full_battles_with_legal_moves():
    torch.manual_seed(0)
    net = PolicyNet()
    env = SimpleBattleEnv(seed=0)
    for _ in range(20):
        state, done = env.reset(), False
        while not done:
            legal = env.legal_moves()
            move, log_prob = choose_move(net, state, legal)
            assert legal[move] and log_prob.requires_grad   # gradient flows for training
            assert legal[best_move(net, state, legal)]
            state, _, done, _ = env.step(move)
