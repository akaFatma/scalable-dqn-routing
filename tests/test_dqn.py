import pytest

torch = pytest.importorskip("torch")

from scalable_routing.config import load_config
from scalable_routing.dqn import DQNAgent, ReplayBuffer


def _agent(use_mask):
    return DQNAgent(8, 3, load_config()["dqn"], use_mask=use_mask, seed=0)


def test_masked_target_ignores_invalid_actions():
    big = torch.tensor([[100.0, 1.0, 2.0]])
    r, d = torch.tensor([-1.0]), torch.tensor([0.0])
    mask = torch.tensor([[False, True, True]])  # action 0 invalid in s'
    for use_mask, expected_max in [(True, 2.0), (False, 100.0)]:
        agent = _agent(use_mask)
        agent.target = lambda x, big=big: big
        y = agent.compute_targets(r, torch.zeros(1, 8), d, mask)
        assert float(y) == pytest.approx(-1.0 + agent.gamma * expected_max)


def test_terminal_state_does_not_bootstrap():
    agent = _agent(True)
    agent.target = lambda x: torch.tensor([[5.0, 5.0, 5.0]])
    y = agent.compute_targets(
        torch.tensor([-2.0]),
        torch.zeros(1, 8),
        torch.tensor([1.0]),
        torch.ones(1, 3, dtype=torch.bool),
    )
    assert float(y) == pytest.approx(-2.0)


def test_masked_act_never_picks_invalid_even_when_exploring():
    agent = _agent(True)
    mask = torch.tensor([True, False, True]).numpy()
    obs = torch.zeros(8).numpy()
    for eps in (0.0, 1.0):
        assert all(agent.act(obs, mask, eps) in (0, 2) for _ in range(200))


def test_replay_buffer_stores_next_mask():
    buf = ReplayBuffer(4, 8, 3)
    import numpy as np

    buf.add(np.zeros(8), 1, -1.0, np.ones(8), 0.0, np.array([True, False, True]))
    assert len(buf) == 1 and buf.m2[0].tolist() == [True, False, True]
