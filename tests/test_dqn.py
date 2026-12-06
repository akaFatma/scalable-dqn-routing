import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scalable_routing.config import load_config
from scalable_routing.dqn import DQNAgent, ReplayBuffer


def _agent():
    cfg = load_config()
    return DQNAgent(32, 10, {**cfg["training"], "hidden": cfg["agent"]["hidden"]}, seed=1)


def test_network_has_n_outputs_and_expected_parameter_count():
    agent = _agent()
    assert agent.q(torch.zeros(2, 32)).shape == (2, 10)
    assert agent.n_params == (32 * 128 + 128) + (128 * 128 + 128) + (128 * 10 + 10)


def test_unmasked_exploration_can_choose_any_node_action():
    agent = _agent()
    actions = agent.act_batch(np.zeros((1000, 32), dtype=np.float32), epsilon=1.0)
    assert set(actions) == set(range(10))


def test_replay_and_terminal_target_do_not_bootstrap():
    agent = _agent()
    buffer = ReplayBuffer(10, 32, seed=4)
    buffer.add(np.zeros(32), 2, -1.0, None, True)
    batch = buffer.sample(1)
    assert len(buffer) == 1
    target = agent.compute_targets(batch[2], batch[3], batch[4])
    assert float(target.item()) == pytest.approx(-1.0)


def test_nonterminal_target_uses_maximum_over_every_action():
    agent = _agent()
    agent.target = lambda states: torch.tensor([[8.0, 1.0, 2.0]])
    reward = torch.tensor([-1.0])
    target = agent.compute_targets(
        reward,
        torch.zeros(1, 4),
        torch.tensor([True]),
    )
    assert float(target.item()) == pytest.approx(-1.0 + agent.gamma * 8.0)
