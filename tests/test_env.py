import networkx as nx
import numpy as np
import pytest

from scalable_routing.config import load_config
from scalable_routing.env import RoutingEnv
from scalable_routing.graph import make_graph


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("n_nodes", [10, 20, 50])
def test_fixed_watts_strogatz_graph_is_connected_and_reproducible(cfg, n_nodes):
    first = make_graph(n_nodes, cfg)
    second = make_graph(n_nodes, cfg)
    assert nx.is_connected(first)
    assert set(first.edges) == set(second.edges)
    assert all(1 <= d["latency"] <= 5 for _, _, d in first.edges(data=True))
    assert all(first[u][v]["latency"] == second[u][v]["latency"] for u, v in first.edges)


def test_observation_uses_3n_plus_2_and_minus_one_for_non_neighbors(cfg):
    env = RoutingEnv(cfg, 10)
    decisions, _ = env.reset(seed=5, load=0.0)
    assert decisions == []
    env._new_packet(0, 1)
    obs = env._observation(env._packets[0])
    assert obs.shape == (32,)
    row = obs[20:30]
    assert np.all(row[list(set(range(10)) - set(env.neighbors[0]))] == -1.0)
    assert np.all(row[list(env.neighbors[0])] == 0.0)
    assert obs[-2:].tolist() == [0.0, 0.0]


def test_invalid_action_is_held_for_one_slot_and_penalized(cfg):
    env = RoutingEnv(cfg, 10)
    env.reset(seed=3, load=0.0)
    env._new_packet(0, 1)
    packet = env._packets[0]
    obs = env._observation(packet)
    env._decisions = [{"packet_id": 0, "observation": obs}]
    invalid = next(i for i in range(10) if i not in env.neighbors[0])
    decisions, transitions, info = env.step({0: invalid})
    assert len(decisions) == 1 and decisions[0]["packet_id"] == 0
    assert transitions[0]["reward"] == pytest.approx(-2 / 320)
    assert transitions[0]["elapsed_slots"] == 1
    assert info["invalid_actions"] == 1
    assert decisions[0]["observation"][-1] == pytest.approx(1 / 320)


def test_valid_hop_completes_on_arrival_with_elapsed_slot_reward(cfg):
    env = RoutingEnv(cfg, 10)
    env.reset(seed=7, load=0.0)
    dst = env.neighbors[0][0]
    env._new_packet(0, dst)
    env._decisions = [{"packet_id": 0, "observation": env._observation(env._packets[0])}]
    latency = env.latency[(0, dst)]
    _, transitions, info = env.step({0: dst})
    while not transitions:
        _, transitions, info = env.step({})
    assert transitions[0]["terminal"]
    assert transitions[0]["elapsed_slots"] == latency
    assert transitions[0]["reward"] == pytest.approx(-latency / 320)
    assert info["delivered"] == 1


def test_full_link_buffer_tail_drops_later_packet(cfg):
    short_cfg = {**cfg, "links": {**cfg["links"], "buffer": 1}}
    env = RoutingEnv(short_cfg, 10)
    env.reset(seed=8, load=0.0)
    neighbor = env.neighbors[0][0]
    for _ in range(2):
        env._new_packet(0, 9)
    env._decisions = [
        {"packet_id": pid, "observation": env._observation(packet)}
        for pid, packet in sorted(env._packets.items())
    ]
    _, transitions, info = env.step({0: neighbor, 1: neighbor})
    dropped = [transition for transition in transitions if transition["drop_reason"] == "buffer"]
    assert len(dropped) == 1
    assert dropped[0]["terminal"]
    assert dropped[0]["reward"] == pytest.approx(-1.0)
    assert info["drops"]["buffer"] == 1


def test_episode_truncation_discards_unfinished_transitions(cfg):
    short_cfg = {**cfg, "episode": {**cfg["episode"], "length": 1}}
    env = RoutingEnv(short_cfg, 10)
    env.reset(seed=2, load=0.0)
    env._new_packet(0, 1)
    env._decisions = [{"packet_id": 0, "observation": env._observation(env._packets[0])}]
    _, transitions, info = env.step({0: next(iter(env.neighbors[0]))})
    assert info["episode_done"]
    assert transitions == []
