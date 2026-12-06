import networkx as nx
import numpy as np
import pytest

from scalable_routing.baselines import dijkstra_policy, make_random_policy
from scalable_routing.config import load_config
from scalable_routing.env import RoutingEnv
from scalable_routing.evaluation import evaluate, make_scenarios, summarize
from scalable_routing.graph import make_graph


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("n", [10, 20, 50])
def test_graph_connected_with_expected_degree(cfg, n):
    g = cfg["graph"]
    G = make_graph(n, g["avg_degree"], g["delay_min"], g["delay_max"], g["seed"])
    assert nx.is_connected(G)
    assert abs(2 * G.number_of_edges() / n - g["avg_degree"]) < 0.5
    assert all(g["delay_min"] <= d["base"] <= g["delay_max"] for _, _, d in G.edges(data=True))


def test_obs_shape_and_mask(cfg):
    env = RoutingEnv(cfg, 10)
    obs, info = env.reset(seed=0)
    assert obs.shape == (40,) and obs.dtype == np.float32
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    assert np.array_equal(info["action_mask"], env.adj[env.cur])
    assert info["action_mask"].sum() >= 1


def test_invalid_action_wastes_a_step(cfg):
    env = RoutingEnv(cfg, 10)
    env.reset(seed=0, options={"src": 0, "dst": 5, "load_seed": 1})
    invalid = int(np.flatnonzero(~env.adj[0])[0])  # a non-neighbour (self included)
    _, r, term, _, info = env.step(invalid)
    assert env.cur == 0 and info["invalid"] and r == -env.invalid_delay
    assert info["n_invalid"] == 1 and not term


def test_scenario_is_reproducible_and_independent_of_actions(cfg):
    env1, env2 = RoutingEnv(cfg, 10), RoutingEnv(cfg, 10)
    opt = {"src": 0, "dst": 5, "load_seed": 42}
    env1.reset(options=opt)
    env2.reset(options=opt)
    assert np.allclose(env1.rho, env2.rho)
    valid = int(np.flatnonzero(env1.adj[0])[0])
    invalid = int(np.flatnonzero(~env2.adj[0])[0])
    env1.step(valid)
    env2.step(invalid)  # different action, same background load trajectory
    assert np.allclose(env1.rho, env2.rho)


def test_hop_limit_truncates(cfg):
    env = RoutingEnv(cfg, 10)
    env.reset(options={"src": 0, "dst": 5, "load_seed": 0})
    invalid = int(np.flatnonzero(~env.adj[0])[0])
    for i in range(env.max_hops):
        _, _, term, trunc, info = env.step(invalid)
    assert trunc and not term and not info["delivered"]


def test_dijkstra_delivers_and_beats_random(cfg):
    env = RoutingEnv(cfg, 10)
    sc = make_scenarios(10, 30, seed=7)
    ref = evaluate(env, dijkstra_policy, sc)
    rnd = evaluate(env, make_random_policy(0), sc)
    s_ref, s_rnd = summarize(ref), summarize(rnd, ref)
    assert s_ref["delivery_rate"] == 1.0
    assert s_ref["invalid_rate"] == 0.0
    assert s_rnd["gap_pct"] > 20.0  # random is clearly worse than the oracle


def test_scenarios_fixed_by_seed():
    assert make_scenarios(10, 5, 3) == make_scenarios(10, 5, 3)
    assert make_scenarios(10, 5, 3) != make_scenarios(10, 5, 4)
