"""Reference policies. A policy is a function (env, obs, info) -> action."""

import networkx as nx
import numpy as np


def dijkstra_policy(env, obs=None, info=None) -> int:
    """Oracle: sees the whole graph and ALL current link loads, recomputes the shortest path
    at every hop and takes its first hop."""
    path = nx.dijkstra_path(env.G, env.cur, env.dst, weight=lambda u, v, d: env.edge_delay(u, v))
    return int(path[1])


def make_random_policy(seed: int = 0):
    """Uniform among the valid neighbours (lower bound)."""
    rng = np.random.default_rng(seed)

    def policy(env, obs=None, info=None) -> int:
        return int(rng.choice(np.flatnonzero(env.adj[env.cur])))

    return policy
