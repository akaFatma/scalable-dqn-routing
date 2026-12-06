"""Reference routing policy for the baseline experiment."""

import networkx as nx


def dijkstra_action(env, observation) -> int:
    """Take the first hop on the static link-latency shortest path."""
    current = int(observation[: env.n].argmax())
    destination = int(observation[env.n : 2 * env.n].argmax())
    path = nx.dijkstra_path(env.graph, current, destination, weight="latency")
    return int(path[1])
