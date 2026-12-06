"""Deterministic network and link-delay construction for baseline V0."""

import networkx as nx
import numpy as np


def make_graph(n_nodes: int, cfg: dict):
    """Build the connected Watts–Strogatz topology and assign undirected delays.

    The same topology seed is used at every size. Link delays are sampled once per
    undirected edge; both directed queues therefore share the same latency.
    """
    if n_nodes < 5:
        raise ValueError("Watts–Strogatz k=4 requires at least five nodes")
    topo, links = cfg["topology"], cfg["links"]
    graph = nx.connected_watts_strogatz_graph(
        n_nodes, topo["k"], topo["p"], seed=topo["seed"]
    )
    rng = np.random.default_rng(links["seed"])
    low, high = links["latency_range"]
    for u, v in sorted(graph.edges()):
        graph[u][v]["latency"] = int(rng.integers(low, high + 1))
    return graph


def mean_shortest_path_hops(graph) -> float:
    """Mean hop count over every ordered pair, using latency-weighted paths."""
    hops = dict(nx.all_pairs_dijkstra_path(graph, weight="latency"))
    n = graph.number_of_nodes()
    return float(
        np.mean(
            [len(hops[u][v]) - 1 for u in range(n) for v in range(n) if u != v]
        )
    )
