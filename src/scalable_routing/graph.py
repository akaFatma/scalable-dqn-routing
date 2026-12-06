import networkx as nx
import numpy as np


def make_graph(n_nodes: int, avg_degree: float, delay_min: float, delay_max: float, seed: int):
    """Connected random graph with ~avg_degree neighbours per node.

    Built as a random spanning tree (guarantees connectivity) plus random extra edges.
    Each edge gets a base delay ~ Uniform(delay_min, delay_max) in G[u][v]["base"].
    Same (n_nodes, seed) -> same graph.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_nodes)
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for i in range(1, n_nodes):
        j = int(rng.integers(0, i))
        G.add_edge(int(perm[i]), int(perm[j]))

    max_edges = n_nodes * (n_nodes - 1) // 2
    target = min(max(n_nodes - 1, round(n_nodes * avg_degree / 2)), max_edges)
    while G.number_of_edges() < target:
        u, v = (int(x) for x in rng.integers(0, n_nodes, size=2))
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)

    for u, v in G.edges():
        G[u][v]["base"] = float(rng.uniform(delay_min, delay_max))
    return G
