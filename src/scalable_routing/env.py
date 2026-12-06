"""Hop-by-hop routing environment (version 0).

Episode = one "tagged" packet routed from src to dst, one hop per step.
The rest of the traffic is a background load rho_e in [0, rho_max] on each link,
generated externally: it evolves by one tick per hop, whatever the agent does.

MDP
  state  : [one-hot current node | one-hot destination | adjacency row of current node |
            load of the links leaving the current node (0 for non-neighbours)]   -> size 4N
  action : next node, in {0..N-1} (N outputs). Non-neighbours are invalid.
  reward : -delay of the hop, delay = base_e * (1 + rho_e)   (deterministic given the load)
           an invalid action wastes a step: the packet stays and pays `invalid_delay`.
  end    : terminated when dst is reached; truncated after max_hops (safeguard only).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .graph import make_graph


class RoutingEnv(gym.Env):
    def __init__(self, cfg: dict, n_nodes: int):
        super().__init__()
        g, ld, ev = cfg["graph"], cfg["load"], cfg["env"]
        self.n = n_nodes
        self.G = make_graph(n_nodes, g["avg_degree"], g["delay_min"], g["delay_max"], g["seed"])

        self.edges = list(self.G.edges())
        self.n_edges = len(self.edges)
        self.adj = np.zeros((n_nodes, n_nodes), dtype=bool)
        self.eidx = -np.ones((n_nodes, n_nodes), dtype=np.int64)  # edge id of (u, v), -1 if none
        for k, (u, v) in enumerate(self.edges):
            self.adj[u, v] = self.adj[v, u] = True
            self.eidx[u, v] = self.eidx[v, u] = k
        self.base = np.array([self.G[u][v]["base"] for u, v in self.edges])

        # per-link long-run mean load (fixed for a given graph)
        mu_rng = np.random.default_rng(g["seed"] + 1)
        self.mu = mu_rng.uniform(ld["mu_min"], ld["mu_max"], size=self.n_edges)
        self.mean_reversion = ld["mean_reversion"]
        self.noise_std = ld["noise_std"]
        self.peak_prob = ld["peak_prob"]
        self.peak_height = ld["peak_height"]
        self.rho_max = ld["rho_max"]

        self.max_hops = int(ev["max_hops_factor"] * n_nodes)
        max_hop_delay = g["delay_max"] * (1.0 + self.rho_max)
        self.invalid_delay = ev["invalid_delay_factor"] * max_hop_delay

        self.observation_space = spaces.Box(0.0, 1.0, shape=(4 * n_nodes,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_nodes)

        self.cur = self.dst = self.hops = self.n_invalid = 0
        self.total_delay = 0.0
        self.rho = np.zeros(self.n_edges)
        self._load_rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ helpers
    def edge_delay(self, u: int, v: int) -> float:
        k = self.eidx[u, v]
        return float(self.base[k] * (1.0 + self.rho[k]))

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions (neighbours of the current node)."""
        return self.adj[self.cur].copy()

    def _obs(self) -> np.ndarray:
        n = self.n
        o = np.zeros(4 * n, dtype=np.float32)
        o[self.cur] = 1.0
        o[n + self.dst] = 1.0
        nbrs = self.adj[self.cur]
        o[2 * n : 3 * n] = nbrs
        load = np.zeros(n, dtype=np.float32)
        load[nbrs] = self.rho[self.eidx[self.cur, nbrs]] / self.rho_max
        o[3 * n :] = load
        return o

    def _tick(self):
        """One step of the background traffic. Same random draws every tick, whatever the agent does."""
        rng = self._load_rng
        noise = rng.normal(0.0, self.noise_std, size=self.n_edges)
        peaks = (rng.random(self.n_edges) < self.peak_prob) * self.peak_height
        self.rho = np.clip(
            self.rho + self.mean_reversion * (self.mu - self.rho) + noise + peaks,
            0.0,
            self.rho_max,
        )

    def _info(self, **extra) -> dict:
        info = {
            "action_mask": self.action_masks(),
            "latency": self.total_delay,
            "hops": self.hops,
            "n_invalid": self.n_invalid,
            "delivered": self.cur == self.dst,
        }
        info.update(extra)
        return info

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        """options = {"src", "dst", "load_seed"} fixes a scenario (used for evaluation)."""
        super().reset(seed=seed)
        options = options or {}
        if "src" in options and "dst" in options:
            src, dst = int(options["src"]), int(options["dst"])
        else:
            src, dst = (int(x) for x in self.np_random.choice(self.n, size=2, replace=False))
        load_seed = options.get("load_seed")
        if load_seed is None:
            load_seed = int(self.np_random.integers(0, 2**31 - 1))

        self._load_rng = np.random.default_rng(load_seed)
        self.rho = np.clip(
            self.mu + 0.1 * self._load_rng.normal(size=self.n_edges), 0.0, self.rho_max
        )
        self.cur, self.dst = src, dst
        self.hops = 0
        self.n_invalid = 0
        self.total_delay = 0.0
        return self._obs(), self._info()

    def step(self, action):
        a = int(action)
        self.hops += 1
        invalid = not self.adj[self.cur, a]
        if invalid:
            delay = self.invalid_delay
            self.n_invalid += 1
        else:
            delay = self.edge_delay(self.cur, a)  # computed with the load the agent observed
            self.cur = a
        self._tick()
        self.total_delay += delay

        terminated = self.cur == self.dst
        truncated = (not terminated) and self.hops >= self.max_hops
        return self._obs(), -delay, terminated, truncated, self._info(delay=delay, invalid=invalid)
