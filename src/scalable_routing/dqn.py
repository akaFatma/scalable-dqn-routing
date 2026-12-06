"""Vanilla DQN (replay buffer + target network), with optional action masking.

use_mask=False : baseline. All N outputs compete, invalid actions are chosen and punished by the env.
use_mask=True  : invalid Q-values are replaced by NEG
                 - when acting (greedy AND random exploration),
                 - in the target max over a' (needs the mask of s', stored in the replay buffer).
We use a big negative number (not -inf, not a 0/1 multiplication): with negative rewards a
masked action multiplied by 0 would look better than every valid one.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NEG = -1e9


class QNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Uniform replay. Stores the mask of the NEXT state (needed for the masked target)."""

    def __init__(self, capacity: int, obs_dim: int, n_actions: int):
        self.capacity = capacity
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.m2 = np.zeros((capacity, n_actions), dtype=bool)
        self.pos = 0
        self.size = 0

    def add(self, s, a, r, s2, done, m2):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i], self.m2[i] = (
            s,
            a,
            r,
            s2,
            done,
            m2,
        )
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.s[idx]),
            torch.as_tensor(self.a[idx]),
            torch.as_tensor(self.r[idx]),
            torch.as_tensor(self.s2[idx]),
            torch.as_tensor(self.done[idx]),
            torch.as_tensor(self.m2[idx]),
        )


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict, use_mask: bool, seed: int):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.use_mask = use_mask
        self.gamma = cfg["gamma"]
        self.grad_clip = cfg["grad_clip"]
        self.q = QNet(obs_dim, n_actions, cfg["hidden"])
        self.target = QNet(obs_dim, n_actions, cfg["hidden"])
        self.sync_target()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.q.parameters())

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    # ------------------------------------------------------------------ acting
    def greedy(self, obs, mask) -> int:
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
            if self.use_mask:
                q = q.masked_fill(~torch.as_tensor(mask), NEG)
            return int(q.argmax())

    def act(self, obs, mask, eps: float) -> int:
        if self.rng.random() < eps:
            if self.use_mask:
                return int(self.rng.choice(np.flatnonzero(mask)))
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs, mask)

    def policy(self):
        """Greedy policy usable with evaluation.run_episode (env, obs, info) -> action."""

        def fn(env, obs, info):
            return self.greedy(obs, info["action_mask"])

        return fn

    # ------------------------------------------------------------------ learning
    def compute_targets(self, r, s2, done, m2):
        """y = r + gamma * max_{a' valid} Q_target(s', a') * (1 - done)."""
        with torch.no_grad():
            q2 = self.target(s2)
            if self.use_mask:
                q2 = q2.masked_fill(~m2, NEG)
            return r + self.gamma * (1.0 - done) * q2.max(dim=1).values

    def update(self, batch) -> float:
        s, a, r, s2, done, m2 = batch
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        y = self.compute_targets(r, s2, done, m2)
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        return float(loss)
