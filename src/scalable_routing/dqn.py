"""Vanilla per-node-output DQN used as the V0 reference agent."""

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class QNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: list[int] | tuple[int, ...]):
        super().__init__()
        dims = [in_dim, *hidden, out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer with uniform sampling."""

    def __init__(self, capacity: int, obs_dim: int, seed: int):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self._items = deque(maxlen=self.capacity)
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminal):
        next_state_arr = None if next_state is None else np.asarray(next_state, dtype=np.float32)
        self._items.append(
            (
                np.asarray(state, dtype=np.float32).copy(),
                int(action),
                float(reward),
                next_state_arr.copy() if next_state_arr is not None else None,
                bool(terminal),
            )
        )

    def __len__(self):
        return len(self._items)

    def sample(self, batch_size: int):
        indices = self.rng.choice(len(self._items), size=batch_size, replace=False)
        rows = [self._items[int(i)] for i in indices]
        states = torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.float32)
        actions = torch.as_tensor([r[1] for r in rows], dtype=torch.int64)
        rewards = torch.as_tensor([r[2] for r in rows], dtype=torch.float32)
        next_states = np.zeros((len(rows), self.obs_dim), dtype=np.float32)
        nonterminal = np.asarray([not r[4] for r in rows], dtype=bool)
        for i, row in enumerate(rows):
            if not row[4] and row[3] is not None:
                next_states[i] = row[3]
            else:
                nonterminal[i] = False
        return (
            states,
            actions,
            rewards,
            torch.as_tensor(next_states),
            torch.as_tensor(nonterminal, dtype=torch.bool),
        )


class DQNAgent:
    """One shared Q-network; no action mask is applied anywhere in V0."""

    def __init__(self, obs_dim: int, n_actions: int, cfg: dict, seed: int):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_actions = int(n_actions)
        self.gamma = float(cfg["gamma"])
        self.grad_clip = float(cfg["grad_clip"])
        hidden = cfg["hidden"]
        if isinstance(hidden, int):
            hidden = [hidden, hidden]
        self.q = QNet(obs_dim, self.n_actions, hidden)
        self.target = QNet(obs_dim, self.n_actions, hidden)
        self.sync_target()
        self.opt = torch.optim.RMSprop(self.q.parameters(), lr=float(cfg["lr"]))

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.q.parameters())

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    def act_batch(self, observations, epsilon: float) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        with torch.no_grad():
            greedy = self.q(torch.as_tensor(observations)).argmax(dim=1).cpu().numpy()
        explore = self.rng.random(len(observations)) < epsilon
        greedy[explore] = self.rng.integers(0, self.n_actions, size=int(explore.sum()))
        return greedy.astype(np.int64)

    def greedy_batch(self, observations) -> np.ndarray:
        with torch.no_grad():
            return (
                self.q(torch.as_tensor(np.asarray(observations), dtype=torch.float32))
                .argmax(dim=1)
                .cpu()
                .numpy()
            )

    def compute_targets(self, rewards, next_states, nonterminal):
        targets = rewards.clone()
        if nonterminal.any():
            with torch.no_grad():
                targets[nonterminal] += self.gamma * self.target(next_states[nonterminal]).max(dim=1).values
        return targets

    def update(self, batch) -> float:
        states, actions, rewards, next_states, nonterminal = batch
        estimates = self.q(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(rewards, next_states, nonterminal)
        loss = F.smooth_l1_loss(estimates, targets)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        return float(loss.detach())
