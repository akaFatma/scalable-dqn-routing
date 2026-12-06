"""Slot-based packet-routing simulator used by the baseline DQN.

The simulator has no dependency on the learning agent. ``reset`` and ``step``
exchange batches of packet decisions and completed one-decision transitions.
"""

from collections import defaultdict, deque

import numpy as np

from .graph import make_graph, mean_shortest_path_hops


class RoutingEnv:
    """One episode of exogenous MMPP traffic on a fixed network."""

    def __init__(self, cfg: dict, n_nodes: int):
        self.cfg = cfg
        self.n = int(n_nodes)
        self.graph = self.G = make_graph(self.n, cfg)
        self.neighbors = [tuple(sorted(self.graph.neighbors(u))) for u in range(self.n)]
        self.latency = {}
        for u, v in self.graph.edges:
            delay = int(self.graph[u][v]["latency"])
            self.latency[(u, v)] = delay
            self.latency[(v, u)] = delay
        self.directed_edges = [(u, v) for u in range(self.n) for v in self.neighbors[u]]
        self.queues = {edge: deque() for edge in self.directed_edges}
        self.buffer_size = int(cfg["links"]["buffer"])
        self.capacity = int(cfg["links"]["capacity"])
        self.episode_length = int(cfg["episode"]["length"])
        self.ttl = int(cfg["episode"]["ttl"])
        self.max_lifetime = int(cfg["episode"]["max_lifetime"])
        self.reward_scale = float(cfg["reward"]["scale"])
        self.drop_penalty = float(cfg["reward"]["drop_penalty"])
        self.invalid_alpha = float(cfg["reward"]["invalid_alpha"])
        self.hbar = mean_shortest_path_hops(self.graph)
        self.load = None
        self._next_packet_id = 0
        self._packets = {}
        self._arrivals = defaultdict(list)
        self._decisions = []
        self._transitions = []
        self.time = 0
        self.generated = 0
        self.delivered = 0
        self.drops = defaultdict(int)
        self.invalid_actions = 0
        self.decision_count = 0
        self.measured_generated = 0
        self.measured_decisions = 0
        self.measured_invalid = 0
        self.delivery_times = []
        self.measured_drops = defaultdict(int)
        self.warmup = 0
        self.drain = False

    def _mean_arrival_rate(self, rho: float) -> float:
        """Convert shortest-path offered utilization to mean packets per slot."""
        directed_links = len(self.directed_edges)
        return float(rho * directed_links * self.capacity / self.hbar)

    def _observation(self, packet: dict) -> np.ndarray:
        obs = np.zeros(3 * self.n + 2, dtype=np.float32)
        obs[packet["node"]] = 1.0
        obs[self.n + packet["dst"]] = 1.0
        row = obs[2 * self.n : 3 * self.n]
        row.fill(-1.0)
        for v in self.neighbors[packet["node"]]:
            row[v] = len(self.queues[(packet["node"], v)]) / self.buffer_size
        obs[-2] = packet["hops"] / self.ttl
        obs[-1] = packet["age"] / self.max_lifetime
        return obs

    def _new_packet(self, src: int, dst: int):
        packet_id = self._next_packet_id
        self._next_packet_id += 1
        packet = {
            "id": packet_id,
            "src": src,
            "dst": dst,
            "node": src,
            "hops": 0,
            "age": 0,
            "last_state": None,
            "last_action": None,
            "decision_time": None,
            "ready_at": self.time,
            "measured": self.time >= self.warmup,
        }
        self._packets[packet_id] = packet
        self.generated += 1
        if packet["measured"]:
            self.measured_generated += 1

    def _finish(
        self,
        packet_id: int,
        terminal: bool,
        reason: str | None = None,
        event_time: int | None = None,
    ):
        packet = self._packets.get(packet_id)
        if packet is not None and packet.get("queued_edge") is not None:
            queue = self.queues[packet["queued_edge"]]
            try:
                queue.remove(packet_id)
            except ValueError:
                pass
        packet = self._packets.pop(packet_id, None)
        if packet is None:
            return
        if reason == "delivered":
            self.delivered += 1
            if packet["measured"]:
                self.delivery_times.append(packet["age"])
        elif reason:
            self.drops[reason] += 1
            if packet["measured"]:
                self.measured_drops[reason] += 1
        if packet["last_state"] is None:
            return
        end_time = self.time if event_time is None else event_time
        elapsed = max(0, end_time - packet["decision_time"])
        if packet["last_action_invalid"]:
            raw_reward = -1.0 - self.invalid_alpha
        else:
            raw_reward = -float(elapsed)
        if reason and reason != "delivered":
            raw_reward -= self.drop_penalty
        self._transitions.append(
            {
                "state": packet["last_state"],
                "action": packet["last_action"],
                "reward": raw_reward / self.reward_scale,
                "next_state": None,
                "terminal": bool(terminal),
                "elapsed_slots": elapsed,
                "drop_reason": reason if reason != "delivered" else None,
            }
        )

    def _complete_hop(self, packet: dict):
        if packet["last_state"] is None:
            return
        elapsed = max(0, self.time - packet["decision_time"])
        raw_reward = (-1.0 - self.invalid_alpha) if packet["last_action_invalid"] else -float(elapsed)
        self._transitions.append(
            {
                "state": packet["last_state"],
                "action": packet["last_action"],
                "reward": raw_reward / self.reward_scale,
                "next_state": self._observation(packet),
                "terminal": False,
                "elapsed_slots": elapsed,
                "drop_reason": None,
            }
        )
        packet["last_state"] = None
        packet["last_action"] = None
        packet["decision_time"] = None

    def _traffic_arrivals(self):
        if self.time >= self.measurement_end:
            return
        traffic_cfg = self.cfg["traffic"]
        if self.time:
            if self._burst:
                if self._traffic_rng.random() < 1.0 / traffic_cfg["mean_duration"]["burst"]:
                    self._burst = False
            elif self._traffic_rng.random() < 1.0 / traffic_cfg["mean_duration"]["normal"]:
                self._burst = True
        multiplier = traffic_cfg["burst_multiplier"] if self._burst else 1.0
        # State occupancy is duration weighted; normalize so rho remains the average load.
        p_burst = traffic_cfg["mean_duration"]["burst"] / sum(
            traffic_cfg["mean_duration"].values()
        )
        average_multiplier = 1.0 + p_burst * (traffic_cfg["burst_multiplier"] - 1.0)
        rate = self._mean_arrival_rate(self.load) * multiplier / average_multiplier
        count = int(self._traffic_rng.poisson(rate))
        for _ in range(count):
            src, dst = (int(x) for x in self._traffic_rng.choice(self.n, 2, replace=False))
            self._new_packet(src, dst)

    def _begin_slot(self):
        for packet_id in self._arrivals.pop(self.time, []):
            packet = self._packets.get(packet_id)
            if packet is None:
                continue
            u, v = packet["node"], packet["next_node"]
            packet["node"] = v
            if v == packet["dst"]:
                self._finish(packet_id, True, "delivered")
            elif packet["hops"] >= self.ttl:
                self._finish(packet_id, True, "ttl")
            else:
                self._complete_hop(packet)
                packet["ready_at"] = self.time
        self._traffic_arrivals()
        for packet in self._packets.values():
            if (
                packet["ready_at"] <= self.time
                and packet["last_state"] is not None
                and packet["last_action_invalid"]
            ):
                self._complete_hop(packet)
        self._decisions = [
            {"packet_id": pid, "observation": self._observation(packet)}
            for pid, packet in sorted(self._packets.items())
            if packet["ready_at"] <= self.time
        ]

    def reset(
        self,
        seed: int | None = None,
        load: float | None = None,
        warmup: int = 0,
        drain: bool = False,
    ):
        """Start an episode; returns ``(decisions, info)`` for slot zero."""
        self.time = self.generated = self.delivered = self.invalid_actions = 0
        self.decision_count = 0
        self.measured_generated = 0
        self.measured_decisions = 0
        self.measured_invalid = 0
        self.delivery_times = []
        self.measured_drops = defaultdict(int)
        self.warmup = int(warmup)
        self.measurement_end = self.warmup + self.episode_length
        self.drain = bool(drain)
        self.drops = defaultdict(int)
        self._next_packet_id = 0
        self._packets = {}
        self._arrivals = defaultdict(list)
        self._decisions = []
        self._transitions = []
        self.queues = {edge: deque() for edge in self.directed_edges}
        self._traffic_rng = np.random.default_rng(seed)
        durations = self.cfg["traffic"]["mean_duration"]
        burst_probability = durations["burst"] / sum(durations.values())
        self._burst = bool(self._traffic_rng.random() < burst_probability)
        self.load = float(load if load is not None else self.cfg["traffic"]["loads"][0])
        if not 0.0 <= self.load <= 1.0:
            raise ValueError("load must be between 0 and 1")
        self._begin_slot()
        return self._decisions, self._info(episode_done=False)

    def step(self, actions: dict[int, int]):
        """Apply this slot's packet actions and advance one slot.

        ``actions`` maps packet IDs from the current decision batch to next-node
        actions. Returns next decisions, completed transitions, and episode info.
        """
        transitions_start = len(self._transitions)
        for decision in self._decisions:
            pid = decision["packet_id"]
            if pid not in self._packets or pid not in actions:
                continue
            packet = self._packets[pid]
            self.decision_count += 1
            if packet["measured"]:
                self.measured_decisions += 1
            action = int(actions[pid])
            state = decision["observation"]
            valid = action in self.neighbors[packet["node"]]
            packet["last_state"] = state
            packet["last_action"] = action
            packet["decision_time"] = self.time
            packet["last_action_invalid"] = not valid
            if not valid:
                self.invalid_actions += 1
                if packet["measured"]:
                    self.measured_invalid += 1
                packet["ready_at"] = self.time + 1
                continue
            edge_queue = self.queues[(packet["node"], action)]
            if len(edge_queue) >= self.buffer_size:
                self._finish(pid, True, "buffer")
                continue
            packet["hops"] += 1
            packet["next_node"] = action
            packet["queued_edge"] = (packet["node"], action)
            edge_queue.append(pid)

        # Each directed link launches at most one packet in this slot. Transfers
        # can overlap in flight, which gives the specified one-packet/slot capacity.
        for u, v in self.directed_edges:
            queue = self.queues[(u, v)]
            sent = 0
            while queue and sent < self.capacity:
                pid = queue.popleft()
                if pid in self._packets:
                    self._packets[pid]["queued_edge"] = None
                    self._arrivals[self.time + self.latency[(u, v)]].append(pid)
                    sent += 1

        for packet in list(self._packets.values()):
            packet["age"] += 1
            if packet["age"] >= self.max_lifetime:
                self._finish(packet["id"], True, "lifetime", event_time=self.time + 1)

        self.time += 1
        if self.drain:
            self._begin_slot()
            episode_done = self.time >= self.measurement_end and not self._packets
        else:
            episode_done = self.time >= self.measurement_end
            if episode_done:
                # Incomplete packet transitions are discarded on training truncation.
                self._packets.clear()
                self._arrivals.clear()
                self._decisions = []
                for queue in self.queues.values():
                    queue.clear()
            else:
                self._begin_slot()
        new_transitions = self._transitions[transitions_start:]
        return self._decisions, new_transitions, self._info(episode_done=episode_done)

    def _info(self, episode_done: bool):
        return {
            "time": self.time,
            "load": self.load,
            "generated": self.generated,
            "delivered": self.delivered,
            "drops": dict(self.drops),
            "invalid_actions": self.invalid_actions,
            "decision_count": self.decision_count,
            "measured_generated": self.measured_generated,
            "measured_decisions": self.measured_decisions,
            "measured_invalid": self.measured_invalid,
            "delivery_times": list(self.delivery_times),
            "drops_by_cause": dict(self.measured_drops),
            "episode_done": episode_done,
        }
