# Planned software architecture

The design separates graph/environment behavior, learning components, experiment orchestration, and analysis. Only the package root exists at initialization; all interfaces below are plans, not implemented APIs.

```mermaid
flowchart LR
  C[Resolved YAML configuration] --> T[Topology generator]
  T --> E[Gymnasium routing environment]
  L[Link/traffic model] --> T
  E --> S[State encoder and action mask]
  S --> A[Shared DQN agent]
  A --> O[Online Q network]
  A --> R[Replay buffer]
  R --> U[Shared training loop]
  U --> O
  U --> N[Target Q network]
  U --> E
  E --> V[Evaluation and Dijkstra reference]
  U --> V
  V --> F[Metrics, summaries, figures]
```

## Package responsibilities and planned interfaces

- `envs/`: Gymnasium-compatible packet-routing environment; accepts a graph and explicit episode settings, exposes observation/action spaces, and distinguishes `terminated` from `truncated`.
- `envs/topology.py` (planned): seeded connected graph generation and validation, independent of agent code.
- `envs/traffic.py` (planned): link latency/load assignment. Initial link conditions are sampled between episodes and remain fixed within an episode.
- `envs/encoding.py` (planned): fixed and documented observation encoding with local link features and accessible-neighbor identification. Exact encoding is undecided.
- `agents/`: action selection, exploration schedule, mask-aware choice, and an agent-facing interface. It should not own the environment.
- `models/`: MLP and Dueling Q-network implementations with common input/output conventions. Dueling combines value and centered action advantages; it does not change the training algorithm.
- `training/`: one shared DQN update and run loop, replay buffer, online/target network synchronization, optimizer, and seeding utilities. Variant configuration selects architecture and masking.
- `evaluation/`: fixed test scenarios, Dijkstra reference, metric calculation, and aggregation; no training updates.
- `visualization/`: report figures from saved summaries, not hidden in training code.
- `utils/`: configuration merging, metadata/environment recording, and reproducibility helpers.

## Key boundary contracts to settle before dependent implementation

The environment must provide enough information for an observation and a legal-action mask. The action encoding must be stable and explain how router IDs map to output indices when graph sizes vary. The replay buffer must preserve next-state masks and both termination flags. Target computation must avoid bootstrapping from terminal states and define behavior for no valid next action. The evaluation API must use shared scenarios across variants and make failed-delivery accounting explicit. Config precedence is defaults, topology, agent, then future CLI overrides.

## Shared DQN variants

All four core variants use a single trainer and update rule. A model factory chooses MLP or Dueling structure; a configuration flag enables masking for exploration, greedy selection, and next-state maximization. Do not duplicate the trainer. Standard DQN must not silently become Double DQN.
