# Project specification

## Assignment and selected domain

The assigned subject is **Sujet 1 — Passer à l'échelle quand le nombre de nœuds augmente** (“Scaling as the number of nodes increases”). The group selected computer-network routing, not vehicle routing or the Travelling Salesman Problem.

## Research problem

The research question is: **How can a DQN architecture be adapted to remain effective as the number of network nodes increases?** A conventional DQN emits one Q-value for each action. If actions are router identifiers, the output dimension scales with network size. A sparse graph exposes only a small subset of those actions at a router, so the remaining actions are invalid and may consume exploration and model capacity. Fixed-size representations also bind the model to a particular graph size.

## Official assignment requirements

The project is expected to deliver documented and reproducible source code, an academic report covering formulation, method, experiments, results, and limitations, scripts to reproduce report figures and tables, fixed-seed experiments, and installation/execution instructions. It must run on ordinary laptops without requiring a GPU. The network must support 10, 20, and 50 nodes. The initial simplified simulator keeps link conditions fixed within an episode and may vary them between episodes. Dynamic within-episode traffic is a later, separately documented extension.

The expected routing model is a connected weighted graph in NetworkX, with routers as nodes and latency/load attributes on links. A custom Gymnasium environment models hop-by-hop packet forwarding. Observations include current router, destination, neighbor link costs/loads, and neighbor accessibility. Actions select a next router. Negative link latency is the primary reward; invalid actions and unsuccessful delivery receive explicit, consistent penalties. Reaching the destination ends an episode; a step limit prevents unbounded loops.

## Proposed group study

The controlled core comparison is a two-factor study: MLP versus Dueling network, and action masking off versus on. This gives M0 standard DQN, M1 masked DQN, M2 Dueling DQN, and M3 masked Dueling DQN. Dijkstra is a separate classical reference. A shared DQN training implementation must serve all four variants.

Initial study proposal: train each of four variants independently on all three graph sizes with three seeds (36 RL runs), and evaluate Dijkstra without training. The primary metric is end-to-end latency; delivery success and failure handling must accompany latency. Proposed secondary measures include training time, parameter count, and invalid action rate. All values in configurations are provisional, not validated results.

## Design decisions still open

Before final experiments, agree on observation encoding, topology generation and connectivity constraints, traffic/link delay distributions, source-destination sampling, invalid-action behavior, failure penalty, episode horizon, provisional hyperparameters, and the way failed deliveries enter latency summaries. Record important resolutions in an ADR and update the protocol. Do not silently treat any proposed default as scientifically established.

## Optional extensions

Graph Neural Network DQN, shared neighbor-scoring DQN, hierarchical decisions, and generalization to unseen sizes/topologies are optional and must not displace the core deliverables.

## Non-goals for repository initialization

This setup phase does not implement the simulator, routing algorithms, DQN, experiment runner, evaluation pipeline, or report results. It does not select a software license or invent contributors/affiliations. License status is pending.
