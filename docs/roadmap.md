# Roadmap

Milestone status reflects repository initialization only; later work is planned.

## M0 — Repository initialization (in progress)

- Tasks: package metadata, docs, configs, smoke checks, contribution and CI setup.
- Dependencies: none.
- Acceptance: package installs/imports, YAML/config smoke tests pass, local links resolve, CI checks are lightweight, no false claims of functionality.
- Outputs: documented repository foundation.

## M1 — Environment modeling and simulation (planned)

- Tasks: agree on graph/traffic/reward/observation decisions; implement seeded connected topology generation and Gymnasium routing environment.
- Dependencies: M0 and recorded design decisions.
- Acceptance: connectivity, masks, reward, invalid actions, termination/truncation, and loop limits have unit tests and documented behavior.
- Outputs: small deterministic routing environment and environment tests.

## M2 — Dijkstra and standard DQN baselines (planned)

- Tasks: implement independent shortest-path reference, model interface, replay buffer, and vanilla MLP DQN training.
- Dependencies: M1 interfaces.
- Acceptance: shortest-path correctness and DQN target/replay tests; CPU smoke run; no implicit extensions.
- Outputs: reproducible baseline training/evaluation.

## M3 — Action masking and Dueling DQN (planned)

- Tasks: add mask-aware exploration, greedy choice and target computation; add Dueling architecture using the shared trainer.
- Dependencies: M2.
- Acceptance: tests cover all masks, empty-next-action behavior, terminal targets, and output shapes; variants differ only through configuration.
- Outputs: M0–M3 implementations.

## M4 — Testing and experimental infrastructure (planned)

- Tasks: configuration merge/CLI, metadata capture, fixed scenario evaluation, metrics, run organization, plotting scripts.
- Dependencies: M1–M3.
- Acceptance: deterministic small runs, metadata completeness, report figures reproduced from saved summaries.
- Outputs: experiment tooling and artifacts schema.

## M5 — Full scalability experiments (planned)

- Tasks: pilot and freeze protocol; run four variants, three sizes, and agreed seeds; evaluate Dijkstra separately.
- Dependencies: M4 and approved protocol.
- Acceptance: all runs have matching configuration/metadata, no missing outcomes are silently discarded, summaries show uncertainty.
- Outputs: tracked summaries and reproducibility manifests.

## M6 — Analysis, visualization, and report (planned)

- Tasks: analyze scaling, limitations, and validity; generate report tables/figures; write the academic report.
- Dependencies: M5.
- Acceptance: each claim traces to saved results and limitations are explicit.
- Outputs: final report and reproducible visuals.

## M7 — Optional advanced architectures (optional)

- Tasks: select one of GNN DQN, neighbor scoring, hierarchy, or unseen-topology generalization as a separately scoped study.
- Dependencies: stable core protocol and results.
- Acceptance: hypothesis, separate configs, matched comparisons, tests, and documentation.
- Outputs: optional extension results; not a core acceptance condition.
