# Scalable DQN Routing

An academic project investigating how Deep Q-Network (DQN) design choices affect packet routing as the number of routers grows. This repository is being initialized as a reproducible research codebase. The routing environment, agents, training, and evaluation are planned and are not implemented yet.

## Academic context

The subject is **Sujet 1 — Passer à l'échelle quand le nombre de nœuds augmente**. The selected domain is computer-network routing: a packet moves hop by hop through a connected weighted graph. The central question is: **How can a DQN architecture be adapted to remain effective as the number of network nodes increases?**

In a conventional DQN, the network emits one value for every possible action. When actions are router identifiers, the output grows with network size, even though only a few neighboring routers are reachable at any step. This increases the number of invalid choices and may waste exploration. The work will measure these effects and evaluate action masking and a Dueling network architecture. The scientific motivation and scope are detailed in [the project specification](docs/project_specification.md).

## Problem and objectives

The planned Gymnasium environment uses a connected weighted NetworkX graph. Nodes are routers; links have latency and traffic load. An episode routes one packet from source to destination. The agent observes the current router, destination, and local neighbor/link features; its action selects a next router. Link conditions remain fixed within an episode in the initial study and may vary between episodes. The main reward is negative selected-link latency; failure and invalid-action penalties must be agreed and documented before final experiments.

The project will (1) establish a reproducible routing task, (2) compare a standard MLP DQN against a Dueling DQN, (3) isolate the effect of action masking, and (4) assess performance and computational costs at 10, 20, and 50 nodes. Provisional design choices are not experimental conclusions. See [methodology](docs/methodology.md) and [the experiment protocol](docs/experiment_protocol.md).

## Reinforcement learning formulation

The task is a finite-episode Markov decision process. A state represents packet position, destination, and observed local network information. An action forwards to a neighboring router. The reward reflects link latency and documented failure penalties. Reaching the destination terminates the episode; a step limit truncates it to prevent loops. Observation encoding, traffic generation, topology generation, and penalties remain design decisions to settle before final experiments.

## Scalability challenges and proposed improvements

The fixed action space may grow with router count and include many unreachable routers. A fixed-size MLP also ties its input and output dimensions to a particular network size. The initial controlled improvements are action masking, which restricts selection and target maximization to legal actions, and Dueling DQN, which separates state-value and action-advantage estimates. Optional later work may examine shared neighbor scoring, graph neural networks, hierarchical decisions, or generalization to unseen sizes. These are not required initial deliverables.

## Experimental variants

| Variant | Architecture | Action masking |
| --- | --- | --- |
| M0 | Standard MLP DQN | Off |
| M1 | Standard MLP DQN | On |
| M2 | Dueling DQN | Off |
| M3 | Dueling DQN | On |

One shared DQN training implementation will serve these variants through configuration. Dijkstra is a non-learning routing reference and has global graph information; that information difference must be stated when interpreting comparisons. Details and controls are in [the protocol](docs/experiment_protocol.md).

## Planned experimental methodology and metrics

The primary metric is average end-to-end packet latency. Required secondary metrics are training time, trainable parameter count, and invalid-action rate for unmasked models. Additional metrics include delivery success, hop count, failure rate, inference time, latency gap against Dijkstra, and learning efficiency. Latency summaries must account for unsuccessful delivery so low-success policies are not rewarded unfairly. Initial protocol: four variants × three network sizes × three seeds = 36 independent RL runs, with Dijkstra evaluated separately. All hyperparameters are provisional pending pilot runs. Means and standard deviations will be reported across seeds. No results are claimed at initialization.

## Technical stack

Python 3.11; PyTorch (CPU supported), Gymnasium, NetworkX, NumPy, PyYAML, Pandas, Matplotlib, and tqdm. Development tools: pytest, pytest-cov, and Ruff. PyTorch Geometric and Stable-Baselines3 are optional research dependencies, not core requirements. `pyproject.toml` is the authoritative dependency declaration.

## Repository structure

```text
src/scalable_routing/  Python package (implementation to be added incrementally)
configs/               Shared defaults and experiment overrides
scripts/               Reproducible command-line entry points (planned)
tests/                 Smoke tests now; component tests as features arrive
docs/                  Specification, architecture, methodology, protocol, references
notebooks/             Exploratory analysis only
results/summaries/     Curated, small report-ready results
results/figures/       Curated figures
runs/                  Local raw experiment output (ignored by Git)
```

## Prerequisites and installation

Install Python 3.11 and Git. Linux and macOS users can also install GNU Make; Windows users may use the direct Python commands below or a Make-compatible shell.

```sh
git clone <repository-url>
cd scalable-dqn-routing
python3.11 -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch using the current command provided by the [official PyTorch selector](https://pytorch.org/get-started/locally/) for the operating system, then install the project and development tools:

```sh
python -m pip install torch
python -m pip install -e ".[dev]"
```

The PyTorch command above is a simple CPU-friendly default; consult the official selector for platform-specific instructions. Dependency versions are intentionally specified as compatible ranges rather than a lock file; they have not yet been validated as a final experiment environment. Record exact versions before final runs.

## Development setup and commands

The package is currently a minimal importable scaffold. These commands exist and perform development checks:

| Make | Direct Python equivalent |
| --- | --- |
| `make install` | `python -m pip install -e ".[dev]"` |
| `make lint` | `python -m ruff check .` |
| `make format` | `python -m ruff format .` |
| `make format-check` | `python -m ruff format --check .` |
| `make test` | `python -m pytest` |
| `make coverage` | `python -m pytest --cov=scalable_routing --cov-report=term-missing` |
| `make check` | lint, formatting check, and tests |
| `make clean` | remove safe Python development caches only |

Use `make help` to list targets. No training or evaluation command exists yet. Future command examples will be documented as planned in [scripts/README.md](scripts/README.md), not presented as working commands.

## Reproducibility

Use explicit seeds for Python, NumPy, PyTorch, topology generation, and episode sampling. Preserve the complete resolved configuration and record the Git commit, variant, network size, seed, dependency versions, device/hardware, duration, and evaluation metrics for every run. Keep raw runs outside Git; commit only reviewed summaries and figures. Protocol details are in [the experiment protocol](docs/experiment_protocol.md).

## Roadmap

Milestones cover repository setup (M0), environment modeling (M1), Dijkstra and standard DQN (M2), masking and Dueling DQN (M3), experiment infrastructure (M4), scaling runs (M5), report analysis (M6), and optional advanced architectures (M7). At initialization only the repository scaffold is in progress; see [the roadmap](docs/roadmap.md).

## Contributions

Use short-lived branches and pull requests. Add tests and update documentation with behavior changes. Coordinate shared interfaces before building dependent components. Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before implementation work.

## Research references

The initial bibliography is annotated in [docs/references.md](docs/references.md). It includes packet-routing RL, DQN, Dueling networks, and action masking, with notes on where each source does and does not match this project.

## Current status

**Implemented:** repository documentation/configuration foundation, package metadata, and lightweight smoke tests. **Not implemented:** routing simulation, topology generation, traffic model, Dijkstra integration, DQN agents/models, training, evaluation, plotting pipeline, or experimental results. The license decision is pending; no license is asserted.
