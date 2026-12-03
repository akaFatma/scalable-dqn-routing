# Scalable DQN Routing

Project for **Sujet 1 — Passer à l'échelle quand le nombre de nœuds augmente**
(network version).

The repository currently contains the project setup only. No environment,
agent or experiment code exists yet.

## Contents

```text
config.yaml              experiment settings (only the node sizes so far)
pyproject.toml           Python version and dependencies
src/scalable_routing/    Python package (empty for now)
tests/test_smoke.py      checks that the package imports and config.yaml is valid
results/                 for final tables and figures
.github/workflows/ci.yml runs the tests on GitHub at every push
AGENTS.md, CLAUDE.md     instructions for AI coding assistants
```

## Decisions to make

To be decided as a team, then added to `config.yaml`:

1. **Graph:** generator, degree, one fixed graph per size or not, graph seed.
2. **Link delays:** how they are drawn, and whether link load is used.
3. **Hop limit:** fixed, or tied to the number of nodes.
4. **Variants:** which DQN variants to compare.
5. **Seeds:** how many training runs per setting, and which seeds.
6. **Training hyperparameters:** set after a few short test runs.
7. **Test set:** number of test episodes.

## Setup

Requires Python 3.10 or newer (3.12 recommended) and Git.

```sh
git clone https://github.com/akaFatma/scalable-dqn-routing.git
cd scalable-dqn-routing
python -m venv .venv
```

Activate the environment:

```sh
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install the dependencies (CPU PyTorch first, it is much smaller than the default
build), then run the tests:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
```

If PowerShell refuses to run the activate script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
