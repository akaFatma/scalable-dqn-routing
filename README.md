# Scalable DQN Routing

Baseline DQN V0 for hop-by-hop packet routing on networks of 10, 20, and 50
nodes. The full experiment choices are documented in [baseline_dqn.md](baseline_dqn.md)
and configured in `config.yaml`.

## Setup

Requires Python 3.10 or newer. Install CPU PyTorch and the package dependencies:

```sh
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Run

Activate the virtual environment first. These commands have different jobs:

- `pytest` checks the code and simulator. It does **not** train a model.
- `train` trains one model for one size and seed, then evaluates it against
  Dijkstra on the fixed test traces.
- `run_baselines` evaluates Dijkstra only. It does **not** train a model.
- `run_experiments` runs the complete V0 study: all 3 sizes × all 3 model seeds.
  This is the command to use for the full results pack.

Run the code tests first if you want a quick check that the project is set up:

```sh
pytest
```

Train just one model run (useful as a first run):

```sh
python -m scalable_routing.train --n-nodes 10 --seed 1
```

That trains for 50 episodes and then evaluates the learned policy and Dijkstra
for loads 0.2, 0.5, and 0.8. It writes a model checkpoint, a training log, and
evaluation metrics under `results/`.

Run Dijkstra evaluation by itself (no DQN training):

```sh
python -m scalable_routing.run_baselines --n-nodes 10 20 50
```

Run the full experiment (450 training episodes total), then aggregate mean ±
standard deviation across the three model seeds for each size and load:

```sh
python -m scalable_routing.run_experiments
```

Each trained model and Dijkstra use the same ten fixed test traffic seeds for
each offered load. The full run writes per-seed checkpoints, training logs and
evaluation JSON files, plus `results/baseline_dqn_summary.json`. Metrics include
delivery latency, delivery/drop rates, drop causes, invalid-action rate,
parameter count, and training time.

## V0 design

- A fixed connected Watts–Strogatz graph per size, with reproducible link delays.
- Directed FIFO queues, finite buffers, packet arrivals from a two-state MMPP,
  and packet-level hop-by-hop decisions.
- One shared MLP with one output per node. V0 has no action masking; invalid
  actions are penalized and the packet waits one slot.
- Uniform replay, a target network, Huber loss, RMSProp, and CPU-only PyTorch.
- The simulator is independent from the agent and batches all decisions made in
  a slot into a single network forward pass.

Configuration is centralized in `config.yaml`; tests are under `tests/`.
