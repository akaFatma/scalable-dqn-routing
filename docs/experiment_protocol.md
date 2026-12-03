# Experiment protocol

This is a proposed protocol, not a report of completed experiments. Defaults remain provisional until pilot runs and group review.

## Design

Use a two-factor ablation: architecture (standard MLP or Dueling) × action masking (off or on), yielding M0–M3. Train each variant from scratch on 10-, 20-, and 50-node networks with three seeds: 4 × 3 × 3 = 36 primary RL runs. Evaluate Dijkstra separately; it has no training phase. Use comparable interaction budgets and identical held-out test scenarios for all RL variants.

## Controls to settle and record

- **Interaction budget:** proposed 50,000 training steps per run; count environment interactions consistently.
- **Topology:** connected random graph, proposed average degree 4. Record generator and seed; clarify degree semantics and whether test topologies are held out.
- **Links and traffic:** document latency/load distributions, units, and episode sampling. Start with fixed per-episode link conditions; no dynamic traffic within an episode in the core study.
- **Reward:** proposed negative selected-link latency. Specify invalid-action and unsuccessful-delivery penalties once, and apply equally across variants.
- **Episode horizon:** proposed 100 steps. Record whether destination reach is `terminated` and horizon exhaustion is `truncated`.
- **Learning:** provisional learning rate 0.001, discount 0.99, batch 64, replay capacity 50,000, target update every 500 steps; exploration epsilon 1.0 to 0.05 over 30,000 steps.
- **Evaluation:** proposed 300 episodes per configuration. Fix source/destination and topology scenarios across comparable models; document if training and evaluation graph instances differ.
- **Seeds:** initial seed 42 in config is a default only. Choose and list three distinct run seeds before study. Seed Python, NumPy, PyTorch, topology generation, and episode sampling separately or through a recorded scheme.
- **Timing:** record CPU model, memory, operating system, Python/package versions, device, and wall-clock timing. Use CPU for the baseline protocol; do not require GPU.

## Metrics

Primary: mean end-to-end packet latency. Required secondary: training duration, trainable parameter count, and invalid-action rate for unmasked variants. Additional: packet delivery success, average hops, episode failure rate, inference time, latency gap relative to Dijkstra, and learning efficiency (performance against interaction count).

Report mean and standard deviation across seeds. Also show per-seed values where practical. State whether latency is calculated among successes, and always report success rate alongside it. To avoid favoring a policy that fails quickly, choose a fixed unsuccessful-delivery cost/penalty before final runs and report a success-aware metric or latency with failures assigned that predeclared cost. Do not choose the cost after seeing model outcomes.

Dijkstra uses global graph knowledge to compute shortest paths, while the planned RL observation is local. State this information advantage when interpreting its result; it is a reference, not a directly matched agent.

## Artifacts

Each run should record commit hash, variant, network size, seed, resolved configuration, Python/dependency versions, hardware/device, duration, and evaluation metrics. Intended raw layout:

```text
runs/<experiment>/<variant>/<node-count>/seed-<seed>/
  config.yaml  metrics.csv  metadata.json  training.log  checkpoint.pt
```

Raw runs and large weights remain outside Git. Curated summaries and figures belong in `results/summaries/` and `results/figures/`. Never generate or commit fictional results.
