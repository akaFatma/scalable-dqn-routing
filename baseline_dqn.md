# Basic DQN (V0): full specification


How each choice is marked:
- **[team]**: decided by the team.
- **[key]**: from a routing paper (see Sources).
- **[std: …]**: a widely used standard.
- **(fix)**: a correction of an inconsistency in the team document.
- **(pilot)**: a starting value, confirmed in short pilot runs, then frozen.



## 1. Scope

- **Goal [team]:** improve the basic DQN so it stays efficient as the network grows. Beating Dijkstra is not the goal.
- **Sizes:** N ∈ {10, 20, 50} [subject].
- **V0 = the subject's basic DQN:** one output per node, one-hot inputs, **no masking** [subject] [team].
- Dijkstra is the reference [subject] [Mukh] [DGATR].

---

## 2. Environment (simulator)

### 2.1 Time
- Discrete time slots, Δt = 1 slot. All delays and rewards are in slots.

### 2.2 Topology
| Parameter | Value | Source |
|---|---|---|
| Generator | `nx.connected_watts_strogatz_graph(N, k=4, p=0.1, seed=42)` | [team] [std: Watts & Strogatz 1998, small-world regime] |
| Graphs | one fixed graph per size, the same seed for all sizes | [team] |
| Links | undirected graph → 2 directed links per edge, each with its own queue | [team] |

- Always connected, and every node has about 4 neighbors at every size, so only N changes [Almasan VI-A].

### 2.3 Links and queues
| Parameter | Value | Source |
|---|---|---|
| Latency ℓ(u,v) | random integer in [1, 5] slots, the same in both directions, link seed 100 | [team: random delays] |
| Capacity C | **1 packet per slot per directed link** | (fix #4) [You IV-A] |
| Queue | one FIFO queue per directed link, kept during the episode, emptied between episodes | [team] |
| Buffer B | **20 packets per link queue**, tail-drop (pilot) | [team: finite buffer + tail-drop] [std: buffer ≈ capacity × round-trip time, Villamizar & Song 1994: 1 pkt/slot × RTT ≈ 20 slots] |

**Why C = 1 (fix #4):** the number of packets per slot is λ = ρ · |E_dir| · C / h̄ (§2.4). At N = 50 and ρ = 0.8, that's about 270 packets per slot with C = 5, and about 53 with C = 1. One packet at a time per link is also You et al.'s model.

### 2.4 Traffic
| Parameter | Value | Source |
|---|---|---|
| Model | 2-state discrete-time MMPP: **normal** and **burst** | [team] [std: Fischer & Meier-Hellstern 1993] |
| Mean state length | normal 400 slots, burst 100 slots (switch probability 1/400 and 1/100 per slot) (pilot) | [team: unpredictable peaks] |
| Burst rate | λ_burst = 2 × λ_normal (pilot) | [team] |
| Load levels | **average offered load ρ ∈ {0.2, 0.5, 0.8}** | [team] |
| Source / destination | source uniform; destination uniform ≠ source; independent per packet | [team] [You] [DGATR] |

**Offered load (fix #5):** ρ = λ̄ · h̄ / (|E_dir| · C).
- λ̄ = average number of new packets per slot.
- h̄ = average number of hops on Dijkstra paths.
- |E_dir| = number of directed links.

So ρ is the average link utilization if every packet followed its shortest path [std: queueing utilization ρ = arrival rate / service rate]. λ̄ is computed **separately for each N**, so "80%" means the same thing at every size. During bursts the load goes above ρ, which creates the congestion the agent must handle [team].

- **Congestion [team]:** only the packet demand comes from outside. Queues, congestion and losses come from the routing decisions.
- **Optional:** the SNDlib dynamic traffic matrices [team], not used in V0.

### 2.5 Order of events within one slot (makes the simulator deterministic)
1. Packets whose link transfer finishes arrive at their next router. At the destination: **delivered**. Otherwise, a packet with h = 64: **dropped (TTL)**.
2. New packets are generated at their source routers (MMPP).
3. Every packet waiting at a router (just arrived, new, or held after an invalid action) gets a **decision**, in order of creation time. A valid action puts it in that link's queue, or drops it if the queue is full.
4. Each directed link sends the packet at the head of its queue (C = 1). It arrives ℓ slots later.
5. Every packet still in the network ages by 1. A packet with age = 320: **dropped (lifetime)**.

---

## 3. MDP

### 3.1 Agent
- **One DQN shared by every router.** The current node is in the input, so one network serves every router [Mukh 3.2].
- **Note:** each decision sees only local load, so formally this is partially observable (a POMDP) [You] [Mukh]. It is treated as an MDP, as in those papers.

### 3.2 Decision time
- A decision is made each time a packet is **at a router and not at its destination**: just generated, just arrived from a link, or held after an invalid action [team: decide on arrival].

### 3.3 State (input size 3N + 2)
| Part | Size | Content | Source |
|---|---|---|---|
| current node u | N | one-hot | [team] [Mukh] [DGATR] |
| destination d | N | one-hot | [team] [Mukh] [You] |
| outgoing link loads | N | q(u→j)/B if j is a neighbor of u, **−1 otherwise** | [team] [subject: "charge des liens voisins"] |
| hop count | 1 | h / 64 | [team] [Pardo] |
| packet age | 1 | age / 320 | [team] [Pardo] |

- The −1 values already mark which nodes are neighbors, so there is no separate neighbor list and no adjacency matrix [team].
- No "own queue" (fix #8).

### 3.4 Action
- a ∈ {0, …, N−1} = the next router; **valid iff a is a neighbor of u** [subject] [team].
- Training exploration (ε-greedy) is uniform over **all N actions**; there is no mask in V0.

### 3.5 Transitions
| Case | What happens |
|---|---|
| Valid action, room in the queue | joins the queue of u→a; h += 1; after waiting + ℓ slots it arrives at a, where the next decision happens |
| Valid action, queue full (B) | **dropped (buffer)**, terminal |
| Invalid action | held at u for 1 slot, in no queue and blocking nobody; age += 1, h unchanged; decides again at the next slot [team] |
| Arrives at d | **delivered**, terminal |
| Arrives with h = 64, not at d | **dropped (TTL)**, terminal [team] |
| age reaches 320 | **dropped (lifetime)**, terminal [team] |

### 3.6 Reward [team]

$$
r = c - P_{\text{fail}}\cdot\mathbb{1}[\text{drop}],\qquad
c=\begin{cases}-\,d/\Delta t & \text{valid action}\\ -1-\alpha & \text{invalid action}\end{cases}
$$

- **d** = slots from the decision until arrival at the next router, or until the drop: queue wait + ℓ [team].
- **α = 1** → an invalid action costs −2 (pilot) [team].
- **P_fail = L_max = 320** (pilot) [team: configurable].
  - Why 320: a delivered packet costs at most 320, because it must arrive before its lifetime ends. So dropping a packet is always worse than delivering it.
- No progress reward, no hop penalty, no delivery bonus [team] [DeepCQ+ III-C].
- **Scaling for training:** rewards are divided by 320, which keeps them in about [−2, 0] and doesn't change the best policy. **Real latency and penalties are logged separately** [team].
- The sum of a packet's rewards (when it is delivered) equals its delivery time.

### 3.7 End of a packet and of an episode
| Event | Type | Target |
|---|---|---|
| delivered, or dropped (buffer, TTL, lifetime) | terminal | y = r [You eq. 3.4] [DGATR eq. 8] |
| next decision reached | normal | y = r + γ · max Q_target(s′, ·) |
| end of the episode at T = 2000 slots | truncation | the packet's unfinished transition is **discarded** (fix #6) |

- Truncation is not a failure [team] [Pardo]. A packet still in a queue at T has no next state yet, so its last transition cannot be completed. Discarding it adds no penalty and no bias.
- Queues are emptied between episodes [team].

### 3.8 Discount
- **γ = 0.99** per decision (per hop) [std: Mnih 2015] [Abrol 2024].
- γ applies per decision, not per slot. This is the usual simplification in hop-by-hop routing [You] [DGATR].

---

## 4. Training (V0)

| Setting | Value | Source |
|---|---|---|
| Algorithm | DQN with replay buffer and target network; **no** Double, Dueling, prioritized replay or masking | [std: Mnih 2015] [You] [DGATR] |
| Q-network | MLP: (3N+2) → 128 → 128 → N, ReLU | [papers: 64–128 units] [You: 128] |
| Loss | Huber (smooth L1) | [std: Mnih 2015, error clipping] |
| Optimizer | RMSProp, lr = 2.5e-4 | [std: Mnih 2015] [Mukh 4.1.2] [You] |
| Gradient clipping | max norm 10 | [std: common DQN practice] |
| Replay buffer | 100 000 transitions (FIFO) (pilot) | [std: Mnih 2015, scaled down] |
| Batch | 64 | [FRDR] |
| Updates | 1 gradient step per 4 new transitions | [std: Mnih 2015] |
| Target network | copied every 1000 gradient steps | [std: Mnih 2015, scaled down] |
| Exploration | ε from 1.0 to 0.05, linear over the first 30% of training, then fixed | [std: Mnih 2015] |
| Load during training | each episode draws ρ uniformly from {0.2, 0.5, 0.8}, so **one model per N** covers every load | (choice) |
| Budget | **E = 50 episodes** per run, the same for every variant at a given N (pilot) | — |
| Pre-training | none | [team] |
| Model seeds | 1, 2, 3 (weights, exploration, replay sampling) | [team] [Mukh: 3 seeds] |

- **Runs for V0:** 3 sizes × 3 seeds = 9.
- **CPU tip:** compute the Q-values for all the decisions of one slot in a single batched forward pass.
- **Risk to check in pilot runs:** queues depend on the policy, so old replay data goes out of date [Mukh 4.1.2]. Check learning curves for collapse.

---

## 5. Evaluation

| Item | Value | Source |
|---|---|---|
| Policy | greedy (ε = 0), no learning | [std] |
| Reference | **Dijkstra** on link latencies (static, ignores load), run in the same simulator on the same traffic | [subject] [Mukh] [DGATR] |
| Test traffic | 10 fixed traces per (N, ρ), test traffic seeds 1000–1009, identical for every variant | [team] |
| Episode | warm-up 320 slots (not measured) → measurement until T = 2000 → drain (no new packets) until every measured packet is delivered or dropped | [team] [std: warm-up and drain in network simulation] |

**Metrics:**
- **Main:** average delivery time of delivered packets [subject] [Mukh] [You] [DGATR].
- **Others:**
  - gap to Dijkstra (%);
  - delivery rate, and drop rate by cause (buffer / TTL / lifetime);
  - **invalid-action rate** [subject];
  - training time and number of parameters [subject].
- **Reporting:** mean ± standard deviation over the 3 model seeds, for each N and ρ.

---

## 6. Seeds [team]

| Seed | Value | Controls |
|---|---|---|
| Topology | 42 (every size) | which routers are connected |
| Links | 100 (every size) | link latencies (fix #3) |
| Training traffic | 10 000 + episode number | training packet arrivals (never overlaps with test) |
| Test traffic | 1000–1009 | evaluation traffic |
| Model | 1, 2, 3 | weights, exploration, replay sampling |

---

## 7. `config.yaml` (V0)

```yaml
sizes: [10, 20, 50]

topology: {generator: watts_strogatz, k: 4, p: 0.1, seed: 42}

links:
  latency_range: [1, 5]      # slots, uniform integer
  capacity: 1                # packets / slot / directed link
  buffer: 20                 # packets per link queue, tail-drop
  seed: 100

traffic:
  model: mmpp2
  mean_duration: {normal: 400, burst: 100}   # slots
  burst_multiplier: 2
  loads: [0.2, 0.5, 0.8]     # average offered load rho
  train_seed_offset: 10000
  test_seeds: [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]

episode:
  length: 2000               # slots
  ttl: 64                    # hops
  max_lifetime: 320          # slots
  warmup: 320                # evaluation only

reward:
  invalid_alpha: 1.0         # invalid action reward = -1 - alpha
  drop_penalty: 320
  scale: 320                 # training rewards are divided by this

agent:                       # V0
  output: per_node           # N outputs
  masking: false
  hidden: [128, 128]

training:
  gamma: 0.99
  optimizer: rmsprop
  lr: 0.00025
  loss: huber
  grad_clip: 10
  replay_size: 100000
  batch_size: 64
  train_every: 4             # transitions per gradient step
  target_update: 1000        # gradient steps
  epsilon: {start: 1.0, end: 0.05, decay_fraction: 0.3}
  episodes: 50
  seeds: [1, 2, 3]
```

---

## 8. Parameters to confirm in pilot runs (then frozen for every variant)

| Parameter | Start value | How to check |
|---|---|---|
| B | 20 | few buffer drops with Dijkstra at ρ = 0.5 |
| L_max | 320 | under 1% lifetime drops with Dijkstra at ρ = 0.5 |
| MMPP durations and multiplier | 400 / 100 / ×2 | bursts visibly congest at ρ = 0.8 but not at 0.2 |
| α | 1 | invalid-action rate falls during training |
| P_fail | 320 | drops do not rise while delay falls |
| Episodes E, replay size | 50, 100k | learning curve flattens; CPU time acceptable at N = 50 |

