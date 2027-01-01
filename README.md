# Scalable DQN Routing

How do you keep a Deep Q-Network efficient when the network it routes packets on gets bigger? We compare 7 DQN variants on networks of 10, 20 and 50 nodes.

Project for the Artificial Intelligence course, Master SIQ at ESI Algiers, December 2026.
[Report](report/rapport.pdf) and [slides](presentation/soutenance.pdf) are in French.

![Comparison of the variants](results/figures/comparaison_variantes.png)

## The problem

One packet goes from a source to a destination, one hop at a time. At each node, the agent chooses the next one.

- The network is a Watts-Strogatz graph (k = 4, p = 0.1). Each link has a base latency from 1 to 5.
- A random load is drawn on every link at the start of the episode: `delay = latency * (1 + load)`.
- The agent only sees the load of the links next to it.
- The packet is lost after 64 decisions.

Results are compared with two references: **static Dijkstra**, which ignores the load, and the **oracle**, the shortest path on the real delays.

## Variants

Each variant changes one thing compared to its base.

| Variant | Base | Change | Author |
|---------|------|--------|--------|
| V0 | - | Basic DQN, one output per node | Fatma Salhi |
| V1 | V0 | Mask the nodes that are not neighbours | Fatma Salhi |
| V2 | V1 | One output per neighbour | Nadine Bousdjira |
| V3 | V2 | Learned node embeddings | Nadine Bousdjira |
| V4 | V1 | Dueling head | Sarah Hasnaoui |
| V5 | V1 | Choose a zone, then a neighbour | Meyssem Chekman |
| V6 | V1 | Graph neural network (GNN) | Rania Zitouni |

## Results on 50 nodes

Mean and standard deviation over 3 seeds, 1,000 test episodes each, 300,000 training decisions per run. The oracle gap only counts delivered packets.

| Variant | Delivered (%) | Oracle gap (%) | Parameters | Training time |
|---------|--------------:|---------------:|-----------:|--------------:|
| V0 | 25.6 ± 6.4 | 30.1 ± 11.9 | 42,418 | 3 min |
| V1 | 99.5 ± 0.2 | 3.4 ± 1.8 | 42,418 | 3 min |
| V2 | 87.9 ± 2.2 | 13.6 ± 4.9 | 30,853 | 8 min |
| V3 | 87.5 ± 5.4 | 23.0 ± 5.6 | 22,949 | 9 min |
| V4 | 99.0 ± 0.8 | 3.7 ± 2.9 | 42,547 | 7 min |
| V5 | 95.9 ± 3.0 | 5.6 ± 1.3 | 42,805 | 10 min |
| V6 | 100.0 ± 0.1 | 1.3 ± 0.2 | 42,241 | 9.3 h |

- On 10 and 20 nodes, all the variants deliver almost every packet.
- On 50 nodes, masking makes the biggest difference: from 26% to 99% of packets delivered, with the same number of parameters.
- The GNN gives the best results but takes about 9 hours to train on a laptop CPU, compared to 3 minutes for V1.
- The dueling head (V4) does not improve on V1 here.
- A GNN trained on 10 nodes does not transfer well to 50 nodes (36% delivered).

**Limits:** there is only one packet at a time, so no queues or congestion, and each size is trained on a single graph.

## Run it

```bash
git clone https://github.com/akaFatma/scalable-dqn-routing.git
cd scalable-dqn-routing
pip install -r requirements.txt
jupyter lab colab_training.ipynb
```

Run all the cells. The saved results are reused, so nothing is trained again unless you add variants to `A_ENTRAINER` in section 9. It runs on CPU.

The notebook also works on Google Colab. Set `UTILISER_DRIVE = False` in section 1 if you don't want to connect Google Drive.

## Repository

```
colab_training.ipynb   environment, variants, training and evaluation
results/               one JSON per run, summary tables and figures
report/                report (LaTeX and PDF)
presentation/          slides
livrables/             version submitted for the course
PROGRESS.md            notes on the environment, protocol and results (French)
```

## Team

[Fatma Salhi](https://github.com/akaFatma), [Nadine Bousdjira](https://github.com/NadineBSD), [Sarah Hasnaoui](https://github.com/sxrx99), [Meyssem Chekman](https://github.com/Meysssem), [Rania Zitouni](https://github.com/raniazitouni)
