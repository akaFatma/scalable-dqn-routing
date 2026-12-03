# Annotated references

Bibliographic details below were checked against the linked publisher/proceedings or author-hosted records where noted. Links are provided for verification. Relevance notes describe the relationship to this project; they are not claims that the paper's results transfer to this study.

## Reinforcement learning for network routing

### Boyan and Littman, “Packet Routing in Dynamically Changing Networks: A Reinforcement Learning Approach” (1993)

[NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/1993/file/4ea06fbc83cdd0a06020c35d50e1e89a-Paper.pdf). Justin A. Boyan and Michael L. Littman, Advances in Neural Information Processing Systems 6. It describes Q-routing with local learning modules embedded at network nodes. It is directly about packet routing, but uses a distributed tabular/local method and a dynamic network setting, unlike the planned centralized single-packet DQN ablation.

### You et al., “Toward Packet Routing with Fully-distributed Multi-agent Deep Reinforcement Learning” (2019)

[arXiv record](https://arxiv.org/abs/1905.03494), [open conference copy](https://dl.ifip.org/db/conf/wiopt/wiopt2019/1570536307.pdf). The arXiv record gives authors Xinyu You, Xuanjie Li, Yuedong Xu, Hui Feng, Jin Zhao and a 2019 date. The work studies fully distributed multi-agent packet routing with recurrent networks and local information. It motivates scalable routing representations, but its multi-agent, traffic-aware setting differs from this project's initial single-agent hop-by-hop task.

### Cui and Yu, “Scalable Reinforcement Learning for Routing in Ad-Hoc Networks Based on Physical-Layer Attributes” (2021)

[Author-hosted paper](https://www.comm.toronto.edu/~weiyu/2021_ICASSP_Cui.pdf), [DOI record](https://doi.org/10.1109/ICASSP39728.2021.9413511). Wei Cui and Wei Yu, ICASSP 2021. The paper proposes a scalable approach for ad-hoc wireless routing using physical-layer attributes. Its SINR/geographic wireless setting is not the same as the planned abstract weighted graph.

## Scalable and graph-based routing

### Almasan et al., “Deep Reinforcement Learning meets Graph Neural Networks: exploring a routing optimization use case” (2019 preprint; journal version 2022)

[arXiv record](https://arxiv.org/abs/1910.07421), [associated implementation](https://github.com/knowledgedefinednetworking/DRL-GNN). Authors listed by arXiv are Paul Almasan, José Suárez-Varela, Krzysztof Rusek, Pere Barlet-Ros, and Albert Cabellos-Aparicio. The preprint was submitted in 2019 and links a journal DOI published in 2022. It studies DRL with graph neural representations for routing optimization, including generalization across topologies. It informs the optional graph-based extension; the initial core study instead compares MLP and Dueling DQN on fixed node counts.

### Bhavanasi, Pappone, and Esposito, “Dealing With Changes: Resilient Routing via Graph Neural Networks and Multi-Agent Deep Reinforcement Learning” (2023)

[IEEE record](https://ieeexplore.ieee.org/document/10158424), [associated repository](https://github.com/routing-drl/main). Sai Shreyas Bhavanasi, Lorenzo Pappone, and Flavio Esposito, *IEEE Transactions on Network and Service Management* 20(3), 2283–2294 (2023). It studies resilience to topology changes using GNN and multi-agent DRL routing. Its changing-network and multi-agent framing differs from the fixed-within-episode initial study.

### Shi et al., “Low Earth Orbit Satellite Network Routing Algorithm Based on Graph Neural Networks and Deep Q-Network” (2024)

[Applied Sciences article](https://www.mdpi.com/2076-3417/14/9/3840). Yuanji Shi, Weian Wang, Xiaorong Zhu, and Hongbo Zhu, *Applied Sciences* 14(9), 3840 (2024). It studies a GraphSAGE-based DQN for Low Earth Orbit satellite routing. It is useful for optional graph-based routing context, but satellite topology and mobility assumptions differ substantially from the planned fixed graph.

## Standard DQN

### Mnih et al., “Human-level Control through Deep Reinforcement Learning” (2015)

[Nature article](https://www.nature.com/articles/nature14236). Volodymyr Mnih et al., Nature 518, 529–533 (2015). Established the DQN approach using deep value learning for Atari control. It is a methodological starting point, not a network-routing study.

### PyTorch, “Reinforcement Learning (DQN) Tutorial”

[Official PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html). Practical implementation reference for replay and target-network DQN in a toy control environment. It is instructional code rather than a routing/scalability study.

## Dueling DQN

### Wang et al., “Dueling Network Architectures for Deep Reinforcement Learning” (2016)

[PMLR paper](https://proceedings.mlr.press/v48/wangf16.html). Ziyu Wang, Tom Schaul, Matteo Hessel, Hado van Hasselt, Marc Lanctot, and Nando de Freitas, ICML 2016, PMLR 48, pages 1995–2003. Separates state-value and action-advantage streams while retaining Q-learning. It motivates the planned architecture factor; its Atari evaluations do not establish a benefit for network routing.

## Action masking

### Wang et al., “Learning State-Specific Action Masks for Reinforcement Learning” (2024)

[Algorithms journal article](https://www.mdpi.com/1999-4893/17/2/60). Ziyi Wang, Xinran Li, Luoyang Sun, Haifeng Zhang, Hualin Liu, and Jun Wang, *Algorithms* 17(2), 60 (2024). This work proposes learning state-specific action masks and evaluates its approach with DQN and PPO. It is relevant to action-space reduction, but its learned masks seek to remove low-influence or behaviorally equivalent actions; the routing project initially uses environment-known legal-neighbor masks.

### Huang and Ontañón, “A Closer Look at Invalid Action Masking in Policy Gradient Algorithms” (2020)

[arXiv paper](https://arxiv.org/abs/2006.14171). An analysis of invalid-action masking in policy-gradient algorithms. It motivates careful handling of legal action sets, but it is not a DQN study and should not be presented as direct evidence for value-based masking behavior.

### Gymnasium, “Action Masking in the Taxi Environment”

[Official tutorial](https://gymnasium.farama.org/tutorials/training_agents/action_masking_taxi/). Demonstrates masks with tabular Q-learning in Taxi. Useful as an API-level example, not a DQN-specific implementation.

## Citation practice

Before the report is finalized, confirm the publication metadata for provisional entries directly from publisher or paper records. Do not copy code without checking its license, and do not download or commit third-party PDFs without checking distribution rights. `docs/literature/` is for reading notes and implementation guidance, not a duplicate PDF archive.
