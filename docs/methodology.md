# Methodology

The equations below describe planned methods, not implemented code or measured findings.

## Markov decision process

Represent a routing task as an MDP $(\mathcal{S},\mathcal{A},P,R,\gamma)$. A state contains the current router, destination, and observed local neighbor/link features. An action selects a router identifier in a fixed output space; only directly connected neighbors are legal. The graph is connected and weighted. A transition moves the packet to the selected neighbor. The planned reward is $r_t=-c(u,v)$ for link latency $c(u,v)$, with explicit penalties for invalid forwarding or unsuccessful delivery to be agreed before final experiments. Reaching the destination terminates; a step limit truncates an episode.

The exact observation encoding, traffic model, link-cost distribution, penalties, and topology sampling are open design choices. The initial simplification keeps link conditions fixed within an episode.

## Standard DQN

DQN approximates action values $Q(s,a;\theta)$. For a replay transition $(s,a,r,s',d)$, the basic target is

$$y=r+\gamma(1-d)\max_{a'}Q_{\text{target}}(s',a';\theta^-),$$

where $d$ denotes true termination, not time-limit truncation when the task allows bootstrapping. The online network is trained to minimize a squared or otherwise documented temporal-difference loss between $Q(s,a;\theta)$ and $y$. The target network is synchronized periodically. Experience replay samples stored transitions to reduce temporal correlation. Epsilon-greedy exploration chooses a random action with probability $\epsilon$ and otherwise takes the highest-valued action; epsilon decays under a predeclared schedule.

The core baseline is vanilla DQN. Double DQN changes action selection and target evaluation; it is not included unless introduced as a separate, labeled variant.

## Action masking

For state $s$, let $m(s,a)=1$ for legal neighbors and $0$ otherwise. Masked selection maximizes only over legal actions. The same restriction must apply to random exploration and the next-state Bellman maximum. If no legal next action exists, define the transition/failure semantics explicitly; do not allow an undefined maximum. In numerical code, avoid expressions that multiply negative infinity by zero.

## Dueling DQN

A Dueling network estimates a scalar state value $V(s)$ and action advantages $A(s,a)$, then combines them, commonly as

$$Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}A(s,a').$$

This is an architecture change to the Q-network. It is distinct from Double DQN, which changes the target calculation. Both MLP and Dueling architectures should use the same trainer and update rule in the core comparison.

## Scalability and optional architectures

With one output per router ID, output width grows with node count, and sparse degree means many outputs are invalid at each state. A global-ID encoding also makes model transfer across differently sized graphs difficult. Masking addresses legal choice selection but does not by itself make representation size independent of graph size. Shared neighbor scoring or graph neural networks could score variable neighborhoods, but are optional later experiments and require separate design and controls.

## Testable hypotheses

Proposed hypotheses, to be evaluated rather than assumed: masking may reduce invalid choices and improve sample efficiency; Dueling structure may affect value estimation as action count grows; benefits and costs may differ by graph size and topology. No direction or improvement is established in advance.

## Threats to validity

Results may depend on graph generator, degree, delay/load distributions, source-destination sampling, reward penalties, the local-observation versus global-Dijkstra information gap, small seed counts, tuning budget, hardware timing noise, and fixed-size action encoding. Record each choice, use matched evaluation scenarios, report seed variation, and avoid claims beyond the tested settings.
