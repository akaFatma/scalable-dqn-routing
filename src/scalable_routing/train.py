"""Train baseline DQN V0 for one node count and model seed.

Example: ``python -m scalable_routing.train --n-nodes 10 --seed 1``
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .dqn import DQNAgent, ReplayBuffer
from .env import RoutingEnv
from .evaluation import dijkstra_policy, dqn_policy, evaluate_episode, summarize


def train(cfg, n_nodes: int, seed: int, out_dir="results", verbose=True):
    train_cfg, agent_cfg = cfg["training"], cfg["agent"]
    total_episodes = int(train_cfg["episodes"])
    episode_length = int(cfg["episode"]["length"])
    total_slots = total_episodes * episode_length
    decay_slots = max(1, int(total_slots * train_cfg["epsilon"]["decay_fraction"]))
    env = RoutingEnv(cfg, n_nodes)
    obs_dim = 3 * n_nodes + 2
    agent = DQNAgent(obs_dim, n_nodes, {**train_cfg, "hidden": agent_cfg["hidden"]}, seed)
    replay = ReplayBuffer(train_cfg["replay_size"], obs_dim, seed)
    rng = np.random.default_rng(seed)
    traffic_seeds = int(cfg["traffic"]["train_seed_offset"])
    updates = transitions_seen = transitions_since_update = 0
    losses, episode_rows = [], []
    started = time.perf_counter()

    for episode in range(total_episodes):
        load = float(rng.choice(cfg["traffic"]["loads"]))
        decisions, info = env.reset(seed=traffic_seeds + episode, load=load)
        while not info["episode_done"]:
            slot = episode * episode_length + info["time"]
            eps = max(
                train_cfg["epsilon"]["end"],
                train_cfg["epsilon"]["start"]
                - (train_cfg["epsilon"]["start"] - train_cfg["epsilon"]["end"])
                * slot
                / decay_slots,
            )
            if decisions:
                observations = np.stack([d["observation"] for d in decisions])
                chosen = agent.act_batch(observations, eps)
                actions = {d["packet_id"]: int(a) for d, a in zip(decisions, chosen)}
            else:
                actions = {}
            decisions, transitions, info = env.step(actions)

            for transition in transitions:
                replay.add(
                    transition["state"],
                    transition["action"],
                    transition["reward"],
                    transition["next_state"],
                    transition["terminal"],
                )
                transitions_seen += 1
                transitions_since_update += 1
            while (
                transitions_seen >= train_cfg["batch_size"]
                and transitions_since_update >= train_cfg["train_every"]
            ):
                transitions_since_update -= train_cfg["train_every"]
                losses.append(agent.update(replay.sample(train_cfg["batch_size"])))
                updates += 1
                if updates % train_cfg["target_update"] == 0:
                    agent.sync_target()

        episode_rows.append(
            {
                "episode": episode + 1,
                "load": load,
                "generated": info["generated"],
                "delivered": info["delivered"],
                "invalid_actions": info["invalid_actions"],
                "transitions_seen": transitions_seen,
                "updates": updates,
                "mean_loss": float(np.mean(losses[-100:])) if losses else float("nan"),
            }
        )
        if verbose:
            row = episode_rows[-1]
            print(
                f"N={n_nodes} seed={seed} episode={episode + 1}/{total_episodes} "
                f"load={load:.1f} packets={row['generated']} updates={updates}"
            )

    train_time = time.perf_counter() - started
    tag = f"baseline_dqn_N{n_nodes}_seed{seed}"
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(agent.q.state_dict(), output / f"{tag}.pt")
    pd.DataFrame(episode_rows).to_csv(output / f"{tag}_training.csv", index=False)

    # The same fixed traffic traces are used for the agent and Dijkstra.
    eval_env = RoutingEnv(cfg, n_nodes)
    evaluation_rows = []
    for load in cfg["traffic"]["loads"]:
        learned, reference = [], []
        for test_seed in cfg["traffic"]["test_seeds"]:
            learned.append(evaluate_episode(eval_env, dqn_policy(agent), load, test_seed))
            reference.append(evaluate_episode(eval_env, dijkstra_policy, load, test_seed))
        evaluation_rows.append(
            {
                "load": load,
                "agent": summarize(learned, reference),
                "dijkstra": summarize(reference),
                "traces": len(reference),
            }
        )
    final = {
        "tag": tag,
        "n_nodes": n_nodes,
        "seed": seed,
        "episodes": total_episodes,
        "updates": updates,
        "n_params": agent.n_params,
        "train_time_s": train_time,
        "evaluation": evaluation_rows,
    }
    (output / f"{tag}_final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return agent, final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-nodes", type=int, choices=(10, 20, 50), default=10)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    train(load_config(args.config), args.n_nodes, args.seed, args.out_dir)


if __name__ == "__main__":
    main()
