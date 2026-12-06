"""Train a DQN on the routing env and evaluate it on fixed scenarios.

python -m scalable_routing.train --n-nodes 10 --mask --seed 0
python -m scalable_routing.train --n-nodes 10 --no-mask --seed 0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import dijkstra_policy, make_random_policy
from .config import load_config
from .dqn import DQNAgent, ReplayBuffer
from .env import RoutingEnv
from .evaluation import evaluate, make_scenarios, summarize


def train(
    cfg, n_nodes, use_mask, seed, total_steps=None, out_dir="results", tag=None, verbose=True
):
    d, t, e = cfg["dqn"], cfg["train"], cfg["eval"]
    total_steps = total_steps or t["total_steps"]
    tag = tag or f"dqn_{'mask' if use_mask else 'nomask'}_N{n_nodes}_s{seed}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    env = RoutingEnv(cfg, n_nodes)  # training env
    eval_env = RoutingEnv(cfg, n_nodes)  # separate instance: evaluating must not reset training
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, n_nodes, d, use_mask, seed)
    buf = ReplayBuffer(d["buffer_size"], obs_dim, n_nodes)

    val = make_scenarios(n_nodes, t["n_val"], e["val_seed"])
    ref_val = evaluate(eval_env, dijkstra_policy, val)

    eps_steps = max(1, int(d["eps_decay_frac"] * total_steps))
    log, t0 = [], time.time()
    obs, info = env.reset(seed=seed)
    n_train_eps = 0

    for step in range(1, total_steps + 1):
        eps = max(d["eps_end"], d["eps_start"] - (d["eps_start"] - d["eps_end"]) * step / eps_steps)
        a = agent.act(obs, info["action_mask"], eps)
        obs2, r, term, trunc, info2 = env.step(a)
        # only `terminated` cuts the bootstrap; a truncation (hop limit) is a safeguard
        buf.add(obs, a, r * d["reward_scale"], obs2, float(term), info2["action_mask"])
        obs, info = obs2, info2
        if term or trunc:
            n_train_eps += 1
            obs, info = env.reset()

        if (
            step >= d["learning_starts"]
            and step % d["train_freq"] == 0
            and len(buf) >= d["batch_size"]
        ):
            agent.update(buf.sample(d["batch_size"], agent.rng))
        if step % d["target_update"] == 0:
            agent.sync_target()

        if step % t["eval_every"] == 0 or step == total_steps:
            res = summarize(evaluate(eval_env, agent.policy(), val), ref_val)
            row = {"step": step, "eps": eps, "train_time_s": time.time() - t0, **res}
            log.append(row)
            if verbose:
                print(
                    f"[{tag}] step {step:>7} eps {eps:.2f} | val gap {row['gap_pct']:6.1f}% "
                    f"deliv {row['delivery_rate']:.2f} invalid {row['invalid_rate']:.2f}"
                )

    train_time = time.time() - t0
    pd.DataFrame(log).to_csv(out / f"{tag}_log.csv", index=False)
    torch.save(agent.q.state_dict(), out / f"{tag}.pt")

    # final evaluation on the fixed TEST scenarios (same for every method)
    test = make_scenarios(n_nodes, e["n_test"], e["test_seed"])
    ref = evaluate(eval_env, dijkstra_policy, test)
    ag = evaluate(eval_env, agent.policy(), test)
    rnd = evaluate(eval_env, make_random_policy(seed), test)
    final = {
        "tag": tag,
        "n_nodes": n_nodes,
        "use_mask": use_mask,
        "seed": seed,
        "steps": total_steps,
        "n_params": agent.n_params,
        "train_time_s": train_time,
        "agent": summarize(ag, ref),
        "dijkstra": summarize(ref),
        "random": summarize(rnd, ref),
    }
    with open(out / f"{tag}_final.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    if verbose:
        print(json.dumps(final, indent=2))
    return agent, final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--n-nodes", type=int, default=10)
    p.add_argument("--mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    train(cfg, args.n_nodes, args.mask, args.seed, args.steps, args.out_dir, args.tag)


if __name__ == "__main__":
    main()
