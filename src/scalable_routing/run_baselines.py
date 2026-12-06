"""Evaluate Dijkstra (oracle) and the random policy on the fixed test scenarios.

python -m scalable_routing.run_baselines --n-nodes 10 20 50
"""

import argparse
import json
from pathlib import Path

from .baselines import dijkstra_policy, make_random_policy
from .config import load_config
from .env import RoutingEnv
from .evaluation import evaluate, make_scenarios, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--n-nodes", type=int, nargs="+", default=[10, 20, 50])
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()
    cfg = load_config(args.config)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    for n in args.n_nodes:
        env = RoutingEnv(cfg, n)
        sc = make_scenarios(n, cfg["eval"]["n_test"], cfg["eval"]["test_seed"])
        ref = evaluate(env, dijkstra_policy, sc)
        rnd = evaluate(env, make_random_policy(cfg["seed"]), sc)
        out = {"n_nodes": n, "dijkstra": summarize(ref), "random": summarize(rnd, ref)}
        print(
            f"N={n:>3} | Dijkstra latency {out['dijkstra']['latency_mean']:.2f} | "
            f"random latency {out['random']['latency_mean']:.2f} "
            f"(gap {out['random']['gap_pct']:.0f}%)"
        )
        with open(Path(args.out_dir) / f"baselines_N{n}.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
