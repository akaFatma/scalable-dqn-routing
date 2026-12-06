"""Run the static-latency Dijkstra reference on the fixed V0 test traces."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .env import RoutingEnv
from .evaluation import dijkstra_policy, evaluate_episode, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-nodes", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n_nodes in args.n_nodes:
        env = RoutingEnv(cfg, n_nodes)
        result = {"n_nodes": n_nodes, "loads": []}
        for load in cfg["traffic"]["loads"]:
            rows = [
                evaluate_episode(env, dijkstra_policy, load, seed)
                for seed in cfg["traffic"]["test_seeds"]
            ]
            result["loads"].append(
                {"load": load, **summarize(rows), "traces": len(rows)}
            )
        (out_dir / f"dijkstra_N{n_nodes}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(f"N={n_nodes}: wrote Dijkstra test metrics to {out_dir}")


if __name__ == "__main__":
    main()
