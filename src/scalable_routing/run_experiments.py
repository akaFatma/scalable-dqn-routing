"""Run the nine V0 runs and report mean ± standard deviation by node count/load."""

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .train import train


METRICS = (
    "latency_mean",
    "delivery_rate",
    "drop_rate",
    "drop_buffer_rate",
    "drop_ttl_rate",
    "drop_lifetime_rate",
    "invalid_rate",
    "gap_pct",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    cfg = load_config(args.config)
    all_runs = []
    for n_nodes in cfg["sizes"]:
        for seed in cfg["training"]["seeds"]:
            _, result = train(cfg, n_nodes, seed, args.out_dir, verbose=False)
            all_runs.append(result)
            print(f"Finished baseline DQN N={n_nodes}, seed={seed}")

    summary = []
    for n_nodes in cfg["sizes"]:
        size_runs = [r for r in all_runs if r["n_nodes"] == n_nodes]
        size_row = {"n_nodes": n_nodes, "loads": []}
        for load in cfg["traffic"]["loads"]:
            seed_rows = []
            for run in size_runs:
                evaluated = next(x for x in run["evaluation"] if x["load"] == load)
                seed_rows.append(
                    {
                        "seed": run["seed"],
                        "agent": evaluated["agent"],
                        "dijkstra": evaluated["dijkstra"],
                        "train_time_s": run["train_time_s"],
                        "n_params": run["n_params"],
                    }
                )
            aggregate = {}
            for method in ("agent", "dijkstra"):
                aggregate[method] = {}
                for metric in METRICS:
                    if metric not in seed_rows[0][method]:
                        continue
                    values = [row[method][metric] for row in seed_rows]
                    values = [float(x) for x in values if np.isfinite(x)]
                    aggregate[method][metric] = {
                        "mean": float(np.mean(values)) if values else float("nan"),
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    }
            aggregate["train_time_s"] = {
                "mean": float(np.mean([r["train_time_s"] for r in seed_rows])),
                "std": float(np.std([r["train_time_s"] for r in seed_rows], ddof=1))
                if len(seed_rows) > 1
                else 0.0,
            }
            aggregate["n_params"] = seed_rows[0]["n_params"]
            size_row["loads"].append(
                {"load": load, "seeds": seed_rows, "aggregate": aggregate}
            )
        summary.append(size_row)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_dqn_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
