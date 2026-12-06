"""Common trace generation and evaluation for learned and reference policies."""

import numpy as np

from .baselines import dijkstra_action


def evaluate_episode(env, policy, load: float, seed: int) -> dict:
    """Run a warm-up, measurement, and drain episode on one fixed traffic trace."""
    decisions, info = env.reset(
        seed=seed,
        load=load,
        warmup=int(env.cfg["episode"]["warmup"]),
        drain=True,
    )
    while not info["episode_done"]:
        if decisions:
            actions = policy(env, decisions)
        else:
            actions = {}
        decisions, _, info = env.step(actions)
    generated = info["measured_generated"]
    delivered = len(info["delivery_times"])
    drops = info["drops_by_cause"]
    resolved = delivered + sum(drops.values())
    return {
        "latency_mean": float(np.mean(info["delivery_times"])) if delivered else float("nan"),
        "latency_sum": float(np.sum(info["delivery_times"])),
        "delivered": delivered,
        "delivery_rate": delivered / generated if generated else float("nan"),
        "drop_rate": sum(drops.values()) / generated if generated else float("nan"),
        "drop_buffer": drops.get("buffer", 0),
        "drop_ttl": drops.get("ttl", 0),
        "drop_lifetime": drops.get("lifetime", 0),
        "drop_buffer_rate": drops.get("buffer", 0) / generated if generated else float("nan"),
        "drop_ttl_rate": drops.get("ttl", 0) / generated if generated else float("nan"),
        "drop_lifetime_rate": drops.get("lifetime", 0) / generated if generated else float("nan"),
        "invalid_rate": info["measured_invalid"] / max(info["measured_decisions"], 1),
        "invalid_actions": info["measured_invalid"],
        "decisions": info["measured_decisions"],
        "generated": generated,
        "resolved": resolved,
    }


def dijkstra_policy(env, decisions):
    return {
        d["packet_id"]: dijkstra_action(env, d["observation"])
        for d in decisions
    }


def dqn_policy(agent):
    def choose(_env, decisions):
        observations = np.stack([d["observation"] for d in decisions])
        actions = agent.greedy_batch(observations)
        return {d["packet_id"]: int(a) for d, a in zip(decisions, actions)}

    return choose


def summarize(results: list[dict], reference: list[dict] | None = None) -> dict:
    """Aggregate traces and compute paired delivery-latency gap when supplied."""
    latencies = np.asarray([r["latency_mean"] for r in results], dtype=float)
    finite = np.isfinite(latencies)
    delivered = sum(r["delivered"] for r in results)
    generated = sum(r["generated"] for r in results)
    invalid = sum(r["invalid_actions"] for r in results)
    decisions = sum(r["decisions"] for r in results)
    drop_counts = {
        cause: sum(r[f"drop_{cause}"] for r in results)
        for cause in ("buffer", "ttl", "lifetime")
    }
    total_drops = sum(drop_counts.values())
    output = {
        "latency_mean": (
            float(sum(r["latency_sum"] for r in results) / delivered)
            if delivered
            else float("nan")
        ),
        "latency_std": float(latencies[finite].std(ddof=1)) if finite.sum() > 1 else 0.0,
        "delivery_rate": delivered / generated if generated else float("nan"),
        "drop_rate": total_drops / generated if generated else float("nan"),
        "invalid_rate": invalid / decisions if decisions else 0.0,
    }
    for cause in ("buffer", "ttl", "lifetime"):
        output[f"drop_{cause}"] = int(drop_counts[cause])
        output[f"drop_{cause}_rate"] = (
            drop_counts[cause] / generated if generated else float("nan")
        )
    if reference is not None:
        ref_delivered = sum(r["delivered"] for r in reference)
        ref_latency_sum = sum(r["latency_sum"] for r in reference)
        output["gap_pct"] = (
            float((output["latency_mean"] / (ref_latency_sum / ref_delivered) - 1) * 100)
            if delivered and ref_delivered and ref_latency_sum != 0
            else float("nan")
        )
    return output
