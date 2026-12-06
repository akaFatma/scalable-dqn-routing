"""Fixed test scenarios + evaluation of any policy on them."""

import numpy as np


def make_scenarios(n_nodes: int, n: int, seed: int) -> list[dict]:
    """A scenario = (source, destination, seed of the background-load trajectory).
    Same (n_nodes, n, seed) -> same list, so every method is tested on the same scenarios."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        src, dst = (int(x) for x in rng.choice(n_nodes, size=2, replace=False))
        out.append({"src": src, "dst": dst, "load_seed": int(rng.integers(0, 2**31 - 1))})
    return out


def run_episode(env, policy, scenario: dict) -> dict:
    obs, info = env.reset(options=scenario)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(env, obs, info))
        done = term or trunc
    return {
        "latency": info["latency"],
        "delivered": bool(info["delivered"]),
        "hops": info["hops"],
        "n_invalid": info["n_invalid"],
    }


def evaluate(env, policy, scenarios: list[dict]) -> list[dict]:
    return [run_episode(env, policy, sc) for sc in scenarios]


def summarize(results: list[dict], reference: list[dict] | None = None) -> dict:
    """Mean latency, delivery rate, invalid-action rate and (if a reference is given) the gap
    to the reference in %, computed on the scenarios delivered by BOTH (paired comparison):
        gap = (sum latency - sum latency_ref) / sum latency_ref * 100
    """
    lat = np.array([r["latency"] for r in results])
    ok = np.array([r["delivered"] for r in results])
    hops = np.array([r["hops"] for r in results])
    inv = np.array([r["n_invalid"] for r in results])
    out = {
        "latency_mean": float(lat[ok].mean()) if ok.any() else float("nan"),
        "delivery_rate": float(ok.mean()),
        "invalid_rate": float(inv.sum() / max(hops.sum(), 1)),
    }
    if reference is not None:
        lat_ref = np.array([r["latency"] for r in reference])
        ok_ref = np.array([r["delivered"] for r in reference])
        both = ok & ok_ref
        out["gap_pct"] = (
            float((lat[both].sum() - lat_ref[both].sum()) / lat_ref[both].sum() * 100.0)
            if both.any()
            else float("nan")
        )
    return out
