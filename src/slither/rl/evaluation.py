"""Wspólny protokół ewaluacji dla wszystkich polityk (heurystyki i PPO).

Epizod = świeża gra z ustalonym seedem (domyślnie 10000..10099 — rozłączne z treningiem),
limit klatek jak w treningu. Epizody liczone równolegle w puli procesów; każdy proces ma
własną instancję gry, więc globalny `random` gry nie miesza się między epizodami.

Polityka podawana jako picklowalna specyfikacja:
- ("heuristic", nazwa)            — z `slither.rl.heuristics.POLICIES`,
- ("ppo", ścieżka_do_checkpointu)  — deterministyczny argmax sieci aktora,
- ("agent", klucz_z_zoo)           — dowolny agent z `slither.rl.zoo` (także stary DQN,
                                     który decyduje co klatkę) grany w Arenie z 1 wężem.
"""

import multiprocessing as mp
from collections import Counter

import numpy as np

EVAL_SEED_BASE = 10000

_worker = {}


def make_policy(spec):
    kind, arg = spec
    if kind == "heuristic":
        from slither.rl.heuristics import POLICIES
        return POLICIES[arg]
    if kind == "ppo":
        from slither.rl.ppo import load_policy
        return load_policy(arg)
    raise ValueError(f"Nieznany typ polityki: {kind}")


def _init_worker(spec, env_kwargs):
    from slither.rl.gym_env import SlitherGymEnv
    if spec[0] in ("ppo", "agent"):
        import torch
        torch.set_num_threads(1)
    if spec[0] == "agent":
        from slither.rl.zoo import BY_KEY
        _worker["agent"] = BY_KEY[spec[1]]
        _worker["max_frames"] = env_kwargs.get("max_frames", 6000)
        return
    _worker["env"] = SlitherGymEnv(**env_kwargs)
    _worker["policy"] = make_policy(spec)


def _run_episode(seed):
    import random
    if "agent" in _worker:
        from slither.rl.controllers import arena_episode
        ep = arena_episode(_worker["agent"], seed, _worker["max_frames"])
        ep["seed"] = seed
        return ep
    env, policy = _worker["env"], _worker["policy"]
    obs, _ = env.reset(seed=seed)
    random.seed(seed + 7_777_777)  # osobny strumień dla polityki losowej, ale odtwarzalny
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        if terminated or truncated:
            ep = dict(info["episode"])
            ep["seed"] = seed
            return ep


def run_episodes(spec, n_episodes=100, seed_base=EVAL_SEED_BASE, n_workers=10, **env_kwargs):
    """Zwraca listę słowników epizodów (orbs, kills, frames, death_cause, ...)."""
    seeds = [seed_base + i for i in range(n_episodes)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers, initializer=_init_worker, initargs=(spec, env_kwargs)) as pool:
        return pool.map(_run_episode, seeds, chunksize=1)


def iqm(xs):
    """Interquartile mean: średnia ze środkowych 50% obserwacji."""
    a = np.sort(np.asarray(xs, dtype=float))
    n = len(a)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(a[lo:hi].mean()) if hi > lo else float(a.mean())


def bootstrap_ci(xs, stat=np.mean, n_boot=2000, alpha=0.05, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    a = np.asarray(xs, dtype=float)
    boots = [stat(rng.choice(a, size=len(a), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def summarize(episodes, max_frames):
    orbs = [e["orbs"] for e in episodes]
    kills = [e["kills"] for e in episodes]
    frames = [e["frames"] for e in episodes]
    causes = Counter(e["death_cause"] for e in episodes)
    n = len(episodes)
    return {
        "n": n,
        "orbs_mean": float(np.mean(orbs)),
        "orbs_ci95": bootstrap_ci(orbs),
        "orbs_iqm": iqm(orbs),
        "orbs_median": float(np.median(orbs)),
        "orbs_max": int(np.max(orbs)),
        "kills_mean": float(np.mean(kills)),
        "frames_mean": float(np.mean(frames)),
        "survival_rate": sum(1 for f in frames if f >= max_frames) / n,
        "length_mean": float(np.mean([e["length"] for e in episodes])),
        "death_causes": {k: v / n for k, v in causes.most_common()},
    }


def format_summary(name, s):
    lo, hi = s["orbs_ci95"]
    causes = ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["death_causes"].items())
    return (
        f"{name:22s} orby/ep {s['orbs_mean']:7.1f} [{lo:6.1f}, {hi:6.1f}]  IQM {s['orbs_iqm']:6.1f}  "
        f"med {s['orbs_median']:5.0f}  max {s['orbs_max']:4d} | kills {s['kills_mean']:4.2f} | "
        f"przeżycie {100 * s['survival_rate']:3.0f}% | klatki {s['frames_mean']:6.0f} | {causes}"
    )
