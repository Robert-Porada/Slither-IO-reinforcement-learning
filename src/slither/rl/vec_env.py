"""Równoległe środowiska w osobnych procesach (minimalny odpowiednik SubprocVecEnv).

Interfejs (używany przez `ppo.train`):
- `reset() -> obs (n_envs, obs_size)`
- `step(actions) -> (obs, rewards, terminated, truncated, infos)`
  Epizody resetują się automatycznie; dla zakończonego epizodu `infos[i]` zawiera
  `final_obs` (obserwacja PRZED resetem — do bootstrapu przy truncated) oraz `episode`.

Seedy treningowe: `seed_base + i * 100_000 + nr_epizodu` — z dala od seedów ewaluacji.
"""

import multiprocessing as mp
import os

import numpy as np


def _worker(remote, env_kwargs, seed):
    from slither.rl.gym_env import SlitherGymEnv

    env = SlitherGymEnv(**env_kwargs)
    episode = 0
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                if terminated or truncated:
                    info["final_obs"] = obs
                    episode += 1
                    obs, _ = env.reset(seed=seed + episode)
                remote.send((obs, reward, terminated, truncated, info))
            elif cmd == "reset":
                obs, _ = env.reset(seed=seed + episode)
                remote.send(obs)
            elif cmd == "close":
                break
    finally:
        env.close()
        remote.close()


class SubprocVecEnv:
    def __init__(self, n_envs, seed_base, env_kwargs):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        ctx = mp.get_context("spawn")
        self.n_envs = n_envs
        self.remotes, self.procs = [], []
        for i in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, env_kwargs, seed_base + i * 100_000), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        results = [r.recv() for r in self.remotes]
        obs, rewards, terminated, truncated, infos = zip(*results)
        return (
            np.stack(obs),
            np.array(rewards, dtype=np.float32),
            np.array(terminated, dtype=bool),
            np.array(truncated, dtype=bool),
            list(infos),
        )

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)
