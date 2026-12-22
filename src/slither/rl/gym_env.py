"""Środowisko w stylu Gymnasium dla agenta PPO (bez zależności od gymnasium).

API: `reset(seed) -> (obs, info)`, `step(a) -> (obs, reward, terminated, truncated, info)`.
- terminated = śmierć w grze (ściana / wróg / głód),
- truncated  = limit klatek (nie jest śmiercią — PPO bootstrapuje wartość).

Akcja: indeks 0..5 = ruch (a % 3: 0 lewo, 1 prawo, 2 prosto) × boost (a // 3).
Każda decyzja jest powtarzana przez `frame_skip` klatek gry (action repeat).
Silnik gry jest używany bez zmian mechaniki.
"""

import contextlib
import os
import random
from dataclasses import dataclass, asdict

import numpy as np

from slither.game.main_game import MainGame
from slither.rl.observation import OBS_SIZE, build_observation, snapshot

N_ACTIONS = 6
ACTION_LABELS = ("lewo", "prawo", "prosto", "lewo+b", "prawo+b", "prosto+b")


def to_game_action(a):
    """Indeks akcji -> format silnika [lewo, prawo, prosto, boost]."""
    movement, boost = a % 3, a // 3
    game_action = [0, 0, 0, int(boost)]
    game_action[movement] = 1
    return game_action


@dataclass
class RewardConfig:
    orb: float = 1.0          # za każdego zjedzonego orba
    kill: float = 5.0         # za zabicie wroga (głowa wroga w naszym ciele)
    death: float = -10.0      # za śmierć (dowolna przyczyna)
    hunger: float = 0.0       # na decyzję (≤ 0); v1 = 0 — bez kary za głód

    def to_dict(self):
        return asdict(self)


class SlitherGymEnv:
    n_actions = N_ACTIONS
    obs_size = OBS_SIZE

    def __init__(self, frame_skip=4, max_frames=6000, reward=None):
        self.frame_skip = frame_skip
        self.max_frames = max_frames
        self.reward_cfg = reward or RewardConfig()
        # legacy_features=False: cechy starej obserwacji DQN liczone w Player.update są tu
        # zbędne (obserwacja z observation.py), a kosztowne.
        self.game = MainGame(headless=True, legacy_features=False)
        self._devnull = open(os.devnull, "w")  # gra drukuje "GAME OVER" itp. — wyciszamy
        self._last_boost = False
        self._reset_stats()

    def _reset_stats(self):
        self.frames = 0
        self.kills = 0
        self.ep_return = 0.0

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)       # gra losuje układ mapy z globalnego `random`
            np.random.seed(seed % 2**32)
        with contextlib.redirect_stdout(self._devnull):
            self.game.initialize()
        self._last_boost = False
        self._reset_stats()
        return self._obs(), {}

    def _obs(self):
        return build_observation(snapshot(self.game, self._last_boost))

    def step(self, a):
        a = int(a)
        game_action = to_game_action(a)
        self._last_boost = bool(a // 3)
        p = self.game.player
        orbs_before = p.orbs_eaten
        kills = 0
        dead = False
        with contextlib.redirect_stdout(self._devnull):
            for _ in range(self.frame_skip):
                # Trzymamy referencje (nie same id): id() zwolnionego wroga może dostać nowy
                # wróg utworzony w tej samej klatce, a wtedy porównanie id gubiło zabójstwo.
                enemies_before = list(self.game.enemies)
                _, dead, _ = self.game.play(game_action)
                self.frames += 1
                # Wróg znika z listy tylko, gdy zginął (gra podmienia go na nowego).
                alive = {id(e) for e in self.game.enemies}
                kills += sum(1 for e in enemies_before if id(e) not in alive)
                if dead or self.frames >= self.max_frames:
                    break
        orbs = p.orbs_eaten - orbs_before
        self.kills += kills

        cfg = self.reward_cfg
        reward = cfg.orb * orbs + cfg.kill * kills + cfg.hunger
        if dead:
            reward += cfg.death
        self.ep_return += reward

        terminated = bool(dead)
        truncated = (not terminated) and self.frames >= self.max_frames
        info = {}
        if terminated or truncated:
            info["episode"] = {
                "return": self.ep_return,
                "orbs": p.orbs_eaten,
                "kills": self.kills,
                "frames": self.frames,
                "length": len(p.segments),
                "energy": float(p.score),
                "death_cause": p.death_cause if terminated else "truncated",
            }
        return self._obs(), float(reward), terminated, truncated, info

    def close(self):
        self._devnull.close()
