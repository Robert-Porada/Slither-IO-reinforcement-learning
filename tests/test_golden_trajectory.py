"""Strażnik mechaniki gry: odtworzenie nagranych trajektorii musi dać bit-identyczny stan.

Dane w `tests/data/golden_trajectories.json` wygenerowano na kodzie gry SPRZED optymalizacji
wydajności (akcje: polityka PPO E3b + polityka losowa + ciągły skręt; śmierci od ściany,
wroga i głodu, zabójstwa wrogów, ciało do ~115 segmentów). Dla każdej klatki liczony jest
łańcuchowy hash pełnego stanu (gracz, segmenty, orby w kolejności listy, wrogowie, flagi
śmierci), a na końcu hash `random.getstate()` — więc wykryta zostanie każda zmiana stanu
w dowolnej klatce oraz każda zmiana liczby/kolejności wywołań globalnego `random`.

Regeneracja (TYLKO na kodzie referencyjnym, gdy mechanika zmienia się celowo):
    python tests/test_golden_trajectory.py <actions.json>
"""

import contextlib
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.game.main_game import MainGame
from slither.rl.gym_env import SlitherGymEnv, to_game_action

DATA = Path(__file__).resolve().parent / "data" / "golden_trajectories.json"
FRAME_SKIP = 4
CHECKPOINT_EVERY = 25  # klatek; łańcuch hashy i tak obejmuje każdą klatkę


def _rect(r):
    return (r.x, r.y, r.w, r.h)


def _core_state(game):
    p = game.player
    return (
        _rect(p.object_hitbox), float(p.movement_angle), tuple(float(v) for v in p.movement_vector),
        float(p.score), float(p.reward), p.player_speed, p.frame_iteration, p.orbs_eaten,
        p.death_cause, game.game_over,
        tuple(_rect(s.object_hitbox) for s in p.segments),
        tuple((_rect(o.object_hitbox), o.r) for o in game.orbs),
        tuple(
            (_rect(e.object_hitbox), tuple(float(v) for v in e.movement_vector), e.score,
             tuple(_rect(s.object_hitbox) for s in e.segments))
            for e in game.enemies
        ),
    )


def _legacy_state(game):
    """Cechy liczone w Player.update tylko dla starej obserwacji DQN (SlitherEnv)."""
    p = game.player
    floats = lambda xs: tuple(float(v) for v in xs)
    return (
        tuple(floats(pos) for pos in p.closest_orbs_pos),
        tuple((_rect(o.object_hitbox), o.r) for o in p.closest_orbs),
        floats(p.closest_enemy_segments_pos),
        floats(p.distance_from_walls),
    )


class _Chain:
    def __init__(self):
        self.h = b""
        self.checkpoints = []
        self.n = 0

    def add(self, payload):
        self.h = hashlib.blake2b(self.h + repr(payload).encode(), digest_size=8).digest()
        self.n += 1
        if self.n % CHECKPOINT_EVERY == 0:
            self.checkpoints.append(self.h.hex())

    def result(self):
        return {"frames": self.n, "checkpoints": self.checkpoints, "final": self.h.hex()}


def _random_state_hash():
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()[:16]


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)


def run_game(ep, game=None, legacy=True):
    """Odtwarza akcje klatka po klatce bezpośrednio na MainGame.

    legacy=False haszuje tylko stan gry (bez cech starej obserwacji DQN), dla gry z
    `legacy_features=False` — tak jak używa jej SlitherGymEnv.
    """
    game = game or MainGame(headless=True)
    chain = _Chain()
    _seed(ep["seed"])
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        game.initialize()
        for a in ep["actions"]:
            for _ in range(FRAME_SKIP):
                _, dead, _ = game.play(to_game_action(int(a)))
                chain.add((_core_state(game), _legacy_state(game)) if legacy else _core_state(game))
                if dead:
                    break
    return {**chain.result(), "random": _random_state_hash()}


def run_env(ep):
    """Odtwarza decyzje przez SlitherGymEnv (frame skip, obserwacja, nagroda, info)."""
    env = SlitherGymEnv(frame_skip=FRAME_SKIP, max_frames=6000)
    chain = _Chain()
    obs, _ = env.reset(seed=ep["seed"])
    chain.add(obs.tobytes())
    for a in ep["actions"]:
        obs, reward, terminated, truncated, info = env.step(int(a))
        chain.add((obs.tobytes(), reward, terminated, truncated, sorted(info.get("episode", {}).items())))
    env.close()
    return {**chain.result(), "random": _random_state_hash()}


def _episodes():
    if __name__ == "__main__" and not DATA.exists():  # pierwsza generacja danych
        return []
    return json.loads(DATA.read_text())["episodes"]


def _ids():
    return [f"{e['kind']}-{e['seed']}-{e['death_cause']}" for e in _episodes()]


@pytest.fixture(scope="module")
def game():
    return MainGame(headless=True)


@pytest.mark.parametrize("ep", _episodes(), ids=_ids())
def test_game_trajectory_is_bit_identical(ep, game):
    got = run_game(ep, game)
    want = ep["game"]
    assert got["frames"] == want["frames"]
    for i, (g, w) in enumerate(zip(got["checkpoints"], want["checkpoints"])):
        assert g == w, f"stan rozjechał się w klatkach {i * CHECKPOINT_EVERY}..{(i + 1) * CHECKPOINT_EVERY}"
    assert got["final"] == want["final"]
    assert got["random"] == want["random"], "zmieniła się sekwencja wywołań globalnego `random`"


@pytest.mark.parametrize("ep", _episodes(), ids=_ids())
def test_game_without_legacy_features_is_bit_identical(ep):
    got = run_game(ep, MainGame(headless=True, legacy_features=False), legacy=False)
    assert got == ep["game_core"]


@pytest.mark.parametrize("ep", _episodes(), ids=_ids())
def test_env_trajectory_is_bit_identical(ep):
    got = run_env(ep)
    assert got == ep["env"]


def generate(actions_path):
    """Nagrywa dane referencyjne z pliku akcji [{kind, seed, actions, episode}, ...]."""
    wanted = {("e3b", 10004), ("e3b", 20003), ("e3b", 20011), ("random", 30000), ("random", 30001),
              ("random", 30002), ("random", 30003), ("left", 40000), ("left", 40001)}
    episodes = []
    for src in json.loads(Path(actions_path).read_text()):
        if (src["kind"], src["seed"]) not in wanted:
            continue
        ep = {"kind": src["kind"], "seed": src["seed"], "death_cause": src["episode"]["death_cause"],
              "kills": src["episode"]["kills"], "length": src["episode"]["length"],
              "actions": "".join(str(a) for a in src["actions"])}
        ep["game"] = run_game(ep)
        ep["game_core"] = run_game(ep, legacy=False)
        ep["env"] = run_env(ep)
        episodes.append(ep)
        print(ep["kind"], ep["seed"], ep["death_cause"], ep["game"]["frames"], "klatek")
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text(json.dumps({"frame_skip": FRAME_SKIP, "episodes": episodes}, indent=1))


if __name__ == "__main__":
    generate(sys.argv[1])
