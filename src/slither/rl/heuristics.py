"""Polityki odniesienia (bez uczenia) do porównań z agentem RL.

Każda polityka: `policy(obs, env) -> akcja 0..5` (konwencja z gym_env).
- random     — losowy ruch, bez boosta,
- greedy     — skręt do najbliższego orba (pełny stan gry),
- potential  — pole potencjałów: orby przyciągają, segmenty wrogów i ściany odpychają
               (pełny stan gry),
- obs_only   — tylko wektor obserwacji: kierunek do najbliższego orba + omijanie
               zagrożeń z sektorów. Test, czy obserwacja niesie potrzebną informację.
"""

import math
import random

import numpy as np

from slither.rl.observation import N_SECTORS, SECTOR_WIDTH, obs_slices

LEFT, RIGHT, STRAIGHT = 0, 1, 2


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _steer(env, rel_angle):
    """Namiar względny (rad, > 0 = w prawo) -> akcja; martwa strefa = pół skrętu na decyzję."""
    dead_zone = env.game.player.angle_delta * env.frame_skip / 2
    if rel_angle > dead_zone:
        return RIGHT
    if rel_angle < -dead_zone:
        return LEFT
    return STRAIGHT


def _head(game):
    p = game.player
    return p.object_hitbox.x + p.w / 2, p.object_hitbox.y + p.h / 2


def random_policy(obs, env):
    return random.randint(0, 2)


def greedy_policy(obs, env):
    g = env.game
    hx, hy = _head(g)
    o = min(
        g.orbs,
        key=lambda o: (o.object_hitbox.x + o.r / 2 - hx) ** 2 + (o.object_hitbox.y + o.r / 2 - hy) ** 2,
    )
    target = math.atan2(o.object_hitbox.y + o.r / 2 - hy, o.object_hitbox.x + o.r / 2 - hx)
    return _steer(env, _wrap(target - g.player.movement_angle))


def potential_policy(obs, env):
    """Ręcznie strojone pole potencjałów (wersja z pomiarów 2026-12-22)."""
    g = env.game
    hx, hy = _head(g)
    fx = fy = 0.0
    for o in g.orbs:
        dx = o.object_hitbox.x + o.r / 2 - hx
        dy = o.object_hitbox.y + o.r / 2 - hy
        d2 = dx * dx + dy * dy + 1
        w = o.r / d2
        d = math.sqrt(d2)
        fx += w * dx / d
        fy += w * dy / d
    for e in g.enemies:
        for sg in [e] + e.segments:
            dx = sg.object_hitbox.x + 25 - hx
            dy = sg.object_hitbox.y + 25 - hy
            d = math.hypot(dx, dy) + 1
            if d < 220:
                w = 40.0 * (1 / d - 1 / 220) / d
                fx -= w * dx / d * 300
                fy -= w * dy / d * 300
    half_w = g.window_dims[0] + 70
    half_h = g.window_dims[1] + 70
    m = 150
    for dist, (ux, uy) in [
        (half_w - hx - 25, (1, 0)),
        (hx + half_w - 25, (-1, 0)),
        (half_h - hy - 25, (0, 1)),
        (hy + half_h - 25, (0, -1)),
    ]:
        if dist < m:
            w = (1 / max(dist, 1) - 1 / m) * 3
            fx -= w * ux
            fy -= w * uy
    return _steer(env, _wrap(math.atan2(fy, fx) - g.player.movement_angle))


_SL = obs_slices()
_SECTOR_BEARINGS = np.array([_wrap(k * SECTOR_WIDTH) for k in range(N_SECTORS)])


def obs_only_policy(obs, env):
    """Tylko obserwacja: cel = najbliższy orb; zagrożenia/ściany odpychają wektorowo."""
    top = obs[_SL["food_top"]].reshape(-1, 4)
    fx, fy = float(top[0, 0]), float(top[0, 1])  # kierunek do najbliższego orba (ego)
    # Odpychanie: każdy sektor zagrożenia / ściany pcha w przeciwną stronę, silnie nieliniowo.
    danger = obs[_SL["danger"]]
    walls = obs[_SL["walls"]]
    push = 3.0 * danger ** 4 + 3.0 * np.clip((walls - 0.75) / 0.25, 0, 1) ** 2
    fx -= float(np.sum(push * np.cos(_SECTOR_BEARINGS)))
    fy -= float(np.sum(push * np.sin(_SECTOR_BEARINGS)))
    return _steer(env, math.atan2(fy, fx))


POLICIES = {
    "random": random_policy,
    "greedy": greedy_policy,
    "potential": potential_policy,
    "obs_only": obs_only_policy,
}
