"""Geometria i konwencje znaków obserwacji egocentrycznej (bez pygame)."""

import math

import numpy as np
import pytest

from slither.rl.observation import (
    DANGER_RANGE,
    FOOD_RANGE,
    N_SECTORS,
    OBS_SIZE,
    WALL_RANGE,
    build_observation,
    obs_slices,
    sector_index,
    to_ego,
)

SL = obs_slices()
BIG_BOX = (-10_000.0, 10_000.0, -10_000.0, 10_000.0)


def snap(angle=0.0, orbs=(), heads=(), segs=(), box=BIG_BOX, energy=100.0, length=5):
    return {
        "head": (0.0, 0.0),
        "half_size": (25.0, 25.0),
        "angle": angle,
        "energy": energy,
        "length": length,
        "last_boost": False,
        "orbs": np.array(orbs, dtype=float).reshape(-1, 3),
        "enemy_heads": np.array(heads, dtype=float).reshape(-1, 5),
        "enemy_segments": np.array(segs, dtype=float).reshape(-1, 4),
        "safe_box": box,
    }


def food_top(obs):
    return obs[SL["food_top"]].reshape(-1, 4)


def test_size_and_range():
    obs = build_observation(snap(orbs=[(100, 0, 20)], heads=[(200, 0, 1, 0, 3)], segs=[(200, 0, 25, 25)]))
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 1.0 + 1e-6)


def test_to_ego_heading_north_west_is_left():
    # Kurs na północ (ekran: y w dół -> kąt 3π/2). Zachód jest po lewej -> y' < 0.
    x, y = to_ego(-100.0, 0.0, 3 * math.pi / 2)
    assert abs(x) < 1e-9 and y == pytest.approx(-100.0)


def test_orb_straight_ahead():
    obs = build_observation(snap(orbs=[(100, 0, 20)]))
    cos_b, sin_b, dist, size = food_top(obs)[0]
    assert cos_b == pytest.approx(1.0) and sin_b == pytest.approx(0.0, abs=1e-6)
    assert dist == pytest.approx(100 / FOOD_RANGE) and size == pytest.approx(0.5)
    food = obs[SL["food_sec"]].reshape(N_SECTORS, 2)
    assert food[0, 0] == pytest.approx(1 - 100 / FOOD_RANGE)
    assert food[1:, 0].sum() == 0


def test_orb_on_right_has_positive_bearing():
    # Kurs na wschód, orb niżej na ekranie (+y) = po prawej.
    obs = build_observation(snap(orbs=[(0, 100, 20)]))
    assert food_top(obs)[0, 1] == pytest.approx(1.0)
    food = obs[SL["food_sec"]].reshape(N_SECTORS, 2)
    assert food[N_SECTORS // 4, 0] > 0  # sektor 90°


def test_rotation_invariance():
    # Ten sam układ względny przy dowolnym kursie daje tę samą obserwację (poza ścianami).
    a = 1.234
    rel = (150.0, -40.0)
    world = (rel[0] * math.cos(a) - rel[1] * math.sin(a), rel[0] * math.sin(a) + rel[1] * math.cos(a))
    o1 = build_observation(snap(angle=0.0, orbs=[(*rel, 20)]))
    o2 = build_observation(snap(angle=a, orbs=[(*world, 20)]))
    np.testing.assert_allclose(o1[SL["food_top"]], o2[SL["food_top"]], atol=1e-5)
    np.testing.assert_allclose(o1[SL["food_sec"]], o2[SL["food_sec"]], atol=1e-5)


def test_top_orbs_sorted_by_distance():
    obs = build_observation(snap(orbs=[(300, 0, 10), (50, 0, 40), (0, -120, 20)]))
    d = food_top(obs)[:3, 2]
    assert list(d) == sorted(d)
    assert food_top(obs)[1, 1] == pytest.approx(-1.0)  # drugi najbliższy: po lewej


def test_danger_uses_aabb_gap():
    obs = build_observation(snap(segs=[(60, 0, 25, 25)]))
    danger = obs[SL["danger"]]
    assert danger[0] == pytest.approx(1 - 10 / DANGER_RANGE)  # szczelina 60 − 50 = 10
    assert danger[1:].sum() == 0


def test_walls_rays():
    obs = build_observation(snap(box=(-100.0, 100.0, -50.0, 50.0)))
    walls = obs[SL["walls"]]
    assert walls[0] == pytest.approx(1 - 100 / WALL_RANGE)                 # na wprost (wschód)
    assert walls[N_SECTORS // 4] == pytest.approx(1 - 50 / WALL_RANGE)     # w prawo (południe)


def test_enemy_heading_relative():
    # Wróg przed nami jedzie w naszą stronę -> kierunek ego (−1, 0).
    obs = build_observation(snap(heads=[(200, 0, -1, 0, 3)]))
    en = obs[SL["enemies"]].reshape(-1, 6)
    assert en[0, 0] == pytest.approx(1.0) and en[0, 3] == pytest.approx(-1.0)
    assert en[0, 5] == pytest.approx(0.3)
    assert np.all(en[1:] == 0)


def test_sector_index_wraps():
    assert sector_index(0.0) == 0
    assert sector_index(-math.pi / 2) == N_SECTORS - N_SECTORS // 4
    assert sector_index(math.pi) == N_SECTORS // 2
