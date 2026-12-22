"""Sanity / testy jednostkowe geometrii ray castingu (Krok 1, sekcja I protokołu).

Tanie, deterministyczne kontrole bez treningu i bez pygame — `raycast` jest czystą
geometrią. Sprawdzamy: rozmiar i zakres wektora, kodowanie odległości, oraz trzy
scenariusze z planu (orb przed głową; brak obiektów; ściana z prawej).
"""

import numpy as np

from slither.rl.dqn.raycast import (
    CH_ENEMY,
    CH_ORB,
    CH_WALL,
    N_RAYS,
    RAY_STATE_SIZE,
    cast_rays,
)

# Parametry świata jak w środowisku (WINDOW_DIMS=(1024,768), WALL_PADDING=70).
HALF_W = 1024 + 70
HALF_H = 768 + 70
RAY_RANGE = float(np.hypot(1024, 768))  # ~1280


def _cast(head=(0.0, 0.0), move_angle=0.0, orbs=(), enemies=()):
    return cast_rays(head, move_angle, list(orbs), list(enemies), HALF_W, HALF_H, RAY_RANGE)


def test_state_size_and_range():
    """Wektor ma 36 cech, wszystkie w [0, 1] (także z obiektami w wielu kanałach)."""
    orbs = [(100.0, 0.0, 12.0), (0.0, -200.0, 8.0)]
    enemies = [(0.0, 150.0, 25.0)]
    v = _cast(orbs=orbs, enemies=enemies)
    assert v.shape == (RAY_STATE_SIZE,) == (36,)
    assert np.all(v >= 0.0) and np.all(v <= 1.0)


def test_no_objects_zero_obstacle_channels():
    """Bez orbów i wrogów kanały orb/wróg są dokładnie 0; ściany pozostają w [0,1]."""
    v = _cast()
    orb_ch = v[CH_ORB::3]
    enemy_ch = v[CH_ENEMY::3]
    wall_ch = v[CH_WALL::3]
    assert np.all(orb_ch == 0.0)
    assert np.all(enemy_ch == 0.0)
    assert np.all((wall_ch >= 0.0) & (wall_ch <= 1.0))


def test_orb_straight_ahead_frontal_ray_strong():
    """Orb tuż przed głową -> kanał orb promienia czołowego (0) bliski 1 i maksymalny.

    move_angle=0 -> promień 0 ma kierunek (cos0, sin0) = (1, 0) = +x. Orb stawiamy
    blisko na osi +x (środek tuż za głową), więc trafienie jest prawie przy głowie.
    """
    r = 12.0
    orb = (r + 5.0, 0.0, r)  # środek bardzo blisko, na wprost
    v = _cast(move_angle=0.0, orbs=[orb])
    orb_ch = v[CH_ORB::3]
    front = orb_ch[0]
    assert front > 0.99  # tuż przy głowie -> ~1
    assert front == orb_ch.max()  # promień czołowy najsilniejszy


def test_distance_encoding_linear():
    """Kodowanie odległości v = 1 − d/range dla obiektu na wprost (d = dystans wejścia)."""
    r = 10.0
    d_center = 400.0
    orb = (d_center, 0.0, r)  # na osi +x
    v = _cast(move_angle=0.0, orbs=[orb])
    d_hit = d_center - r  # wejście w okrąg
    expected = 1.0 - d_hit / RAY_RANGE
    assert abs(v[CH_ORB] - expected) < 1e-9  # promień 0 (czołowy) trafia orb


def test_wall_right_stronger_than_left():
    """Głowa blisko prawej ściany, twarzą w prawo (+x): kanał ściany promienia czołowego
    (w prawo) jest dużo silniejszy niż promienia wstecznego (w lewo)."""
    head = (HALF_W - 100.0, 0.0)  # 100 px od prawej ściany
    v = _cast(head=head, move_angle=0.0)  # promień 0 -> +x (prawo), promień n/2 -> -x (lewo)
    wall_ch = v[CH_WALL::3]
    right_ray = wall_ch[0]
    left_ray = wall_ch[N_RAYS // 2]
    assert right_ray > left_ray
    assert right_ray > 0.9  # 100 px od ściany -> 1 − 100/1280 ≈ 0.92
