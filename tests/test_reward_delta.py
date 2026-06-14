"""Ekonomia nagrody Δscore (Krok 6, sekcja I: kontrola skali/clippingu).

Testuje czystą formułę clip(Δscore · coef, ±clip) na stałych z config — bez pygame.
Cel: średni orb (~25) ≈ REWARD_ORB (0.25), kill przycięty, boost mały ujemny.
"""

import numpy as np

from slither.game.config import (
    REWARD_DELTA_COEF,
    REWARD_DELTA_CLIP,
    REWARD_ORB,
)


def _delta_reward(delta_score):
    return float(np.clip(delta_score * REWARD_DELTA_COEF, -REWARD_DELTA_CLIP, REWARD_DELTA_CLIP))


def test_average_orb_matches_event_scale():
    """Orb średniego rozmiaru (~25) daje nagrodę ~REWARD_ORB — ta sama skala co event."""
    assert abs(_delta_reward(25) - REWARD_ORB) < 1e-9


def test_orb_size_is_proportional():
    """Większy orb = większa nagroda (Δscore proporcjonalny do rozmiaru, w przeciwieństwie
    do płaskiego REWARD_ORB w trybie event)."""
    assert _delta_reward(10) < _delta_reward(25) < _delta_reward(40)


def test_kill_is_clipped():
    """Skok +100 za zabicie jest przycięty do REWARD_DELTA_CLIP (nie wysadza celu TD)."""
    assert _delta_reward(100) == REWARD_DELTA_CLIP


def test_boost_small_negative():
    """Boost (−1 score/klatkę) daje mały ujemny sygnał, nie dominuje nad jedzeniem."""
    assert _delta_reward(-1) == -REWARD_DELTA_COEF
    assert abs(_delta_reward(-1)) < _delta_reward(10)


def test_idle_is_zero():
    """Bez zmiany wyniku nagroda = 0 — czysty Δscore NIE karze bierności (score nie maleje
    z czasem). Dokumentuje znane ograniczenie: sam Δscore nie adresuje śmierci z głodu."""
    assert _delta_reward(0) == 0.0
