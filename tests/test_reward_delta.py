"""Ekonomia nagrody Δscore (Krok 6, sekcja I: kontrola skali/clippingu).

Testuje czystą formułę clip(Δscore · coef, ±clip) na stałych z config — bez pygame.
Cel: średni orb (~25) ≈ REWARD_ORB (0.25), kill przycięty, boost mały ujemny.
"""

import numpy as np

from slither.game.config import (
    REWARD_DELTA_COEF,
    REWARD_DELTA_CLIP,
    REWARD_ORB,
    HUNGER_DECAY,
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


def test_hunger_penalises_passivity():
    """Głód zjada score (HUNGER_DECAY/klatkę), więc bezczynna klatka (sam drenaż, bez
    jedzenia) daje Δscore = −HUNGER_DECAY -> mały UJEMNY sygnał. To różnica względem
    czystego Δscore: bierność jest teraz karana (atak na 98% śmierci z głodu)."""
    idle = _delta_reward(-HUNGER_DECAY)
    assert idle < 0.0
    # mała kara, nie dominuje nad jedzeniem średniego orba
    assert abs(idle) < _delta_reward(25 - HUNGER_DECAY)
