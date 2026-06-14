"""Ekonomia nagrody Δscore w modelu energii (Krok 6, sekcja I: kontrola skali/clippingu).

Testuje czystą formułę clip(Δscore · coef, ±clip) na stałych z config — bez pygame.
Δscore = zmiana energii: orb dolewa r·ORB_ENERGY_PER_RADIUS, głód zjada HUNGER_DECAY/klatkę.
Cel: średni orb (~25) ≈ REWARD_ORB (0.25), bierność lekko ujemna.
"""

import numpy as np

from slither.game.config import (
    REWARD_DELTA_COEF,
    REWARD_DELTA_CLIP,
    REWARD_ORB,
    HUNGER_DECAY,
    ORB_ENERGY_PER_RADIUS,
)


def _delta_reward(delta_score):
    return float(np.clip(delta_score * REWARD_DELTA_COEF, -REWARD_DELTA_CLIP, REWARD_DELTA_CLIP))


def _orb_delta(r):
    """Przyrost energii ze zjedzenia orba rozmiaru r (minus głód tej klatki)."""
    return r * ORB_ENERGY_PER_RADIUS - HUNGER_DECAY


def test_average_orb_matches_event_scale():
    """Orb średniego rozmiaru (~25) daje nagrodę ~REWARD_ORB — ta sama skala co event."""
    assert abs(_delta_reward(_orb_delta(25)) - REWARD_ORB) < 0.02


def test_orb_size_is_proportional():
    """Większy orb = większa nagroda (Δscore proporcjonalny do rozmiaru, w przeciwieństwie
    do płaskiego REWARD_ORB w trybie event)."""
    assert _delta_reward(_orb_delta(10)) < _delta_reward(_orb_delta(25)) < _delta_reward(_orb_delta(40))


def test_extreme_jump_is_clipped():
    """Skrajny skok energii jest przycięty do REWARD_DELTA_CLIP (cel TD pozostaje O(1))."""
    assert _delta_reward(10_000) == REWARD_DELTA_CLIP
    assert _delta_reward(-10_000) == -REWARD_DELTA_CLIP


def test_hunger_penalises_passivity():
    """Głód zjada energię (HUNGER_DECAY/klatkę), więc bezczynna klatka (sam głód, bez jedzenia)
    daje Δscore = −HUNGER_DECAY -> mały UJEMNY sygnał. Bierność jest karana (atak na śmierć
    z głodu), ale kara nie dominuje nad jedzeniem średniego orba."""
    idle = _delta_reward(-HUNGER_DECAY)
    assert idle < 0.0
    assert abs(idle) < _delta_reward(_orb_delta(25))
