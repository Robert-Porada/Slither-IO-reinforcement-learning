"""Integracja SlitherGymEnv z prawdziwym silnikiem gry."""

import math

import numpy as np
import pytest

from slither.rl.gym_env import N_ACTIONS, RewardConfig, SlitherGymEnv, to_game_action
from slither.rl.observation import OBS_SIZE


@pytest.fixture(scope="module")
def env():
    e = SlitherGymEnv(frame_skip=4, max_frames=40)
    yield e
    e.close()


def test_action_mapping():
    assert to_game_action(0) == [1, 0, 0, 0]
    assert to_game_action(1) == [0, 1, 0, 0]
    assert to_game_action(5) == [0, 0, 1, 1]


def test_reset_is_deterministic(env):
    o1, _ = env.reset(seed=123)
    o2, _ = env.reset(seed=123)
    np.testing.assert_array_equal(o1, o2)
    assert o1.shape == (OBS_SIZE,)


def test_right_action_increases_angle(env):
    env.reset(seed=1)
    a0 = env.game.player.movement_angle
    env.step(1)
    turned = (env.game.player.movement_angle - a0) % (2 * math.pi)
    assert turned == pytest.approx(4 * env.game.player.angle_delta)


def test_truncation_is_not_termination(env):
    env.reset(seed=5)
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(2)
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert info["episode"]["frames"] == 40
    assert info["episode"]["death_cause"] == "truncated"


def test_starvation_terminates_with_death_penalty():
    e = SlitherGymEnv(frame_skip=4, max_frames=100_000, reward=RewardConfig(death=-7.0))
    e.reset(seed=2)
    total = 0.0
    for _ in range(10_000):
        _, r, terminated, truncated, info = e.step(0)  # kręcenie w kółko -> głód (lub kolizja)
        total += r
        if terminated:
            break
    assert terminated and not truncated
    assert r <= -7.0 + 1.0 + 1e-9  # ostatni krok zawiera karę za śmierć
    assert info["episode"]["return"] == pytest.approx(total)
    e.close()


def test_n_actions():
    assert N_ACTIONS == 6
