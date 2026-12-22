"""Arena z jednym wężem = MainGame klatka w klatkę (te same losowania, ruch, orby, boty).

Dzięki temu tryby menu („oglądaj agenta") pokazują dokładnie świat z treningu i ewaluacji.
"""

import contextlib
import io
import math
import random

import numpy as np
import pytest

from slither.game.arena import Arena, ArenaSnake
from slither.game.config import PLAYER_SEGMENT_FILE_PATH
from slither.game.main_game import MainGame


def _state(player, orbs, enemies):
    return (
        (player.object_hitbox.x, player.object_hitbox.y, player.score, player.orbs_eaten),
        tuple((s.object_hitbox.x, s.object_hitbox.y) for s in player.segments),
        tuple((o.object_hitbox.x, o.object_hitbox.y, o.r) for o in orbs),
        tuple((e.object_hitbox.x, e.object_hitbox.y, len(e.segments)) for e in enemies),
    )


def _greedy(player, orbs, boost):
    """Skręt do najbliższego orba — liczone ze stanu, który w obu silnikach ma być identyczny."""
    hx, hy = player.object_hitbox.x, player.object_hitbox.y
    o = min(orbs, key=lambda o: (o.object_hitbox.x - hx) ** 2 + (o.object_hitbox.y - hy) ** 2)
    target = math.atan2(o.object_hitbox.y - hy, o.object_hitbox.x - hx)
    diff = (target - player.movement_angle + math.pi) % (2 * math.pi) - math.pi
    move = 1 if diff > 0.1 else (0 if diff < -0.1 else 2)
    action = [0, 0, 0, int(boost)]
    action[move] = 1
    return action


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_single_snake_arena_matches_main_game(seed):
    boosts = np.random.RandomState(seed).rand(6000) < 0.1

    random.seed(seed)
    game = MainGame(headless=True, legacy_features=False)
    with contextlib.redirect_stdout(io.StringIO()):
        game.initialize()
    reference = []
    for boost in boosts:
        a = _greedy(game.player, game.orbs, boost)
        with contextlib.redirect_stdout(io.StringIO()):
            _, dead, _ = game.play(a)
        reference.append((a, _state(game.player, game.orbs, game.enemies), dead))
        if dead:
            break

    random.seed(seed)
    snake = ArenaSnake("agent", PLAYER_SEGMENT_FILE_PATH)
    arena = Arena([snake])
    arena.reset()
    for frame, (boost, (ref_action, expected, expected_dead)) in enumerate(zip(boosts, reference)):
        body = snake.body  # po śmierci arena oznacza węża jako martwego, ciało zostaje
        a = _greedy(body, arena.orbs, boost)
        assert a == ref_action, f"inna akcja w klatce {frame}"
        died = arena.step([a])
        assert bool(died) == expected_dead
        orbs = arena.orbs
        if died:  # arena dodatkowo zamienia segmenty martwego węża w orby (na końcu listy)
            orbs = orbs[: len(expected[2])]
        assert _state(body, orbs, arena.enemies) == expected, f"rozjazd w klatce {frame}"
    assert len(reference) > 500  # test ma sens tylko, jeśli wąż trochę pożył


def test_snake_killed_by_other_snake_credits_killer():
    random.seed(0)
    a, b = ArenaSnake("a", PLAYER_SEGMENT_FILE_PATH), ArenaSnake("b", PLAYER_SEGMENT_FILE_PATH)
    arena = Arena([a, b])
    arena.reset()
    arena.enemies.clear()  # bez botów: interesuje nas tylko zderzenie a z b
    # Ustaw a tuż przed ciałem b i jedź prosto w nie.
    straight = [0, 0, 1, 0]
    for _ in range(5):
        arena.step([straight, straight])
    seg = b.body.segments[-1].object_hitbox
    a.body.object_hitbox.x, a.body.object_hitbox.y = seg.x, seg.y + 8
    energy_before = b.body.score
    died = arena.step([straight, straight])
    assert died == [a]
    assert not a.alive and a.deaths == 1 and a.last_death_cause == "enemy"
    assert b.kills == 1
    assert b.body.score > energy_before + 50  # +100 za kill minus głód


def test_ppo_controller_in_arena_matches_gym_env():
    """Agent PPO grany w Arenie przeżywa ten sam epizod co w środowisku treningowym."""
    from slither.paths import MODELS_DIR
    from slither.rl.controllers import arena_episode
    from slither.rl.gym_env import SlitherGymEnv
    from slither.rl.ppo import load_policy
    from slither.rl.zoo import BY_KEY

    path = MODELS_DIR / "ppo_E5.pt"
    if not path.exists():
        pytest.skip("brak models/ppo_E5.pt")
    seed, max_frames = 10000, 2000
    policy = load_policy(path)
    env = SlitherGymEnv(max_frames=max_frames)
    obs, _ = env.reset(seed=seed)
    random.seed(seed + 7_777_777)
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        if terminated or truncated:
            break
    expected = info["episode"]
    got = arena_episode(BY_KEY["ppo_E5"], seed, max_frames)
    assert (got["orbs"], got["frames"], got["death_cause"]) == (
        expected["orbs"], expected["frames"], expected["death_cause"])
