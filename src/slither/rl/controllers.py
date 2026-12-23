"""Sterowniki węży w Arenie: każdy agent z `zoo` dostaje tu obserwację w swoim formacie.

`controller.act(arena, snake)` jest wołane co klatkę i zwraca akcję silnika
[lewo, prawo, prosto, boost]. Agent widzi świat z perspektywy swojego węża: boty i pozostałe
węże są dla niego „wrogami" (pozycja, kurs, prędkość, segmenty), tak jak boty w treningu.
"""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from slither.rl.gym_env import to_game_action
from slither.rl.observation import build_observation, snapshot

PPO_FRAME_SKIP = 4  # jak w treningu PPO: jedna decyzja na 4 klatki


def perspective(arena, snake):
    """Widok gry z perspektywy `snake` (interfejs `MainGame` czytany przez obserwację)."""
    others = arena.enemies + [s.body for s in arena.snakes if s.alive and s is not snake]
    return SimpleNamespace(
        player=snake.body, enemies=others, orbs=arena.orbs, walls=arena.walls,
        window_dims=arena.window_dims,
    )


class PPOController:
    """Deterministyczny argmax aktora; decyzja co 4 klatki (action repeat jak w treningu)."""

    def __init__(self, path):
        from slither.rl.ppo import load_model
        self.model = load_model(path)
        self.reset()

    def reset(self):
        self.frame = 0
        self.action = 2
        self.obs = None
        self.pose = None  # (x, y, kurs) środka głowy w chwili liczenia `obs` — do nakładki

    def act(self, arena, snake):
        if self.frame % PPO_FRAME_SKIP == 0:
            last_boost = bool(self.action // 3) if self.frame else False
            self.obs = build_observation(snapshot(perspective(arena, snake), last_boost))
            b = snake.body
            self.pose = (b.object_hitbox.x + b.w / 2, b.object_hitbox.y + b.h / 2, b.movement_angle)
            with torch.no_grad():
                logits = self.model.actor(torch.as_tensor(self.obs, dtype=torch.float32))
            self.action = int(logits.argmax().item())
        self.frame += 1
        return to_game_action(self.action)


class HeuristicController:
    def __init__(self, name):
        from slither.rl.heuristics import POLICIES
        self.policy = POLICIES[name]
        self.reset()

    def reset(self):
        self.frame = 0
        self.action = 2

    def act(self, arena, snake):
        if self.frame % PPO_FRAME_SKIP == 0:
            env = SimpleNamespace(game=perspective(arena, snake), frame_skip=PPO_FRAME_SKIP)
            self.action = self.policy(None, env)
        self.frame += 1
        return to_game_action(self.action)


def _mlp_from_state_dict(state_dict):
    """Sieć Q starego DQN: warstwy linear1..linearN z ReLU pomiędzy (rozmiary z wag)."""
    names = sorted({k.split(".")[0] for k in state_dict}, key=lambda n: int(n.replace("linear", "")))
    layers = []
    for i, name in enumerate(names):
        out_f, in_f = state_dict[f"{name}.weight"].shape
        layers.append(nn.Linear(in_f, out_f))
        if i < len(names) - 1:
            layers.append(nn.ReLU())
    net = nn.Sequential(*layers)
    net.load_state_dict({
        f"{2 * i}.{param}": state_dict[f"{name}.{param}"]
        for i, name in enumerate(names) for param in ("weight", "bias")
    })
    return net.eval()


class DQNv2Controller:
    """DQN v2 (po poprawkach): 14 cech × stack 2 klatek, 6 akcji, decyzja co klatkę.

    Cechy liczy `Player.update` (legacy_features=True), tak jak w treningu.
    """

    needs_legacy_features = True

    def __init__(self, path):
        from slither.rl.dqn.environment import legacy_state
        self.legacy_state = legacy_state
        self.net = _mlp_from_state_dict(torch.load(path, map_location="cpu"))
        self.stack = self.net[0].in_features // 14
        self.reset()

    def reset(self):
        self.frames = None

    def act(self, arena, snake):
        base = self.legacy_state(snake.body)
        if self.frames is None:
            self.frames = [base] * self.stack
        else:
            self.frames = self.frames[1:] + [base]
        with torch.no_grad():
            q = self.net(torch.as_tensor(np.concatenate(self.frames), dtype=torch.float32))
        return to_game_action(int(q.argmax().item()))


class DQNv1Controller:
    """DQN v1, pierwotny (commit 8740907): 9 cech, wyjście hybrydowe (3 ruchy + boost > 0.5).

    Cechy odtworzone 1:1 z ówczesnego `Agent.get_state`, łącznie z jego błędem
    normalizacji kąta (`angle / 2 * pi` zamiast `angle / (2 * pi)`).
    """

    needs_legacy_features = True

    def __init__(self, path):
        self.net = _mlp_from_state_dict(torch.load(path, map_location="cpu"))

    def reset(self):
        pass

    def act(self, arena, snake):
        p = snake.body
        state = [p.movement_angle / 2 * np.pi]
        state += list(p.closest_orb_pos) or [0, 0]
        state += list(p.closest_enemy_segments_pos) or [0, 0]
        state += list(p.distance_from_walls) or [0, 0, 0, 0]
        with torch.no_grad():
            q = self.net(torch.as_tensor(state, dtype=torch.float32))
        action = [0, 0, 0, int(q[3] > 0.5)]
        action[int(q[:3].argmax().item())] = 1
        return action


def make_controller(spec):
    if spec.kind == "ppo":
        return PPOController(spec.path)
    if spec.kind == "heuristic":
        return HeuristicController(spec.source)
    if spec.kind == "dqn_v2":
        return DQNv2Controller(spec.path)
    if spec.kind == "dqn_v1":
        return DQNv1Controller(spec.path)
    raise ValueError(f"Nieznany typ agenta: {spec.kind}")


def make_snake(spec, texture_path):
    """Wąż areny dla agenta: stary DQN potrzebuje cech liczonych w `Player.update`."""
    from slither.game.arena import ArenaSnake
    controller = make_controller(spec)
    legacy = getattr(controller, "needs_legacy_features", False)
    return ArenaSnake(spec.name, texture_path, legacy_features=legacy), controller


def arena_episode(spec, seed, max_frames=6000, on_frame=None):
    """Jeden epizod agenta w Arenie z 1 wężem (= świat ewaluacji). Zwraca słownik epizodu
    w formacie `SlitherGymEnv` (orbs, kills, frames, length, death_cause).

    `on_frame(arena)` (opcjonalnie) jest wołane przed każdą klatką — np. do nagrywania.
    """
    import random
    from slither.game.arena import Arena
    from slither.game.config import AGENT_TEXTURE_PATHS

    snake, controller = make_snake(spec, AGENT_TEXTURE_PATHS[0])
    arena = Arena([snake])
    random.seed(seed)
    np.random.seed(seed % 2**32)
    arena.reset()
    random.seed(seed + 7_777_777)  # jak `evaluation._run_episode` po resecie gry
    controller.reset()
    while arena.frame < max_frames:
        if on_frame is not None:
            on_frame(arena)
        if arena.step([controller.act(arena, snake)]):
            break
    body = snake.body
    return {
        "orbs": snake.orbs, "kills": snake.kills, "frames": arena.frame,
        "length": len(body.segments), "energy": float(body.score),
        "death_cause": snake.last_death_cause if not snake.alive else "truncated",
    }
