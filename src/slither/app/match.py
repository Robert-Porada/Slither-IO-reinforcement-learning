"""Ekran rozgrywki: Arena + sterowniki (człowiek / agenci), kamera, HUD, nakładka obserwacji."""

import math

import numpy as np
import pygame

from slither.game.arena import Arena, ArenaSnake
from slither.game.camera import Camera
from slither.game.config import (
    AGENT_TEXTURE_PATHS,
    PLAYER_SEGMENT_FILE_PATH,
    START_WIDTH,
    WALL_HEIGHT,
    WALL_PADDING,
    WINDOW_DIMS,
)
from slither.rl.controllers import PPOController, make_snake
from slither.rl.observation import (
    DANGER_RANGE,
    ENEMY_RANGE,
    FOOD_RANGE,
    N_SECTORS,
    SECTOR_WIDTH,
    WALL_RANGE,
    obs_slices,
)

AGENT_COLORS = [(255, 214, 0), (255, 128, 0), (165, 95, 255), (240, 240, 240)]
HUMAN_COLOR = (16, 255, 0)
AGENT_RESPAWN_FRAMES = 120
SPEEDS = (1, 2, 4)
HEAD = START_WIDTH / 2
OBS_LAYERS = ("food", "top", "danger", "walls", "enemies")

# Granice świata (zewnętrzne krawędzie ścian) — do widoku całej mapy.
WORLD_X0 = -WINDOW_DIMS[0] - WALL_PADDING
WORLD_Y0 = -WINDOW_DIMS[1] - WALL_PADDING
WORLD_W = 2 * (WINDOW_DIMS[0] + WALL_PADDING) + WALL_HEIGHT
WORLD_H = 2 * (WINDOW_DIMS[1] + WALL_PADDING) + WALL_HEIGHT


class HumanController:
    def reset(self):
        pass

    def act(self, arena, snake):
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        return [int(left), int(right), int(not (left or right)), int(keys[pygame.K_SPACE])]


class Match:
    """Jedna rozgrywka. `agents` = lista AgentSpec z zoo; `human` = czy gra człowiek."""

    def __init__(self, agents, human=False, overview=False, show_hud=True):
        self.human = human
        self.show_hud = show_hud
        self.overview = overview
        self.paused = False
        self.speed_idx = 0
        self.show_obs = False
        self.show_labels = True
        self.fonts = {
            "label": pygame.font.Font(None, 22),
            "hud": pygame.font.Font(None, 24),
            "big": pygame.font.Font(None, 64),
            "help": pygame.font.Font(None, 22),
        }

        self.snakes, self.controllers, self.colors = [], [], []
        if human:
            self._add(ArenaSnake("You", PLAYER_SEGMENT_FILE_PATH), HumanController(), HUMAN_COLOR)
        for i, spec in enumerate(agents):
            snake, controller = make_snake(spec, AGENT_TEXTURE_PATHS[i % len(AGENT_TEXTURE_PATHS)])
            self._add(snake, controller, AGENT_COLORS[i % len(AGENT_COLORS)])
        self.arena = Arena(self.snakes)
        self.arena.reset()
        for c in self.controllers:
            c.reset()
        self.respawn_timer = [0] * len(self.snakes)
        self.target = 0
        self.camera = Camera(0, 0, (START_WIDTH, START_WIDTH), WINDOW_DIMS)
        self.world = pygame.Surface((WORLD_W, WORLD_H))  # widok całej mapy (M)
        self.world_camera = Camera(WORLD_X0 + WORLD_W / 2, WORLD_Y0 + WORLD_H / 2, (0, 0), (WORLD_W, WORLD_H))

    def _add(self, snake, controller, color):
        self.snakes.append(snake)
        self.controllers.append(controller)
        self.colors.append(color)

    @property
    def steps_per_frame(self):
        return SPEEDS[self.speed_idx]

    # --- wejście -----------------------------------------------------------------------

    def handle_event(self, event):
        """Zwraca "menu", gdy trzeba wrócić do menu."""
        if event.type != pygame.KEYDOWN:
            return None
        if event.key == pygame.K_ESCAPE:
            return "menu"
        if event.key == pygame.K_p:
            self.paused = not self.paused
        elif event.key == pygame.K_m:
            self.overview = not self.overview
        elif event.key == pygame.K_o:
            self.show_obs = not self.show_obs
        elif event.key == pygame.K_TAB:
            self._next_target()
        elif not self.human and event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.speed_idx = event.key - pygame.K_1
        elif self.human and event.key in (pygame.K_RETURN, pygame.K_SPACE) and not self.snakes[0].alive:
            self._respawn(0)
        return None

    def _next_target(self):
        n = len(self.snakes)
        for k in range(1, n + 1):
            i = (self.target + k) % n
            if self.snakes[i].alive:
                self.target = i
                return

    # --- logika ------------------------------------------------------------------------

    def update(self):
        if self.paused:
            return
        for _ in range(self.steps_per_frame):
            actions = [
                c.act(self.arena, s) if s.alive else None
                for s, c in zip(self.snakes, self.controllers)
            ]
            for s in self.arena.step(actions):
                self.respawn_timer[self.snakes.index(s)] = AGENT_RESPAWN_FRAMES
            for i, s in enumerate(self.snakes):
                if s.alive or (self.human and i == 0):
                    continue
                self.respawn_timer[i] -= 1
                if self.respawn_timer[i] <= 0:
                    self._respawn(i)
        if not self.snakes[self.target].alive and not (self.human and self.target == 0):
            self._next_target()

    def _respawn(self, i):
        self.arena.respawn(self.snakes[i])
        self.controllers[i].reset()

    # --- rysowanie ---------------------------------------------------------------------

    def draw(self, window):
        if self.overview:
            self._draw_overview(window)
        else:
            self._draw_follow(window)
        if self.show_hud:
            self._draw_hud(window)
            self._draw_help(window)
        if self.human and not self.snakes[0].alive:
            self._draw_center(window, "You died", f"cause: {self.snakes[0].last_death_cause}"
                              "  -  Enter to respawn, Esc for menu")
        elif self.paused:
            self._draw_center(window, "Paused", "P to resume")

    def _draw_follow(self, window):
        target = self.snakes[self.target]
        if target.alive:
            self.camera.update(target.body.object_hitbox.x, target.body.object_hitbox.y)
        self.arena.render(window, self.camera)
        if self.show_obs:
            self._draw_observation(window)
        if self.show_labels:
            self._draw_labels(window, self.camera.translate, 1.0)

    def _draw_overview(self, window):
        self.arena.render(self.world, self.world_camera)
        scale = min(WINDOW_DIMS[0] / WORLD_W, WINDOW_DIMS[1] / WORLD_H)
        size = (int(WORLD_W * scale), int(WORLD_H * scale))
        offset = ((WINDOW_DIMS[0] - size[0]) // 2, (WINDOW_DIMS[1] - size[1]) // 2)
        window.fill((20, 30, 30))
        # Najpierw tanie zmniejszenie o połowę, potem wygładzające: ~2x szybciej niż samo smoothscale.
        half = pygame.transform.scale(self.world, (WORLD_W // 2, WORLD_H // 2))
        window.blit(pygame.transform.smoothscale(half, size), offset)

        def to_screen(x, y):
            wx, wy = self.world_camera.translate(x, y)
            return offset[0] + wx * scale, offset[1] + wy * scale

        if self.show_labels:
            self._draw_labels(window, to_screen, scale)

    def _draw_labels(self, window, to_screen, scale):
        font = self.fonts["label"]
        for s, color in zip(self.snakes, self.colors):
            if not s.alive:
                continue
            x, y = to_screen(s.body.object_hitbox.x + HEAD, s.body.object_hitbox.y)
            # Biały tekst na ciemnym tle + kropka w kolorze węża: podpis nie zlewa się z ciałem.
            text = font.render(s.name, True, (245, 245, 245))
            w, h = text.get_width() + 24, text.get_height() + 6
            left, top = x - w / 2, y - 10 - h
            pill = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(pill, (0, 0, 0, 170), pill.get_rect(), border_radius=h // 2)
            window.blit(pill, (left, top))
            pygame.draw.circle(window, color, (left + 10, top + h / 2), 4)
            window.blit(text, (left + 18, top + 3))

    def _draw_observation(self, window, layers=OBS_LAYERS):
        """Co widzi oglądany agent PPO: sektory jedzenia, 5 najbliższych orbów, zagrożenia,
        promienie ścian, głowy wrogów (`layers` = podzbiór OBS_LAYERS)."""
        controller = self.controllers[self.target]
        snake = self.snakes[self.target]
        if not isinstance(controller, PPOController) or controller.obs is None or not snake.alive:
            return
        obs, sl = controller.obs.astype(np.float64), obs_slices()  # float64 = float (pygame)
        # Rysujemy od pozycji i kursu z chwili decyzji (obs odświeża się co 4 klatki).
        x, y, heading = controller.pose
        hx, hy = self.camera.translate(x, y)
        layer = pygame.Surface(WINDOW_DIMS, pygame.SRCALPHA)

        def point(bearing, dist):
            return hx + math.cos(heading + bearing) * dist, hy + math.sin(heading + bearing) * dist

        food = obs[sl["food_sec"]].reshape(N_SECTORS, 2)
        danger, walls = obs[sl["danger"]], obs[sl["walls"]]
        for k in range(N_SECTORS):
            b0, b1 = (k - 0.5) * SECTOR_WIDTH, (k + 0.5) * SECTOR_WIDTH
            # Pierścień sektorów: długość = bliskość najbliższego orba, krycie = wartość jedzenia.
            if "food" in layers and food[k, 0] > 0:
                outer = 45 + 90 * food[k, 0]
                ring = [point(b0, 40), point(b1, 40), point(b1, outer), point(b0, outer)]
                pygame.draw.polygon(layer, (90, 255, 120, int(70 + 150 * food[k, 1])), ring)
            if "danger" in layers and danger[k] > 0:
                d = HEAD + (1 - danger[k]) * DANGER_RANGE
                pygame.draw.line(layer, (255, 30, 30, 255), point(k * SECTOR_WIDTH, HEAD), point(k * SECTOR_WIDTH, d), 6)
            if "walls" in layers and walls[k] > 0:
                d = (1 - walls[k]) * WALL_RANGE
                pygame.draw.line(layer, (230, 230, 230, 110), point(k * SECTOR_WIDTH, HEAD), point(k * SECTOR_WIDTH, d), 2)
        top = obs[sl["food_top"]].reshape(-1, 4)
        for cos_b, sin_b, dist, size in top:
            if "top" in layers and size > 0:
                b = math.atan2(sin_b, cos_b)
                pygame.draw.line(layer, (120, 255, 150, 200), (hx, hy), point(b, dist * FOOD_RANGE), 2)
        # Głowy wrogów: pierścień w miejscu głowy + strzałka kierunku ruchu (długość ~ prędkość).
        for cos_b, sin_b, dist, cos_h, sin_h, speed in obs[sl["enemies"]].reshape(-1, 6):
            if "enemies" in layers and 0 < dist < 1:
                ex, ey = point(math.atan2(sin_b, cos_b), dist * ENEMY_RANGE)
                pygame.draw.circle(layer, (255, 255, 255, 230), (ex, ey), 20, 3)
                h = heading + math.atan2(sin_h, cos_h)
                tip = (ex + math.cos(h) * (30 + 30 * speed), ey + math.sin(h) * (30 + 30 * speed))
                pygame.draw.line(layer, (255, 255, 255, 230), (ex, ey), tip, 3)
                wing = [(tip[0] - math.cos(h + w) * 12, tip[1] - math.sin(h + w) * 12) for w in (0.5, -0.5)]
                pygame.draw.polygon(layer, (255, 255, 255, 230), [tip, *wing])
        window.blit(layer, (0, 0))

    def _draw_hud(self, window):
        font = self.fonts["hud"]
        rows = [("", "energy", "orbs", "kills", "deaths")] + [
            (s.name, f"{s.body.score:.0f}" if s.alive else "-", str(s.orbs), str(s.kills), str(s.deaths))
            for s in self.snakes
        ]
        cols = (24, 150, 220, 280, 335)
        panel = pygame.Surface((400, 12 + 24 * len(rows)), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 140))
        window.blit(panel, (8, 8))
        for r, row in enumerate(rows):
            y = 14 + 24 * r
            if r:
                pygame.draw.circle(window, self.colors[r - 1], (24, y + 8), 7)
                if r - 1 == self.target and not self.human:
                    pygame.draw.circle(window, (255, 255, 255), (24, y + 8), 9, 1)
            for c, cell in enumerate(row):
                color = (170, 170, 170) if r == 0 else (235, 235, 235)
                text = font.render(cell, True, color)
                window.blit(text, (8 + cols[c] + (12 if c == 0 else 0), y))

    def _draw_help(self, window):
        parts = ["Esc menu", "P pause", "Tab camera", "M map", "O what the agent sees"]
        if not self.human:
            parts.append(f"1-3 speed (x{self.steps_per_frame})")
        text = self.fonts["help"].render("   ".join(parts), True, (200, 200, 200))
        window.blit(text, (12, WINDOW_DIMS[1] - 26))

    def _draw_center(self, window, title, subtitle):
        shade = pygame.Surface(WINDOW_DIMS, pygame.SRCALPHA)
        shade.fill((0, 0, 0, 120))
        window.blit(shade, (0, 0))
        t = self.fonts["big"].render(title, True, (255, 255, 255))
        s = self.fonts["hud"].render(subtitle, True, (220, 220, 220))
        window.blit(t, ((WINDOW_DIMS[0] - t.get_width()) / 2, WINDOW_DIMS[1] / 2 - 50))
        window.blit(s, ((WINDOW_DIMS[0] - s.get_width()) / 2, WINDOW_DIMS[1] / 2 + 10))
