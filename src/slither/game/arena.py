"""Arena: zasady `MainGame` uogólnione na kilka sterowanych węży (człowiek / agenci).

`MainGame` zostaje silnikiem treningu i ewaluacji (jeden wąż + 3 boty). `Arena` służy
menu gry: oglądaniu agentów, grze przeciwko nim i pojedynkom agentów. Z jednym wężem
odtwarza `MainGame` klatka w klatkę (tests/test_arena.py), więc agent widzi tu dokładnie
ten świat, w którym był trenowany.

Jedyna nowa zasada dotyczy dwóch sterowanych węży (w `MainGame` jest tylko jeden):
głowa węża A w ciele węża B -> A ginie, B dostaje +100 energii (jak za bota), a segmenty
A zamieniają się w orby r=40 (jak u bota). Martwy wąż czeka na `respawn`.
"""

import random

from slither.game.entities.enemy_ai import Enemy
from slither.game.entities.orb import Orb
from slither.game.entities.player import Player
from slither.game.entities.walls import Wall
from slither.game.config import (
    BACKGROUND_COLOR,
    ENEMY_SEGMENT_FILE_PATH,
    MAX_ORB_SIZE,
    MIN_ORB_SIZE,
    NUM_OF_ENEMIES,
    NUM_ORBS,
    PLAYER_START_POS_X,
    PLAYER_START_POS_Y,
    START_HEIGHT,
    START_WIDTH,
    WALL_FILE_PATH,
    WALL_HEIGHT,
    WALL_PADDING,
    WINDOW_DIMS,
    orb_color_texture_paths,
)

KILL_ENERGY = 100      # tyle samo, ile MainGame daje za zabicie bota
DROP_ORB_SIZE = 40     # orby z segmentów zabitego węża (jak z bota)
SPAWN_MARGIN = 250     # px od ściany
SPAWN_CLEARANCE = 300  # px od głowy/segmentu dowolnego węża lub bota


class ArenaSnake:
    """Sterowany wąż areny: ciało (`Player`) + statystyki sumowane między życiami."""

    def __init__(self, name, texture_path, legacy_features=False):
        self.name = name
        self.texture_path = texture_path
        self.legacy_features = legacy_features
        self.body = None
        self.alive = False
        self.orbs = 0
        self.kills = 0
        self.deaths = 0
        self.last_death_cause = None


class Arena:
    def __init__(self, snakes):
        self.snakes = list(snakes)
        self.window_dims = WINDOW_DIMS
        w, h = WINDOW_DIMS
        # Ściany jak w MainGame (ta sama kolejność: góra, prawo, lewo, dół).
        self.walls = [
            Wall(-w - WALL_PADDING, -h - WALL_PADDING, w * 2 + WALL_PADDING * 2, WALL_HEIGHT, WALL_FILE_PATH),
            Wall(w + WALL_PADDING, -h - WALL_PADDING, WALL_HEIGHT, h * 2 + WALL_PADDING * 2 + WALL_HEIGHT, WALL_FILE_PATH),
            Wall(-w - WALL_PADDING, -h - WALL_PADDING, WALL_HEIGHT, h * 2 + WALL_PADDING * 2 + WALL_HEIGHT, WALL_FILE_PATH),
            Wall(-w - WALL_PADDING, h + WALL_PADDING, w * 2 + WALL_PADDING * 2, WALL_HEIGHT, WALL_FILE_PATH),
        ]
        self.orbs = []
        self.enemies = []
        self.frame = 0

    # --- stan początkowy -------------------------------------------------------------

    def reset(self):
        """Nowa runda. Kolejność losowań jak w `MainGame.initialize` (wąż 0 w punkcie startu)."""
        self.frame = 0
        for s in self.snakes:
            s.orbs = s.kills = s.deaths = 0
            s.alive = False
        self.orbs = [self._random_orb() for _ in range(NUM_ORBS)]
        self.enemies = [self._new_enemy() for _ in range(NUM_OF_ENEMIES)]
        if self.snakes:
            self._place(self.snakes[0], PLAYER_START_POS_X, PLAYER_START_POS_Y)
        for s in self.snakes[1:]:
            self.respawn(s)

    def respawn(self, snake):
        """Nowe ciało w losowym, wolnym miejscu (z dala od ścian i innych węży)."""
        w, h = WINDOW_DIMS
        lo_x, hi_x = -w + SPAWN_MARGIN, w - SPAWN_MARGIN
        lo_y, hi_y = -h + SPAWN_MARGIN, h - SPAWN_MARGIN
        points = [(b.object_hitbox.x, b.object_hitbox.y) for b in self._bodies()]
        points += [(seg.object_hitbox.x, seg.object_hitbox.y) for b in self._bodies() for seg in b.segments]
        x, y = random.randint(lo_x, hi_x), random.randint(lo_y, hi_y)
        for _ in range(50):
            if all((x - px) ** 2 + (y - py) ** 2 >= SPAWN_CLEARANCE ** 2 for px, py in points):
                break
            x, y = random.randint(lo_x, hi_x), random.randint(lo_y, hi_y)
        self._place(snake, x, y)

    def _place(self, snake, x, y):
        snake.body = Player(x, y, START_WIDTH, START_HEIGHT, snake.texture_path, snake.legacy_features)
        snake.alive = True

    def _bodies(self):
        return [s.body for s in self.snakes if s.alive] + self.enemies

    def _random_orb(self):
        w, h = self.window_dims
        return Orb(
            random.randint(-w, w),
            random.randint(-h, h),
            random.randint(MIN_ORB_SIZE, MAX_ORB_SIZE),
            random.choice(orb_color_texture_paths),
        )

    def _new_enemy(self):
        return Enemy(
            random.randint(100, WINDOW_DIMS[0]),
            random.randint(100, WINDOW_DIMS[1]),
            START_WIDTH,
            START_HEIGHT,
            ENEMY_SEGMENT_FILE_PATH,
        )

    def _drop_orbs(self, segments):
        for segment in segments:
            self.orbs.append(
                Orb(segment.object_hitbox.x, segment.object_hitbox.y, DROP_ORB_SIZE,
                    random.choice(orb_color_texture_paths))
            )

    # --- jedna klatka ----------------------------------------------------------------

    def step(self, actions):
        """Jedna klatka gry. `actions[i]` = [lewo, prawo, prosto, boost] dla `snakes[i]`
        (ignorowane dla martwych). Zwraca listę węży, które zginęły w tej klatce."""
        self.frame += 1
        active = [s for s in self.snakes if s.alive]
        action_of = {id(s): a for s, a in zip(self.snakes, actions)}

        # 1. Węże: ruch, głód, kolizje (z botami, z innymi wężami, ze ścianami).
        died = []
        for s in active:
            others = self.enemies + [o.body for o in active if o is not s]
            if s.body.update(others, self.walls, action_of[id(s)], self.orbs):
                died.append(s)

        # 2. Orby (kolejność i quirki jak w MainGame: wąż przed botami, usuwanie w trakcie pętli).
        snake_hitboxes = [s.body.object_hitbox for s in active]
        enemy_hitboxes = [e.object_hitbox for e in self.enemies]
        for orb in self.orbs:
            if orb.object_hitbox.collidelist(snake_hitboxes) == -1 and (
                orb.object_hitbox.collidelist(enemy_hitboxes) == -1
            ):
                continue
            for s in active:
                if orb.update(s.body):
                    s.body.orbs_eaten += 1
                    s.orbs += 1
                    if orb in self.orbs:
                        self.orbs.remove(orb)
                    if len(self.orbs) <= NUM_ORBS:
                        self.orbs.append(self._random_orb())
            for enemy in self.enemies:
                if orb.update(enemy):
                    if orb in self.orbs:
                        self.orbs.remove(orb)
                    if len(self.orbs) <= NUM_ORBS:
                        self.orbs.append(self._random_orb())

        # 3. Boty: ruch; bot ginie, gdy jego głowa dotknie ciała węża (pierwszego w kolejności).
        for i, enemy in enumerate(self.enemies):
            enemy.move(self.orbs)
            killer = next((s for s in active if enemy.hits(s.body)), None)
            if killer is not None:
                killer.body.score += KILL_ENERGY
                killer.kills += 1
                self._drop_orbs(enemy.segments)
                self.enemies.pop(i)
                self.enemies.append(self._new_enemy())

        # 4. Śmierci węży: zabójca (właściciel trafionego ciała) dostaje energię i kill.
        for s in died:
            if s.body.death_cause == "enemy":
                head = s.body.object_hitbox
                killer = next(
                    (o for o in active if o is not s
                     and head.collidelist([seg.object_hitbox for seg in o.body.segments]) != -1),
                    None,
                )
                if killer is not None:
                    killer.body.score += KILL_ENERGY
                    killer.kills += 1
            s.alive = False
            s.deaths += 1
            s.last_death_cause = s.body.death_cause
            self._drop_orbs(s.body.segments)
        return died

    # --- rysowanie -------------------------------------------------------------------

    def render(self, surface, camera):
        surface.fill(BACKGROUND_COLOR)
        for orb in self.orbs:
            orb.render(surface, camera)
        for enemy in self.enemies:
            enemy.render(surface, camera)
        for s in self.snakes:
            if s.alive:
                s.body.render(surface, camera)
        for wall in self.walls:
            wall.render(surface, camera)
