"""Menu gry: zwykła gra, oglądanie agenta, gra przeciwko agentom, agenci przeciwko sobie.

W tle menu toczy się pokazowa rozgrywka agentów (widok całej mapy).
"""

import pygame
import torch

from slither.app.match import AGENT_COLORS, Match
from slither.game.config import WINDOW_DIMS
from slither.rl.zoo import AGENTS, BY_KEY, DEFAULT_AGENT

FPS = 60
TITLE_COLOR = (255, 214, 0)
TEXT = (235, 235, 235)
DIM = (160, 170, 170)
HIGHLIGHT = (255, 255, 255, 40)

MODES = {
    "play": dict(title="Play", human=True, pick=(0, 0)),
    "watch": dict(title="Watch an agent", human=False, pick=(1, 1), preset=[DEFAULT_AGENT]),
    "versus": dict(title="Play vs agents", human=True, pick=(1, 3), preset=[DEFAULT_AGENT]),
    "duel": dict(title="Agents vs agents", human=False, pick=(2, 4), overview=True,
                 preset=[DEFAULT_AGENT, "ppo_E4", "ppo_E2"]),
}
MAIN_ITEMS = [("play", "Play"), ("watch", "Watch an agent"), ("versus", "Play vs agents"),
              ("duel", "Agents vs agents"), ("quit", "Quit")]
DEMO_AGENTS = [DEFAULT_AGENT, "ppo_E3b", "ppo_E2"]


def _fonts():
    return {
        "title": pygame.font.Font(None, 96),
        "sub": pygame.font.Font(None, 28),
        "item": pygame.font.Font(None, 44),
        "row": pygame.font.Font(None, 26),
        "small": pygame.font.Font(None, 22),
    }


def _shade(window, alpha=150):
    shade = pygame.Surface(WINDOW_DIMS, pygame.SRCALPHA)
    shade.fill((10, 16, 16, alpha))
    window.blit(shade, (0, 0))


def _center_text(window, font, text, y, color):
    surf = font.render(text, True, color)
    window.blit(surf, ((WINDOW_DIMS[0] - surf.get_width()) / 2, y))
    return surf


class MainMenu:
    def __init__(self, fonts):
        self.fonts = fonts
        self.index = 0
        self.item_rects = []

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_UP, pygame.K_w):
                self.index = (self.index - 1) % len(MAIN_ITEMS)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.index = (self.index + 1) % len(MAIN_ITEMS)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return MAIN_ITEMS[self.index][0]
            elif event.key == pygame.K_ESCAPE:
                return "quit"
        elif event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self.item_rects):
                if rect.collidepoint(event.pos):
                    self.index = i
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self.item_rects):
                if rect.collidepoint(event.pos):
                    return MAIN_ITEMS[i][0]
        return None

    def draw(self, window):
        _shade(window)
        f = self.fonts
        _center_text(window, f["title"], "SLITHER  RL", 120, TITLE_COLOR)
        _center_text(window, f["sub"], "a slither.io-style game and the reinforcement-learning agents "
                     "that learned to play it", 200, DIM)
        self.item_rects = []
        for i, (_, label) in enumerate(MAIN_ITEMS):
            y = 300 + i * 62
            rect = pygame.Rect(WINDOW_DIMS[0] / 2 - 200, y - 10, 400, 54)
            if i == self.index:
                hl = pygame.Surface(rect.size, pygame.SRCALPHA)
                hl.fill(HIGHLIGHT)
                window.blit(hl, rect.topleft)
            _center_text(window, f["item"], label, y, TITLE_COLOR if i == self.index else TEXT)
            self.item_rects.append(rect)
        _center_text(window, f["small"], "arrows / mouse to choose   Enter to start   Esc to quit",
                     WINDOW_DIMS[1] - 40, DIM)


class AgentPicker:
    """Wybór agentów dla trybu: pojedynczy (Enter = start) albo kilku (Spacja = zaznacz)."""

    ROW_H = 44
    TOP = 150

    def __init__(self, fonts, mode):
        self.fonts = fonts
        self.mode = MODES[mode]
        self.lo, self.hi = self.mode["pick"]
        self.selected = list(self.mode.get("preset", []))[: self.hi]
        keys = [a.key for a in AGENTS]
        self.index = keys.index(self.selected[0]) if self.selected else 0
        self.row_rects = []

    @property
    def single(self):
        return self.hi == 1

    def _toggle(self, i):
        key = AGENTS[i].key
        if key in self.selected:
            self.selected.remove(key)
        elif len(self.selected) < self.hi:
            self.selected.append(key)

    def _start(self):
        keys = [AGENTS[self.index].key] if self.single else self.selected
        if self.lo <= len(keys) <= self.hi:
            return ("start", [BY_KEY[k] for k in keys])
        return None

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return "back"
            if event.key in (pygame.K_UP, pygame.K_w):
                self.index = (self.index - 1) % len(AGENTS)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.index = (self.index + 1) % len(AGENTS)
            elif event.key == pygame.K_SPACE and not self.single:
                self._toggle(self.index)
            elif event.key == pygame.K_RETURN or (event.key == pygame.K_SPACE and self.single):
                return self._start()
        elif event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self.row_rects):
                if rect.collidepoint(event.pos):
                    self.index = i
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self.row_rects):
                if rect.collidepoint(event.pos):
                    self.index = i
                    if self.single:
                        return self._start()
                    self._toggle(i)
        return None

    def draw(self, window):
        _shade(window, 190)
        f = self.fonts
        _center_text(window, f["item"], self.mode["title"], 40, TITLE_COLOR)
        hint = ("Enter to watch" if self.single else
                f"Space to pick {self.lo}-{self.hi}  ({len(self.selected)} picked)   Enter to start")
        _center_text(window, f["small"], hint + "   Esc back", 90, DIM)
        x0, width = 60, WINDOW_DIMS[0] - 120
        header = f["small"]
        for text, x in (("orbs / game", 640), ("kills", 760), ("survives", 830)):
            window.blit(header.render(text, True, DIM), (x0 + x - 60, self.TOP - 24))
        self.row_rects = []
        for i, agent in enumerate(AGENTS):
            y = self.TOP + i * self.ROW_H
            rect = pygame.Rect(x0, y, width, self.ROW_H - 4)
            self.row_rects.append(rect)
            if i == self.index:
                hl = pygame.Surface(rect.size, pygame.SRCALPHA)
                hl.fill(HIGHLIGHT)
                window.blit(hl, rect.topleft)
            if agent.key in self.selected and not self.single:
                slot = self.selected.index(agent.key)
                pygame.draw.circle(window, AGENT_COLORS[slot % len(AGENT_COLORS)], (x0 + 18, y + 20), 9)
            else:
                pygame.draw.circle(window, DIM, (x0 + 18, y + 20), 9, 1)
            window.blit(f["row"].render(agent.name, True, TEXT), (x0 + 40, y + 4))
            window.blit(f["small"].render(agent.summary, True, DIM), (x0 + 40, y + 24))
            cells = (f"{agent.orbs:.1f}", f"{agent.kills:.1f}", f"{100 * agent.survival:.0f}%")
            for text, x in zip(cells, (640, 760, 830)):
                window.blit(f["row"].render(text, True, TEXT), (x0 + x - 60, y + 10))
        _center_text(window, f["small"], "Scores: 100 test games of 6000 frames (50 s) against 3 bots",
                     WINDOW_DIMS[1] - 40, DIM)


def run():
    torch.set_num_threads(1)  # małe sieci: jeden wątek jest najszybszy i nie zajmuje CPU
    pygame.init()
    window = pygame.display.set_mode(WINDOW_DIMS)
    pygame.display.set_caption("Slither RL")
    clock = pygame.time.Clock()
    fonts = _fonts()

    demo = Match([BY_KEY[k] for k in DEMO_AGENTS], overview=True, show_hud=False)
    screen, match = MainMenu(fonts), None
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if match is not None:
                if match.handle_event(event) == "menu":
                    match, screen = None, MainMenu(fonts)
                continue
            result = screen.handle_event(event)
            if result == "quit":
                pygame.quit()
                return
            if result == "back":
                screen = MainMenu(fonts)
            elif isinstance(result, tuple):  # ("start", [AgentSpec, ...]) z ekranu wyboru
                mode = screen.mode
                match = Match(result[1], human=mode["human"], overview=mode.get("overview", False))
            elif result == "play":
                match = Match([], human=True)
            elif result in MODES:
                screen = AgentPicker(fonts, result)

        if match is not None:
            match.update()
            match.draw(window)
        else:
            demo.update()
            demo.draw(window)
            screen.draw(window)
        pygame.display.flip()
        clock.tick(FPS)
