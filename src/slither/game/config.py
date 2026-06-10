"""Stałe konfiguracyjne gry (silnik, encje, zasoby graficzne)."""

from slither.paths import asset

BACKGROUND_COLOR = (40, 60, 60)
WINDOW_DIMS = (1024, 768)

START_WIDTH = 50
START_HEIGHT = 50

PLAYER_START_POS_X = 0
PLAYER_START_POS_Y = 0

FPS = 120
NUM_ORBS = 100
MIN_ORB_SIZE = 10
MAX_ORB_SIZE = 40

NUM_OF_ENEMIES = 3

WALL_HEIGHT = 20
WALL_PADDING = 70

PLAYER_SEGMENT_FILE_PATH = asset("main_body.png")
ENEMY_SEGMENT_FILE_PATH = asset("main_body_enemy.png")
WALL_FILE_PATH = asset("wall.png")

orb_color_texture_paths = [
    asset("Orb_dark_blue.png"),
    asset("Orb_light_blue.png"),
    asset("Orb_Pink.png"),
    asset("Orb_teal.png"),
]
