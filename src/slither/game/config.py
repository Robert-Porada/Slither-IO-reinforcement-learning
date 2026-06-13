"""Stałe konfiguracyjne gry (silnik, encje, zasoby graficzne)."""

from slither.paths import asset

BACKGROUND_COLOR = (40, 60, 60)
WINDOW_DIMS = (1024, 768)

START_WIDTH = 50
START_HEIGHT = 50

PLAYER_START_POS_X = 0
PLAYER_START_POS_Y = 0

FPS = 120
NUM_ORBS = 50
MIN_ORB_SIZE = 10
MAX_ORB_SIZE = 40

NUM_OF_ENEMIES = 3

# Licznik głodu: epizod kończy się, gdy frame_iteration > STARVATION_BASE_FRAMES +
# score * STARVATION_SCORE_COEF. Baza skrócona 300 -> 100, by samo krążenie bez jedzenia
# nie wystarczało do przeżycia — agent musi jeść, żeby żyć (sprzężenie jedzenie<->przeżycie).
STARVATION_BASE_FRAMES = 100
STARVATION_SCORE_COEF = 0.75

WALL_HEIGHT = 20
WALL_PADDING = 70

# Nagrody RL (kształtowanie sygnału uczącego). Trzymane tutaj, bo encje gry nie
# mogą importować z rl/, a raport (strona rl) i tak może importować z game/.
# Skala /20 względem (5 / 10 / −100): mniejszy zakres -> mniejsze błędy TD i łagodniejsze
# gradienty pod MSE (skok ze śmierci nie wysadza updateu). Argmax Q niezmienniczy względem
# dodatniego skalowania, więc polityka optymalna bez zmian — patrz dyskusja skali nagród.
REWARD_ORB = 0.25    # zjedzenie orba
REWARD_KILL = 0.5    # zabicie przeciwnika
REWARD_DEATH = -5    # śmierć (kolizja ze ścianą / przeciwnikiem / głodzenie)

PLAYER_SEGMENT_FILE_PATH = asset("main_body.png")
ENEMY_SEGMENT_FILE_PATH = asset("main_body_enemy.png")
WALL_FILE_PATH = asset("wall.png")

orb_color_texture_paths = [
    asset("Orb_dark_blue.png"),
    asset("Orb_light_blue.png"),
    asset("Orb_Pink.png"),
    asset("Orb_teal.png"),
]
