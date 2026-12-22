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

# Score jako „pasek energii" (Krok 6). Gracz startuje z STARTING_SCORE energii; głód zjada
# HUNGER_DECAY/klatkę; orb dolewa energii (ORB_ENERGY_PER_RADIUS niżej); śmierć z GŁODU, gdy
# score <= 0. Kolizje (ściana/wróg) zabijają niezależnie od energii. Dzięki temu wyświetlany
# score jest intuicyjny: startuje dodatni, maleje z głodu, rośnie po jedzeniu, zeruje się przy
# śmierci — koniec z arbitralną wartością ujemną. Δscore (nagroda) = zmiana energii, więc
# jedzenie daje +, a bierność − (gęsty nacisk na jedzenie, atak na śmierć z głodu).
HUNGER_DECAY = 1.0       # ubytek energii/klatkę (1 energia = 1 klatka życia bez jedzenia)
STARTING_SCORE = 100.0   # startowa energia -> bazowo ~100 klatek życia bez jedzenia

# Orb dolewa r * ORB_ENERGY_PER_RADIUS energii. 3.0 = 4× dawny czas/orba (wcześniej orb dawał
# 0.75·r klatek życia): agent ginął tuż po zjedzeniu — za mało czasu, by dotrzeć do kolejnego.
ORB_ENERGY_PER_RADIUS = 3.0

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

# Krok 6 (Δscore): nagroda = przyrost energii/score między klatkami (SLITHER_REWARD_MODE=delta).
# Δscore liczone w SlitherEnv.step z player.score (env zna wynik przed i po). Skalujemy tak, by
# ŚREDNI orb (energia 3·25 = 75) dawał ~REWARD_ORB (0.25) — ta sama skala co tryb event, więc
# nie trzeba ruszać LR (to byłby drugi krok). Wtedy: orb r=10 -> ~0.10, r=25 -> ~0.25,
# r=40 -> ~0.40; głód (−1/klatkę) -> ~−0.0033; kill (+100) -> ~0.33. Śmierć = terminalny
# REWARD_DEATH (z gry), nie Δscore. CLIP łapie tylko skrajne skoki (cel TD pozostaje O(1)).
REWARD_DELTA_COEF = 1.0 / 300.0  # ≈0.0033: średni orb (energia 75) ≈ REWARD_ORB (0.25)
REWARD_DELTA_CLIP = 1.0          # przycięcie nagrody/krok do [−CLIP, CLIP]

PLAYER_SEGMENT_FILE_PATH = asset("main_body.png")
ENEMY_SEGMENT_FILE_PATH = asset("main_body_enemy.png")
WALL_FILE_PATH = asset("wall.png")

orb_color_texture_paths = [
    asset("Orb_dark_blue.png"),
    asset("Orb_light_blue.png"),
    asset("Orb_Pink.png"),
    asset("Orb_teal.png"),
]

# Kolory węży sterowanych przez agentów w Arenie (menu gry). Celowo inne niż orby (niebieskie,
# różowe, morskie), boty (czerwone) i gracz-człowiek (zielony).
AGENT_TEXTURE_PATHS = [
    asset("snake_yellow.png"),
    asset("snake_orange.png"),
    asset("snake_violet.png"),
    asset("snake_white.png"),
]
