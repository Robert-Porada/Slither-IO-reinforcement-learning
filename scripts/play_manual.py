"""Ręczna gra dla człowieka — sterowanie z klawiatury.

Uruchamia DOKLADNIE ten sam silnik i te sama konfiguracje, w ktorej trenowany jest
agent DQN: smierc z glodu (score = pasek energii: start STARTING_SCORE, glod
-HUNGER_DECAY/klatke, orb dolewa energii, smierc przy score <= 0) oraz rozklad orbow
(NUM_ORBS) sa stalymi silnika w `game/config.py` - nie sa gated zadna flaga RL, wiec
grasz w to samo srodowisko, ktore widzi agent.

Sterowanie:
    strzalki  lub  A / D   - skret w lewo / prawo
    Spacja                 - boost (szybciej, ale dodatkowo zjada energie)
    ESC / zamkniecie okna  - wyjscie

Po śmierci gra startuje od nowa; w konsoli wypisywana jest przyczyna, liczba
zjedzonych orbów, długość epizodu (klatki) i końcowy stan energii.
"""

import sys
from pathlib import Path

import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.game.main_game import MainGame


def build_action(keys):
    """Stan klawiatury -> [lewo, prawo, prosto, boost] (format akcji silnika gry)."""
    left = keys[pygame.K_LEFT] or keys[pygame.K_a]
    right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    boost = keys[pygame.K_SPACE]
    straight = not (left or right)
    return [int(left), int(right), int(straight), int(boost)]


# Tempo gry dla człowieka. Silnik chodzi domyślnie w FPS=120 (config), co jest za szybkie
# do ręcznego sterowania. Limitujemy TYLKO real-time pacing tej pętli — logika jest
# per-klatkę, a trening agenta i tak jest headless bez limitu, więc głód/rozkład orbów
# (środowisko agenta) pozostają nietknięte.
HUMAN_FPS = 60


def main():
    print(__doc__)
    game = MainGame()  # okno + model energii/głodu + 50 orbów (jak w treningu agenta)
    game.initialize()
    clock = pygame.time.Clock()

    while not game.quit_game:
        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            break

        _reward, game_over, score = game.play(build_action(keys))
        clock.tick(HUMAN_FPS)  # dławi pętlę do 60 FPS (silnikowy tick(120) wtedy nie blokuje)

        if game_over:
            print(
                f"Koniec gry — przyczyna: {game.player.death_cause} | "
                f"orby: {game.player.orbs_eaten} | "
                f"klatki: {game.player.frame_iteration} | "
                f"energia: {score:.0f}.  Restart (ESC = wyjście)."
            )
            game.initialize()

    pygame.quit()


if __name__ == "__main__":
    main()
