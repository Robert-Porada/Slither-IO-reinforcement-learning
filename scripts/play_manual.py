"""Ręczne uruchomienie gry (smoke test silnika, bez RL)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.game.main_game import MainGame

action = [1, 0, 0, 1]

if __name__ == "__main__":
    game = MainGame()
    game.initialize()
    game.play(action)
