"""Gra z menu: zwykła gra, oglądanie agentów, gra przeciwko agentom, agenci przeciwko sobie.

Sterowanie w grze: strzałki lub A / D = skręt, Spacja = boost, Esc = menu,
P = pauza, Tab = kamera na kolejnego węża, M = widok całej mapy,
O = co widzi oglądany agent PPO, 1-3 = prędkość (tryby bez człowieka).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.app.menu import run

if __name__ == "__main__":
    run()
