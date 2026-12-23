"""Sterowanie ziarnem losowości — warunek wstępny protokołu testowania (sekcja C
planu: PLAN_WDROZENIA_REKOMENDACJI_DQN.md).

Bez ustalonego ziarna porównania A/B między krokami są nierozstrzygalne: DQN ma
dużą wariancję między ziarnami (inicjalizacja sieci, kolejność próbek replay,
losowy układ mapy). Jedno wywołanie `seed_everything` seeduje WSZYSTKIE źródła
losowości projektu naraz:

- `random`     — rozmieszczenie orbów/wrogów (game/main_game.py) oraz próbkowanie
                 replay i ε-greedy (rl/dqn/agent.py),
- `numpy`      — na zapas (gdyby get_state/raycast zaczęło losować),
- `torch`      — inicjalizacja wag sieci i wszelkie operacje stochastyczne.

To NIE jest osobny krok merytoryczny — to infrastruktura wspólna dla baseline'u
i każdego kroku 1–7.
"""

import os
import random

import numpy as np
import torch


def resolve_seed(cli_seed=None):
    """Ustala ziarno wg priorytetu: argument CLI > env SLITHER_SEED > losowe.

    Gdy nikt nie poda ziarna, losujemy je i tak — i zwracamy, żeby trafiło do
    config.json runu. Dzięki temu KAŻDY run jest odtwarzalny po fakcie (znamy
    ziarno, którym poszedł), nawet bez jawnego `--seed`.
    """
    if cli_seed is not None:
        return int(cli_seed)
    env_seed = os.environ.get("SLITHER_SEED")
    if env_seed is not None and env_seed != "":
        return int(env_seed)
    # Brak jawnego ziarna -> losujemy z systemowej entropii i zapamiętujemy.
    return random.SystemRandom().randrange(2**31)


def seed_everything(seed):
    """Seeduje `random`, `numpy` i `torch` (CPU+CUDA) jednym ziarnem.

    Zwraca użyte ziarno (int), żeby wołający mógł je zalogować do konfiguracji runu.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed
