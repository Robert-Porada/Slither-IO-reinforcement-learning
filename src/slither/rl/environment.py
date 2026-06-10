"""Warstwa pośrednia gra <-> RL.

`SlitherEnv` opakowuje `MainGame` w interfejs w stylu Gym (`reset`/`step`) i jest
jedynym miejscem, które zna jednocześnie świat gry i reprezentację stanu RL.
Logika budowy obserwacji (dawne `Agent.get_state`) żyje tutaj, dzięki czemu
silnik gry nie zależy od części uczącej.
"""

import numpy as np

from slither.game.main_game import MainGame
from slither.game.config import WINDOW_DIMS, WALL_PADDING

STATE_SIZE = 10
# Iloczyn kartezjański: 3 ruchy (lewo/prawo/prosto) × 2 boost (off/on) = 6 wzajemnie
# wykluczających się akcji. Czysty one-hot -> klasyczny dyskretny DQN bez zmian w Bellmanie.
ACTION_SIZE = 6

# §4.6: człon naprowadzający na jedzenie. Koło wokół agenta dzielimy na 10 kawałków
# po 36° („pizza"), wyśrodkowanych na kierunku ruchu. Nagroda zależy od tego, w którym
# kawałku leży najbliższy orb względem |θ| (kąt między ruchem a kierunkiem do orba):
#   przód             |θ| ≤ 18°       -> +2k  (kawałek przed agentem)
#   sąsiednie L/P      18° < |θ| ≤ 54°  -> +k   (po jednym z każdej strony)
#   neutralne          54° < |θ| ≤ 126° ->  0   (po dwa z każdej strony, 4 kawałki)
#   tylne              |θ| > 126°       -> -2k  (3 kawałki — negacja przodu)
# Wariant dyskretny (zamiast ciągłego cos θ) daje ostrzejszy sygnał „zawróć", gdy agent
# ucieka od jedzenia — model uczył się obracać o 180° w kółko przy płynnym cos.
ALIGN_REWARD_COEF = 0.01

# Rozmiar świata (połowa rozpiętości) = położenie ścian: ±(okno + padding).
# Służy do normalizacji pozycji względnych do ~[-1, 1].
WORLD_HALF_W = WINDOW_DIMS[0] + WALL_PADDING
WORLD_HALF_H = WINDOW_DIMS[1] + WALL_PADDING


class SlitherEnv:
    def __init__(self, headless: bool = False, max_steps_per_episode=None) -> None:
        self.game = MainGame(headless=headless)
        self.max_steps_per_episode = max_steps_per_episode
        self.steps = 0

    def reset(self) -> np.ndarray:
        """Resetuje grę i zwraca stan początkowy."""
        self.game.initialize()
        self.steps = 0
        return self.get_state()

    def step(self, action):
        """Wykonuje akcję i zwraca (stan, nagroda, koniec_gry, wynik).

        `action` to one-hot długości ACTION_SIZE (=6); dekodujemy go na format
        silnika gry [lewo, prawo, prosto, boost] — to jedyny punkt styku akcji RL z grą.
        """
        reward, game_over, score = self.game.play(self._to_game_action(action))
        self.steps += 1
        # Człon naprowadzający dokładamy tylko na krokach „żywych" — krok śmierci
        # zostaje czystym REWARD_DEATH.
        if not game_over:
            reward += self._alignment_reward()
        return self.get_state(), reward, game_over, score

    def _alignment_reward(self) -> float:
        """Dyskretna nagroda „pizza" za kierunek do najbliższego orba (§4.6).

        |θ| = kąt między (jednostkowym) wektorem ruchu a kierunkiem do orba. Mapujemy go
        na 10 kawałków po 36°: przód +2k, sąsiednie ±k, neutralne 0, tylne −2k.
        0 gdy brak orba lub orb dokładnie w punkcie gracza.
        """
        orb = self.game.player.closest_orb_pos
        if not orb:
            return 0.0
        ox, oy = orb[0], orb[1]
        norm = float(np.hypot(ox, oy))
        if norm == 0.0:
            return 0.0
        vx, vy = self.game.player.movement_vector
        cos_theta = float(np.clip((vx * ox + vy * oy) / norm, -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cos_theta)))  # |θ| ∈ [0, 180]

        k = ALIGN_REWARD_COEF
        if angle <= 18.0:
            return 2.0 * k
        if angle <= 54.0:
            return k
        if angle <= 126.0:
            return 0.0
        return -2.0 * k

    @property
    def death_cause(self):
        """Przyczyna śmierci ostatniej klatki ("enemy"/"wall"/"starvation") lub None."""
        return self.game.player.death_cause

    @staticmethod
    def _to_game_action(action):
        # idx 0..5 -> ruch = idx % 3 (0=lewo,1=prawo,2=prosto), boost = idx // 3
        idx = int(np.argmax(action))
        movement, boost = idx % 3, idx // 3
        game_action = [0, 0, 0, 0]
        game_action[movement] = 1
        game_action[3] = boost
        return game_action

    def capture_frame(self) -> np.ndarray:
        """Zwraca bieżącą klatkę gry jako RGB (H, W, 3) — do nagrywania epizodu.

        Env jest jedynym stykiem gra<->RL, więc dostęp do klatek przechodzi tędy,
        zamiast sięgać do `self.game` z pętli treningu.
        """
        return self.game.capture_frame()

    @property
    def episode_frames(self) -> int:
        """Długość bieżącego epizodu w klatkach (enkapsuluje dostęp do silnika)."""
        return self.game.player.frame_iteration

    @property
    def truncated(self) -> bool:
        """Czy epizod przekroczył limit kroków (time-limit truncation)."""
        return (
            self.max_steps_per_episode is not None
            and self.steps >= self.max_steps_per_episode
        )

    def get_state(self) -> np.ndarray:
        """Buduje 10-wymiarowy wektor obserwacji, znormalizowany per typ cechy.

        - kąt ruchu jako (sin, cos) — kodowanie cykliczne bez nieciągłości na 0/2π,
        - pozycje względne (orb / wróg) skalowane rozmiarem świata do ~[-1, 1] ze
          znakiem (znak = kierunek / kwadrant), z przycięciem,
        - odległości od 4 ścian w [0, 1] (nieujemne).
        """
        game = self.game
        state = []

        # Kąt ruchu jako (sin, cos) — 2 cechy w [-1, 1] (cecha cykliczna).
        angle = game.player.movement_angle
        state.append(np.sin(angle))
        state.append(np.cos(angle))

        # Względna pozycja (x, y) najbliższego orba [2]. closest_orb_pos = rawΔ / WINDOW_DIMS
        # (z player.py); przeskalowujemy do ~[-1, 1] względem rozmiaru świata.
        closest_orb_pos = game.player.closest_orb_pos
        if closest_orb_pos:
            state.append(self._norm_x(closest_orb_pos[0]))
            state.append(self._norm_y(closest_orb_pos[1]))
        else:
            state.append(0.0)
            state.append(0.0)

        # Względna pozycja (x, y) najbliższego segmentu wroga [2].
        closest_enemy_segments_pos = game.player.closest_enemy_segments_pos
        if closest_enemy_segments_pos:
            state.append(self._norm_x(closest_enemy_segments_pos[0]))
            state.append(self._norm_y(closest_enemy_segments_pos[1]))
        else:
            state.append(0.0)
            state.append(0.0)

        # Odległości od 4 ścian (góra, prawo, lewo, dół) [4], przycięte do [0, 1].
        player_wall_distance = game.player.distance_from_walls
        if player_wall_distance:
            for d in player_wall_distance:
                state.append(float(np.clip(d, 0.0, 1.0)))
        else:
            state.extend([0.0, 0.0, 0.0, 0.0])

        return np.array(state, dtype=float)

    @staticmethod
    def _norm_x(pos_over_window):
        # pos_over_window = rawΔx / WINDOW_DIMS[0]  ->  rawΔx / WORLD_HALF_W, przycięte.
        return float(np.clip(pos_over_window * WINDOW_DIMS[0] / WORLD_HALF_W, -1.0, 1.0))

    @staticmethod
    def _norm_y(pos_over_window):
        return float(np.clip(pos_over_window * WINDOW_DIMS[1] / WORLD_HALF_H, -1.0, 1.0))
