"""Warstwa pośrednia gra <-> RL.

`SlitherEnv` opakowuje `MainGame` w interfejs w stylu Gym (`reset`/`step`) i jest
jedynym miejscem, które zna jednocześnie świat gry i reprezentację stanu RL.
Logika budowy obserwacji (dawne `Agent.get_state`) żyje tutaj, dzięki czemu
silnik gry nie zależy od części uczącej.
"""

import os
from collections import deque

import numpy as np

from slither.game.main_game import MainGame
from slither.game.config import (
    WINDOW_DIMS,
    WALL_PADDING,
    REWARD_DELTA_COEF,
    REWARD_DELTA_CLIP,
)
from slither.rl.dqn.raycast import cast_rays, RAY_STATE_SIZE

# Tryb reprezentacji stanu (Krok 1 planu). `legacy` = dotychczasowy wektor 14-wym.;
# `rays` = wzrok promieniowy (12 promieni × 3 kanały = 36). Flaga A/B czytana raz przy
# imporcie (spójnie z resztą `SLITHER_*`), bo STATE_SIZE musi być znany przy budowie sieci.
STATE_MODE = os.environ.get("SLITHER_STATE_MODE", "legacy").lower()

# Tryb nagrody (Krok 6 planu). `event` = dotychczasowa nagroda zdarzeniowa (orb/kill/śmierć
# + człon „pizza"); `delta` = przyrost wyniku gry Δscore/krok (+ terminalny REWARD_DEATH).
# Flaga A/B czytana raz przy imporcie (spójnie z resztą SLITHER_*). Domyślnie `event`.
REWARD_MODE = os.environ.get("SLITHER_REWARD_MODE", "event").lower()

# Krok 7 (shaping potencjałowy na jedzenie). Gęsta, kierunkowa nagroda za ZBLIŻANIE się do
# najbliższego orba: F = γ·Φ(s′) − Φ(s), Φ = −dystans/RAY_RANGE. Krążenie (stały dystans) -> ~0,
# dojazd -> +; forma potencjałowa (Ng i in. 1999) nie zmienia polityki optymalnej. Flaga =
# współczynnik (domyślnie 0 = wyłączone). γ MUSI być spójne z agent.gamma (niezmienniczość).
ORB_POTENTIAL_COEF = float(os.environ.get("SLITHER_ORB_POTENTIAL_COEF", "0.0"))
# γ shapingu MUSI być spójne z agent.gamma (niezmienniczość potencjałowa) — wspólna flaga.
POTENTIAL_GAMMA = float(os.environ.get("SLITHER_GAMMA", "0.99"))

# 2 (kąt sin/cos) + 6 (3 najbliższe orby × sin,cos kierunku) + 2 (segment wroga) + 4 (ściany) = 14.
LEGACY_STATE_SIZE = 14
# Rozmiar POJEDYNCZEJ klatki stanu (zależny od trybu); STATE_SIZE = ten × FRAME_STACK.
BASE_STATE_SIZE = RAY_STATE_SIZE if STATE_MODE == "rays" else LEGACY_STATE_SIZE

# Krok 3 (frame stacking). Konkatenacja ostatnich FRAME_STACK klatek stanu daje agentowi
# pochodną czasu (ruch wrogów/orbów), której pojedyncza klatka nie niesie. Flaga = liczba
# klatek (domyślnie 1 = bez stackowania). STATE_SIZE rośnie ×FRAME_STACK (sieć dostaje to
# automatycznie). Reset wypełnia bufor kopiami klatki startowej (brak „zer" na początku).
FRAME_STACK = max(1, int(os.environ.get("SLITHER_FRAME_STACK", "1")))
STATE_SIZE = BASE_STATE_SIZE * FRAME_STACK
N_CLOSEST_ORBS = 3

# Zasięg promieni ≈ przekątna okna: poza nim obiekt daje sygnał 0 (clip).
RAY_RANGE = float(np.hypot(*WINDOW_DIMS))
# Iloczyn kartezjański: 3 ruchy (lewo/prawo/prosto) × 2 boost (off/on) = 6 wzajemnie
# wykluczających się akcji. Czysty one-hot -> klasyczny dyskretny DQN bez zmian w Bellmanie.
ACTION_SIZE = 6

# Kanoniczna konwencja akcji w JEDNYM miejscu (źródło prawdy dla dekodowania ORAZ
# raportowania): indeks = ruch (idx % 3) + boost (idx // 3). Konsumenci (np. reporting.py)
# importują ACTION_LABELS zamiast re-kodować tę konwencję u siebie.
MOVEMENT_LABELS = ("lewo", "prawo", "prosto")  # idx % 3


def decode_action(idx):
    """Indeks akcji 0..ACTION_SIZE-1 -> (ruch 0..2, boost 0/1)."""
    return idx % 3, idx // 3


ACTION_LABELS = [
    MOVEMENT_LABELS[idx % 3] + ("+b" if idx // 3 else "")
    for idx in range(ACTION_SIZE)
]

# §4.6: człon naprowadzający na jedzenie. Koło wokół agenta dzielimy na 10 kawałków
# po 36° („pizza"), wyśrodkowanych na kierunku ruchu. Per orb, wg |θ| (kąt między ruchem
# a kierunkiem do orba):
#   przód             |θ| ≤ 18°       -> +2k  (kawałek przed agentem)
#   sąsiednie L/P      18° < |θ| ≤ 54°  -> +k   (po jednym z każdej strony)
#   neutralne          54° < |θ| ≤ 126° ->  0   (po dwa z każdej strony, 4 kawałki)
#   tylne              |θ| > 126°       -> -2k  (3 kawałki — negacja przodu)
# Bierzemy 3 najbliższe orby i nagrodę = MAX po nich: pizza jest „happy" (dodatnia), gdy
# CHOĆ JEDEN orb leży w przednich kawałkach; kara (-2k) wchodzi dopiero, gdy żaden orb nie
# jest w dodatnich kawałkach (i wszystkie są z tyłu). Wariant dyskretny zamiast ciągłego
# cos θ — model uczył się obracać o 180° w kółko przy płynnym cos.
# k=0.0025 -> przód ±0.005, sąsiednie ±0.0025, tylne ∓0.005. Skala /20 razem z resztą nagród
# (orb/kill/śmierć w config.py) — sprowadza błędy TD do O(1), łagodniejszy gradient pod MSE.
ALIGN_REWARD_COEF = 0.0025

# Rozmiar świata (połowa rozpiętości) = położenie ścian: ±(okno + padding).
# Służy do normalizacji pozycji względnych do ~[-1, 1].
WORLD_HALF_W = WINDOW_DIMS[0] + WALL_PADDING
WORLD_HALF_H = WINDOW_DIMS[1] + WALL_PADDING


class SlitherEnv:
    def __init__(self, headless: bool = False, max_steps_per_episode=None) -> None:
        self.game = MainGame(headless=headless)
        self.max_steps_per_episode = max_steps_per_episode
        self.steps = 0
        self._prev_orb_potential = None  # Φ(s) z poprzedniego kroku (shaping Kroku 7)
        self._frames = deque(maxlen=FRAME_STACK)  # bufor ostatnich klatek (Krok 3)

    def reset(self) -> np.ndarray:
        """Resetuje grę i zwraca stan początkowy (stackowany do FRAME_STACK klatek)."""
        self.game.initialize()
        self.steps = 0
        self._prev_orb_potential = self._orb_potential()
        base = self._base_state()
        if FRAME_STACK == 1:
            return base
        # Wypełniamy bufor kopiami klatki startowej — pierwszy stan nie miesza się z zerami.
        self._frames = deque([base.copy() for _ in range(FRAME_STACK)], maxlen=FRAME_STACK)
        return np.concatenate(self._frames)

    def step(self, action):
        """Wykonuje akcję i zwraca (stan, nagroda, koniec_gry, wynik).

        `action` to one-hot długości ACTION_SIZE (=6); dekodujemy go na format
        silnika gry [lewo, prawo, prosto, boost] — to jedyny punkt styku akcji RL z grą.
        """
        score_before = self.game.player.score
        reward, game_over, score = self.game.play(self._to_game_action(action))
        self.steps += 1

        if REWARD_MODE == "delta":
            # Krok 6: nagroda = przyrost wyniku gry. Na kroku śmierci zostawiamy terminalny
            # REWARD_DEATH (już w `reward` z gry); na krokach żywych nagroda = clip(Δscore·coef).
            # Δscore obejmuje orb (+r, proporcjonalnie do rozmiaru), boost (−1) i kill (+100)
            # bez modelowania ich osobno. Człon „pizza" pomijamy — to inny krok (shaping).
            if not game_over:
                delta = score - score_before
                reward = float(np.clip(
                    delta * REWARD_DELTA_COEF, -REWARD_DELTA_CLIP, REWARD_DELTA_CLIP
                ))
        else:
            # Tryb event (domyślny): człon naprowadzający dokładamy tylko na krokach „żywych" —
            # krok śmierci zostaje czystym REWARD_DEATH.
            if not game_over:
                reward += self._alignment_reward()

        # Krok 7: gęsty shaping potencjałowy na zbliżanie do najbliższego orba. Dokładamy tylko
        # na krokach żywych (na terminalu Φ(s')=0 i tak gasi sygnał). γ spójne z agentem.
        phi_curr = self._orb_potential()
        if ORB_POTENTIAL_COEF and not game_over and self._prev_orb_potential is not None:
            reward += ORB_POTENTIAL_COEF * (POTENTIAL_GAMMA * phi_curr - self._prev_orb_potential)
        self._prev_orb_potential = phi_curr

        return self.get_state(), reward, game_over, score

    def _nearest_orb_dist(self) -> float:
        """Odległość (świat, px) głowy do najbliższego orba; RAY_RANGE gdy brak orbów."""
        p = self.game.player
        hx = p.object_hitbox.x + p.w / 2.0
        hy = p.object_hitbox.y + p.h / 2.0
        best = None
        for o in self.game.orbs:
            dx = (o.object_hitbox.x + o.r / 2.0) - hx
            dy = (o.object_hitbox.y + o.r / 2.0) - hy
            d2 = dx * dx + dy * dy
            if best is None or d2 < best:
                best = d2
        return RAY_RANGE if best is None else float(np.sqrt(best))

    def _orb_potential(self) -> float:
        """Potencjał Φ(s) = −dystans_do_najbliższego_orba / RAY_RANGE (∈ ~[−1.3, 0])."""
        return -self._nearest_orb_dist() / RAY_RANGE

    def _alignment_reward(self) -> float:
        """Dyskretna nagroda „pizza" za kierunek do 3 najbliższych orbów (§4.6).

        Per orb mapujemy |θ| (kąt między jednostkowym wektorem ruchu a kierunkiem do orba)
        na kawałek: przód +2k, sąsiednie ±k, neutralne 0, tylne −2k. Zwracamy MAX po orbach,
        więc dodatnia gdy choć jeden orb z przodu; kara dopiero gdy żaden nie jest w dodatnich.
        0 gdy brak orbów.
        """
        orbs = self.game.player.closest_orbs_pos
        if not orbs:
            return 0.0
        vx, vy = self.game.player.movement_vector
        k = ALIGN_REWARD_COEF

        best = None
        for ox, oy in orbs:
            norm = float(np.hypot(ox, oy))
            if norm == 0.0:
                continue
            cos_theta = float(np.clip((vx * ox + vy * oy) / norm, -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cos_theta)))  # |θ| ∈ [0, 180]
            if angle <= 18.0:
                r = 2.0 * k
            elif angle <= 54.0:
                r = k
            elif angle <= 126.0:
                r = 0.0
            else:
                r = -2.0 * k
            best = r if best is None else max(best, r)

        return 0.0 if best is None else best

    @property
    def death_cause(self):
        """Przyczyna śmierci ostatniej klatki ("enemy"/"wall"/"starvation") lub None."""
        return self.game.player.death_cause

    @staticmethod
    def _to_game_action(action):
        # idx 0..5 -> ruch = idx % 3 (0=lewo,1=prawo,2=prosto), boost = idx // 3
        idx = int(np.argmax(action))
        movement, boost = decode_action(idx)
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
    def orbs_eaten(self) -> int:
        """Liczba orbów zjedzonych przez gracza w bieżącym epizodzie."""
        return self.game.player.orbs_eaten

    @property
    def truncated(self) -> bool:
        """Czy epizod przekroczył limit kroków (time-limit truncation)."""
        return (
            self.max_steps_per_episode is not None
            and self.steps >= self.max_steps_per_episode
        )

    def get_state(self) -> np.ndarray:
        """Stan dla agenta: pojedyncza klatka (FRAME_STACK=1) lub konkatenacja ostatnich k klatek."""
        base = self._base_state()
        if FRAME_STACK == 1:
            return base
        self._frames.append(base)
        return np.concatenate(self._frames)

    def _base_state(self) -> np.ndarray:
        """Pojedyncza klatka obserwacji wg trybu STATE_MODE (`legacy` 14-wym. lub `rays` 36-wym.)."""
        if STATE_MODE == "rays":
            return self._get_state_rays()
        return self._get_state_legacy()

    def _get_state_rays(self) -> np.ndarray:
        """Wzrok promieniowy (Krok 1): 12 promieni × 3 kanały (ściana/wróg/orb) = 36 cech.

        Geometria liczona we współrzędnych świata (środki hitboxów). Kanał „wróg" rzucamy
        na segmenty wrogów — to one są śmiertelne dla gracza (kolizja w player.update jest
        z `enemy.segments`, nie z głową wroga). Ściany aproksymujemy AABB ±WORLD_HALF.
        """
        p = self.game.player
        hx = p.object_hitbox.x + p.w / 2.0
        hy = p.object_hitbox.y + p.h / 2.0

        # Orb: hitbox r×r -> środek (x+r/2, y+r/2), promień r/2.
        orbs = [
            (o.object_hitbox.x + o.r / 2.0, o.object_hitbox.y + o.r / 2.0, o.r / 2.0)
            for o in self.game.orbs
        ]
        # Segmenty wrogów: hitbox w×w -> środek (x+w/2, y+w/2), promień w/2.
        enemies = [
            (s.object_hitbox.x + s.w / 2.0, s.object_hitbox.y + s.w / 2.0, s.w / 2.0)
            for e in self.game.enemies
            for s in e.segments
        ]

        return cast_rays(
            (hx, hy), p.movement_angle, orbs, enemies,
            WORLD_HALF_W, WORLD_HALF_H, RAY_RANGE,
        )

    def _get_state_legacy(self) -> np.ndarray:
        """Buduje 14-wymiarowy wektor obserwacji, znormalizowany per typ cechy.

        - kąt ruchu jako (sin, cos) — kodowanie cykliczne bez nieciągłości na 0/2π,
        - kierunek do 3 najbliższych orbów jako (sin, cos) — wektor jednostkowy (bez odległości),
        - pozycja względna wroga skalowana rozmiarem świata do ~[-1, 1] ze znakiem, z przycięciem,
        - odległości od 4 ścian w [0, 1] (nieujemne).
        """
        game = self.game
        state = []

        # Kąt ruchu jako (sin, cos) — 2 cechy w [-1, 1] (cecha cykliczna).
        angle = game.player.movement_angle
        state.append(np.sin(angle))
        state.append(np.cos(angle))

        # Kierunek do 3 najbliższych orbów jako (sin, cos) [6] — tak jak kąt ruchu, czyste
        # kodowanie cykliczne kierunku bez nieciągłości. closest_orbs_pos = rawΔ / WINDOW_DIMS
        # (z player.py); mnożymy z powrotem przez WINDOW_DIMS, by odzyskać nieprzeskalowany
        # wektor (poprawny kąt mimo różnej skali x/y), i normalizujemy do wektora jednostkowego.
        # Tracimy odległość, zostaje sam kierunek. Brakujące orby -> (0, 0).
        orbs_pos = game.player.closest_orbs_pos
        for i in range(N_CLOSEST_ORBS):
            if i < len(orbs_pos):
                dx = orbs_pos[i][0] * WINDOW_DIMS[0]
                dy = orbs_pos[i][1] * WINDOW_DIMS[1]
                norm = float(np.hypot(dx, dy))
                if norm == 0.0:
                    state.append(0.0)
                    state.append(0.0)
                else:
                    state.append(dy / norm)  # sin
                    state.append(dx / norm)  # cos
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
