"""Geometria wzroku promieniowego (Krok 1 planu rekomendacji DQN).

Czysta geometria — BEZ zależności od pygame ani encji gry — żeby była tania w
testach jednostkowych (sekcja I protokołu) i niezależna od silnika. `SlitherEnv`
wyłuskuje współrzędne z `self.game.{player,orbs,enemies}` i woła `cast_rays`.

Sensor: `N_RAYS` promieni rozłożonych równomiernie na pełnym kącie 360° wokół
głowy, **wyśrodkowanych na kierunku ruchu** (promień 0 = wprost przed wężem).
Każdy promień zwraca 3 kanały — najbliższą odległość do: (0) ściany, (1) segmentu
wroga, (2) orba. Odległość kodujemy jako `v = clip(1 − d / ray_range, 0, 1)`:
0 = nic w zasięgu, ~1 = przeszkoda tuż przy głowie (bliżej = silniejszy sygnał).
"""

import numpy as np

N_RAYS = 12
RAY_CHANNELS = 3  # 0 = ściana, 1 = wróg, 2 = orb
RAY_STATE_SIZE = N_RAYS * RAY_CHANNELS  # 36

# Indeksy kanałów (źródło prawdy dla testów i ewentualnych konsumentów).
CH_WALL, CH_ENEMY, CH_ORB = 0, 1, 2


def ray_angle(move_angle, i, n_rays=N_RAYS):
    """Kąt i-tego promienia: kierunek ruchu + i·(360°/n_rays). Promień 0 = wprost."""
    return move_angle + 2.0 * np.pi * i / n_rays


def _ray_box_distance(hx, hy, dx, dy, half_w, half_h):
    """Odległość od głowy (wewnątrz prostokąta ±half) do najbliższej ściany wzdłuż promienia.

    Głowa jest wewnątrz AABB, więc promień trafia dokładnie jedną krawędź — bierzemy
    najmniejsze dodatnie `t` z par slabów x/y (kierunek jednostkowy ⇒ t = odległość).
    """
    ts = []
    if dx > 0:
        ts.append((half_w - hx) / dx)
    elif dx < 0:
        ts.append((-half_w - hx) / dx)
    if dy > 0:
        ts.append((half_h - hy) / dy)
    elif dy < 0:
        ts.append((-half_h - hy) / dy)
    pos = [t for t in ts if t > 0.0]
    return min(pos) if pos else float("inf")


def _ray_circle_distance(hx, hy, dx, dy, cx, cy, r):
    """Odległość od głowy do okręgu (środek `c`, promień `r`) wzdłuż promienia, lub inf.

    Rzutujemy wektor głowa→środek na kierunek promienia; jeśli odległość prostopadła
    > r — pudło. `t0` = wejście w okrąg; gdy głowa jest w środku okręgu, zwracamy 0.
    """
    fx, fy = cx - hx, cy - hy
    proj = fx * dx + fy * dy
    perp2 = (fx * fx + fy * fy) - proj * proj
    if perp2 > r * r:
        return float("inf")
    thc = np.sqrt(r * r - perp2)
    t0 = proj - thc
    if t0 >= 0.0:
        return t0
    if proj + thc >= 0.0:
        return 0.0  # głowa wewnątrz okręgu
    return float("inf")  # okrąg w całości za głową


def _encode(d, ray_range):
    """d (odległość) -> v = clip(1 − d/ray_range, 0, 1); inf -> 0 (nic w zasięgu)."""
    if d == float("inf"):
        return 0.0
    return float(np.clip(1.0 - d / ray_range, 0.0, 1.0))


def cast_rays(head, move_angle, orbs, enemies, half_w, half_h, ray_range, n_rays=N_RAYS):
    """Zwraca wektor `n_rays * 3` cech w [0, 1], pogrupowany per promień.

    Układ: dla promienia i kolejno [ściana, wróg, orb] -> indeksy
    `i*3 + {CH_WALL, CH_ENEMY, CH_ORB}`.

    `orbs`/`enemies`: iterowalne krotek `(cx, cy, r)` w tym samym układzie współrzędnych
    co `head=(hx, hy)`. Pre-filtr po kwadracie odległości środka (≤ ray_range + r)
    odsiewa obiekty poza zasięgiem, żeby headless nie zwalniał.
    """
    hx, hy = head
    out = np.zeros(n_rays * RAY_CHANNELS, dtype=float)

    def prefilter(objs):
        kept = []
        for cx, cy, r in objs:
            ddx, ddy = cx - hx, cy - hy
            reach = ray_range + r
            if ddx * ddx + ddy * ddy <= reach * reach:
                kept.append((cx, cy, r))
        return kept

    orbs = prefilter(orbs)
    enemies = prefilter(enemies)

    for i in range(n_rays):
        ang = ray_angle(move_angle, i, n_rays)
        dx, dy = float(np.cos(ang)), float(np.sin(ang))

        d_wall = _ray_box_distance(hx, hy, dx, dy, half_w, half_h)
        d_enemy = min(
            (_ray_circle_distance(hx, hy, dx, dy, cx, cy, r) for cx, cy, r in enemies),
            default=float("inf"),
        )
        d_orb = min(
            (_ray_circle_distance(hx, hy, dx, dy, cx, cy, r) for cx, cy, r in orbs),
            default=float("inf"),
        )

        base = i * RAY_CHANNELS
        out[base + CH_WALL] = _encode(d_wall, ray_range)
        out[base + CH_ENEMY] = _encode(d_enemy, ray_range)
        out[base + CH_ORB] = _encode(d_orb, ray_range)

    return out
