"""Egocentryczna obserwacja dla agenta PPO (czysty numpy, bez pygame).

Układ odniesienia: głowa gracza w (0, 0), kurs = oś +x. Ekran ma oś y w dół, a akcja
„prawo" zwiększa kąt ruchu, więc w tym układzie y' > 0 oznacza obiekt PO PRAWEJ
(namiar > 0 -> skręć w prawo).

`snapshot(game)` wyłuskuje z gry same liczby (środki obiektów, kąty), a
`build_observation(snap)` liczy z nich wektor cech. Dzięki temu geometrię da się testować
na ręcznie zbudowanych snapshotach.

Bloki wektora (kolejność = OBS_LAYOUT):
- self      (4)  energia/300, log-energia, długość/200, czy ostatnia akcja była z boostem
- food_sec  (32) 16 sektorów × [bliskość najbliższego orba, suma wartości orbów]
- food_top  (20) 5 najbliższych orbów × [cos, sin namiaru, odległość, rozmiar]
- danger    (16) 16 sektorów: bliskość najbliższego segmentu wroga (szczelina AABB)
- walls     (16) 16 promieni: bliskość granicy bezpiecznej strefy (ściany)
- enemies   (18) 3 najbliższe głowy wrogów × [cos, sin namiaru, odległość,
                 cos, sin kierunku ruchu wroga względem kursu, prędkość]
"""

import math

import numpy as np

N_SECTORS = 16
SECTOR_WIDTH = 2.0 * math.pi / N_SECTORS
N_TOP_ORBS = 5
N_TOP_ENEMIES = 3

FOOD_RANGE = 600.0     # px — zasięg „widzenia" jedzenia w sektorach i skala odległości top-K
DANGER_RANGE = 400.0   # px — zasięg sygnału zagrożenia (szczelina do segmentu wroga)
WALL_RANGE = 600.0     # px — zasięg promieni ścian
ENEMY_RANGE = 600.0    # px — skala odległości do głów wrogów
ORB_REF_SIZE = 25.0    # średni rozmiar orba (r ∈ [10, 40]) — jednostka „wartości" jedzenia
MAX_ORB_SIZE = 40.0
FOOD_VALUE_CAP = 3.0   # przycięcie sumy wartości orbów w sektorze
ENERGY_REF = 300.0     # energia, przy której pilność głodu spada do zera
ENERGY_LOG_REF = 20000.0
LENGTH_REF = 200.0
SPEED_REF = 10.0

OBS_LAYOUT = (
    ("self", 4),
    ("food_sec", 2 * N_SECTORS),
    ("food_top", 4 * N_TOP_ORBS),
    ("danger", N_SECTORS),
    ("walls", N_SECTORS),
    ("enemies", 6 * N_TOP_ENEMIES),
)
OBS_SIZE = sum(n for _, n in OBS_LAYOUT)


def obs_slices():
    """Nazwa bloku -> slice w wektorze obserwacji (dla testów i heurystyki obs-only)."""
    out, start = {}, 0
    for name, n in OBS_LAYOUT:
        out[name] = slice(start, start + n)
        start += n
    return out


def _column(values):
    return np.array(values, dtype=np.float64)


def _xy(objects):
    """Współrzędne `object_hitbox` obiektów jako dwie tablice float64.

    Tablice z płaskich list intów są kilkukrotnie szybsze niż `np.array` z listy krotek
    (setki segmentów wrogów co decyzję), a dają te same wartości.
    """
    rects = [o.object_hitbox for o in objects]
    return _column([r.x for r in rects]), _column([r.y for r in rects])


def snapshot(game, last_boost=False):
    """Wyłuskuje z `MainGame` wszystko, czego potrzebuje obserwacja (współrzędne świata)."""
    p = game.player
    half_w, half_h = p.w / 2.0, p.h / 2.0
    orb_x, orb_y = _xy(game.orbs)
    orb_r = _column([o.r for o in game.orbs])
    orbs = np.stack((orb_x + orb_r / 2.0, orb_y + orb_r / 2.0, orb_r), axis=1)
    enemy_heads = np.array(
        [
            (
                e.object_hitbox.x + e.w / 2.0,
                e.object_hitbox.y + e.h / 2.0,
                e.movement_vector[0],
                e.movement_vector[1],
                e.player_speed,
            )
            for e in game.enemies
        ],
        dtype=np.float64,
    ).reshape(-1, 5)
    # Segment wroga ma ten sam rozmiar co głowa gracza (50x50) — kolizja AABB.
    segments = [s for e in game.enemies for s in e.segments]
    seg_x, seg_y = _xy(segments)
    seg_hw = _column([s.w for s in segments]) / 2.0
    seg_hh = _column([s.h for s in segments]) / 2.0
    enemy_segments = np.stack((seg_x + seg_hw, seg_y + seg_hh, seg_hw, seg_hh), axis=1)
    # Bezpieczna strefa dla ŚRODKA głowy: poza nią prostokąt gracza nachodzi na ścianę.
    top, right, left, bottom = game.walls
    safe_box = (
        left.object_hitbox.right + half_w,
        right.object_hitbox.left - half_w,
        top.object_hitbox.bottom + half_h,
        bottom.object_hitbox.top - half_h,
    )
    return {
        "head": (p.object_hitbox.x + half_w, p.object_hitbox.y + half_h),
        "half_size": (half_w, half_h),
        "angle": float(p.movement_angle),
        "energy": float(p.score),
        "length": len(p.segments),
        "last_boost": bool(last_boost),
        "orbs": orbs,
        "enemy_heads": enemy_heads,
        "enemy_segments": enemy_segments,
        "safe_box": safe_box,
    }


def to_ego(dx, dy, angle):
    """Wektor świata -> układ egocentryczny (x' = do przodu, y' = w prawo)."""
    c, s = math.cos(angle), math.sin(angle)
    return dx * c + dy * s, -dx * s + dy * c


def sector_index(bearing):
    """Namiar (rad, 0 = na wprost) -> indeks sektora 0..N-1; sektor 0 wyśrodkowany na kursie."""
    return np.round(np.asarray(bearing) / SECTOR_WIDTH).astype(int) % N_SECTORS


def ray_box_distance(hx, hy, dx, dy, box):
    """Odległość od punktu wewnątrz prostokąta `box=(xmin,xmax,ymin,ymax)` do jego brzegu."""
    xmin, xmax, ymin, ymax = box
    ts = []
    if dx > 1e-12:
        ts.append((xmax - hx) / dx)
    elif dx < -1e-12:
        ts.append((xmin - hx) / dx)
    if dy > 1e-12:
        ts.append((ymax - hy) / dy)
    elif dy < -1e-12:
        ts.append((ymin - hy) / dy)
    return max(0.0, min(ts)) if ts else float("inf")


def _proximity(d, rng):
    return np.clip(1.0 - np.asarray(d, dtype=np.float64) / rng, 0.0, 1.0)


def build_observation(snap):
    """Snapshot -> wektor float32 długości OBS_SIZE."""
    hx, hy = snap["head"]
    angle = snap["angle"]
    out = np.zeros(OBS_SIZE, dtype=np.float32)
    sl = obs_slices()

    # --- self ---
    energy = max(snap["energy"], 0.0)
    out[sl["self"]] = (
        min(energy / ENERGY_REF, 1.0),
        min(math.log1p(energy) / math.log1p(ENERGY_LOG_REF), 1.0),
        min(snap["length"] / LENGTH_REF, 1.0),
        float(snap["last_boost"]),
    )

    c, s = math.cos(angle), math.sin(angle)

    # --- jedzenie ---
    orbs = snap["orbs"]
    if len(orbs):
        dx, dy = orbs[:, 0] - hx, orbs[:, 1] - hy
        ex, ey = dx * c + dy * s, -dx * s + dy * c
        dist = np.hypot(ex, ey)
        bearing = np.arctan2(ey, ex)
        sec = sector_index(bearing)
        prox = _proximity(dist, FOOD_RANGE)
        nearest = np.zeros(N_SECTORS)
        value = np.zeros(N_SECTORS)
        np.maximum.at(nearest, sec, prox)
        np.add.at(value, sec, orbs[:, 2] / ORB_REF_SIZE * prox)
        food = out[sl["food_sec"]].reshape(N_SECTORS, 2)
        food[:, 0] = nearest
        food[:, 1] = np.minimum(value, FOOD_VALUE_CAP) / FOOD_VALUE_CAP

        order = np.argsort(dist)[:N_TOP_ORBS]
        top = out[sl["food_top"]].reshape(N_TOP_ORBS, 4)
        safe = np.maximum(dist[order], 1e-6)
        top[: len(order), 0] = ex[order] / safe
        top[: len(order), 1] = ey[order] / safe
        top[: len(order), 2] = np.minimum(dist[order] / FOOD_RANGE, 1.0)
        top[: len(order), 3] = orbs[order, 2] / MAX_ORB_SIZE

    # --- zagrożenie: segmenty wrogów ---
    segs = snap["enemy_segments"]
    if len(segs):
        half_w, half_h = snap["half_size"]
        dx, dy = segs[:, 0] - hx, segs[:, 1] - hy
        # Szczelina AABB w osiach świata (kolizja w grze jest osiowa): < 0 = kolizja.
        gap = np.maximum(np.abs(dx) - (half_w + segs[:, 2]), np.abs(dy) - (half_h + segs[:, 3]))
        ex, ey = dx * c + dy * s, -dx * s + dy * c
        sec = sector_index(np.arctan2(ey, ex))
        danger = np.zeros(N_SECTORS)
        np.maximum.at(danger, sec, _proximity(np.maximum(gap, 0.0), DANGER_RANGE))
        out[sl["danger"]] = danger

    # --- ściany: promienie na środki sektorów ---
    walls = out[sl["walls"]]
    for k in range(N_SECTORS):
        a = angle + k * SECTOR_WIDTH
        d = ray_box_distance(hx, hy, math.cos(a), math.sin(a), snap["safe_box"])
        walls[k] = max(0.0, 1.0 - d / WALL_RANGE)

    # --- wrogowie: pozycja, kierunek, prędkość (bez celu bota — decyzja projektowa) ---
    heads = snap["enemy_heads"]
    if len(heads):
        dx, dy = heads[:, 0] - hx, heads[:, 1] - hy
        ex, ey = dx * c + dy * s, -dx * s + dy * c
        dist = np.hypot(ex, ey)
        order = np.argsort(dist)[:N_TOP_ENEMIES]
        en = out[sl["enemies"]].reshape(N_TOP_ENEMIES, 6)
        for row, i in enumerate(order):
            d = max(dist[i], 1e-6)
            vx, vy = heads[i, 2], heads[i, 3]
            vn = math.hypot(vx, vy)
            hvx, hvy = to_ego(vx / vn, vy / vn, angle) if vn > 1e-9 else (0.0, 0.0)
            en[row] = (
                ex[i] / d,
                ey[i] / d,
                min(dist[i] / ENEMY_RANGE, 1.0),
                hvx,
                hvy,
                vn * heads[i, 4] / SPEED_REF,
            )

    return out
