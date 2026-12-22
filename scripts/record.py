"""Nagrywa fragment gry agenta (lub kilku agentów) do GIF-a — klipy do README.

Epizod jest symulowany dwa razy z tym samym seedem: najpierw bez rysowania, żeby wybrać
fragment (--focus), potem z rysowaniem tylko wybranego fragmentu. Czas rzeczywisty gry
(120 klatek/s) -> GIF z --fps klatkami/s.

Przykłady:
    python scripts/record.py --agents ppo_E5 --seed 10001 --focus kills --out docs/media/ppo_E5.gif
    python scripts/record.py --agents ppo_E2 --seed 10003 --focus death --out docs/media/ppo_E2.gif
    python scripts/record.py --agents ppo_E5 ppo_E4 ppo_E2 --overview --seconds 12 --out docs/media/duel.gif
"""

import argparse
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import imageio_ffmpeg
import numpy as np
import pygame
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slither.app.match import Match
from slither.game.config import FPS as GAME_FPS, WINDOW_DIMS
from slither.rl.zoo import BY_KEY

CROP = (800, 600)  # widok za wężem: przybliżony kadr zamiast całego okna 1024x768


def build_match(specs, seed, overview, show_obs):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    match = Match(specs, overview=overview, show_hud=False)
    random.seed(seed + 7_777_777)  # jak protokół ewaluacji: epizod = epizod testowy z tym seedem
    match.show_obs = show_obs
    return match


def simulate(specs, seed, max_frames, overview):
    """Przebieg bez rysowania: liczniki per klatka + klatka śmierci (pojedynczy agent)."""
    match = build_match(specs, seed, overview, False)
    kills, orbs, death = [], [], None
    for frame in range(max_frames):
        match.update()
        kills.append(sum(s.kills for s in match.snakes))
        orbs.append(sum(s.orbs for s in match.snakes))
        if len(specs) == 1 and match.snakes[0].deaths:
            death = frame
            break
    return np.array(kills), np.array(orbs), death


def choose_window(focus, kills, orbs, death, length):
    n = len(kills)
    if focus == "death" and death is not None:
        end = death + GAME_FPS // 2  # pół sekundy po śmierci
        return max(0, end - length), end
    if focus == "start" or n <= length:
        return 0, min(length, n)
    # kills: okno z największą liczbą zabójstw, remis -> więcej zjedzonych orbów
    k = np.concatenate(([0], kills))
    o = np.concatenate(([0], orbs))
    starts = np.arange(0, n - length + 1)
    score = (k[starts + length] - k[starts]) * 1000 + (o[starts + length] - o[starts])
    a = int(starts[np.argmax(score)])
    return a, a + length


def caption(match):
    if len(match.snakes) == 1:
        s = match.snakes[0]
        return f"{s.name}    orbs {s.orbs}    kills {s.kills}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="+", required=True, help="klucze z slither.rl.zoo")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--focus", choices=("kills", "death", "start"), default="kills")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--overview", action="store_true", help="cała mapa zamiast kamery za wężem")
    ap.add_argument("--obs", action="store_true", help="nakładka obserwacji agenta PPO")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    pygame.init()
    window = pygame.display.set_mode(WINDOW_DIMS)
    specs = [BY_KEY[k] for k in args.agents]
    length = int(args.seconds * GAME_FPS)
    kills, orbs, death = simulate(specs, args.seed, args.max_frames, args.overview)
    a, b = choose_window(args.focus, kills, orbs, death, length)
    print(f"epizod: {len(kills)} klatek, orby {orbs[-1]}, kills {kills[-1]}, "
          f"śmierć: {death}; fragment {a / GAME_FPS:.1f}-{b / GAME_FPS:.1f} s")

    match = build_match(specs, args.seed, args.overview, args.obs)
    font = pygame.font.Font(None, 40)
    every = GAME_FPS // args.fps
    crop = pygame.Rect(0, 0, *WINDOW_DIMS) if args.overview else pygame.Rect(
        (WINDOW_DIMS[0] - CROP[0]) // 2, (WINDOW_DIMS[1] - CROP[1]) // 2, *CROP)
    size = (args.width, round(args.width * crop.h / crop.w))
    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for frame in range(b):
            match.update()
            if frame < a or (frame - a) % every:
                continue
            match.draw(window)
            text = caption(match)
            if text:
                shadow = font.render(text, True, (0, 0, 0))
                window.blit(shadow, (crop.x + 14, crop.y + 12))
                window.blit(font.render(text, True, (255, 255, 255)), (crop.x + 12, crop.y + 10))
            image = pygame.transform.smoothscale(window.subsurface(crop), size)
            pygame.image.save(image, os.path.join(tmp, f"{n:05d}.png"))
            n += 1
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        palette = "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-i", os.path.join(tmp, "%05d.png"), "-vf", palette, "-loop", "0", str(out)],
            check=True,
        )
    print(f"{out}: {n} klatek, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
